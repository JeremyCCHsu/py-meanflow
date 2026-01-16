import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x: [B, L, D] or [B, D]
        # Torch RMSNorm usually computes mean over last dim
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight

class SwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features, out_features=None):
        super().__init__()
        out_features = out_features or in_features
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(in_features, hidden_features)
        self.w3 = nn.Linear(hidden_features, out_features)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=qkv_bias)

    def forward(self, x, rope_cos=None, rope_sin=None):
        # x: [B, L, D]
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.num_heads, D // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # [B, H, L, Dh]

        # Apply RoPE if provided
        if rope_cos is not None and rope_sin is not None:
            # rope_cos, rope_sin: [1, 1, L, Dh] or broadcastable
            # Apply rotary embedding to q and k
            q = self.apply_rope(q, rope_cos, rope_sin)
            k = self.apply_rope(k, rope_cos, rope_sin)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        x = (attn @ v).transpose(1, 2).reshape(B, L, D)
        x = self.proj(x)
        return x

    def apply_rope(self, x, cos, sin):
        # x: [B, H, L, D]
        # cos, sin: [1, 1, L, D]
        # Standard RoPE: (x1, x2) -> (x1 cos - x2 sin, x1 sin + x2 cos)
        # Assuming D is even and we rotate pairs.
        # reshape x to [..., D/2, 2]
        d = x.shape[-1]
        x_reshaped = x.view(*x.shape[:-1], -1, 2)
        x1, x2 = x_reshaped.unbind(-1)
        
        # We need to make sure cos/sin are shaped correctly.
        # Assuming cos/sin are pre-computed for the full dimension D/2
        # cos: [..., D/2]
        
        # Actually standard implementation usually has cos/sin as [..., D] where 
        # cos[i] = cos(theta_i), cos[i+D/2] = cos(theta_i).
        # But simpler to just separate pairs.
        
        # cos, sin: [1, 1, L, D]
        # x: [B, H, L, D]
        # We split x into pairs, so effective dim is D/2.
        # We generated cos/sin as cat([freqs, freqs]), so first half == second half.
        # We use the first half.
        c = cos[..., :cos.shape[-1]//2] 
        s = sin[..., :sin.shape[-1]//2]
        
        c = c.view(1, 1, x.shape[2], -1) 
        s = s.view(1, 1, x.shape[2], -1)
        
        # Result
        r1 = x1 * c - x2 * s
        r2 = x1 * s + x2 * c
        
        res = torch.stack([r1, r2], dim=-1).view(*x.shape)
        return res

class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.norm2 = RMSNorm(hidden_size)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        # Approximate SwiGLU hidden dim to match parameter count of standard MLP? 
        # Usually SwiGLU uses 2/3 of standard width. 
        # But let's just use mlp_ratio directly for hidden_features of SwiGLU (w1, w2 output dim).
        self.mlp = SwiGLU(hidden_size, mlp_hidden_dim, hidden_size)

    def forward(self, x, rope_cos=None, rope_sin=None):
        x = x + self.attn(self.norm1(x), rope_cos, rope_sin)
        x = x + self.mlp(self.norm2(x))
        return x

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb

class DiT_iMF(nn.Module):
    """
    Improved MeanFlow DiT architecture.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=3,
        hidden_size=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        num_classes=10,
        class_dropout_prob=0.1,
    ):
        super().__init__()
        self.input_size = input_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.class_dropout_prob = class_dropout_prob

        # Image Patch Embedding
        self.x_embedder = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)
        
        # Tokens setup
        # Grid size
        self.h_grid = input_size // patch_size
        self.w_grid = input_size // patch_size
        self.num_patches = self.h_grid * self.w_grid

        # Precompute 1D RoPE freqs
        # using theta_i = 10000^(-2(i-1)/d)
        head_dim = hidden_size // num_heads
        assert head_dim % 2 == 0, "Head dim must be even for RoPE"
        self.rope_dim = head_dim // 2
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.rope_dim, dtype=torch.float32) / self.rope_dim))
        self.register_buffer("inv_freq", inv_freq)


        # Condition Embeddings (In-context)
        # t, r, w (guidance) -> each projects to some tokens.
        # Paper says: 
        # Class: 8 tokens
        # t: 4 tokens
        # r: 4 tokens
        # w: 4 tokens
        self.num_class_tokens = 8
        self.num_t_tokens = 4
        self.num_r_tokens = 4
        self.num_w_tokens = 4
        self.total_cond_tokens = self.num_class_tokens + self.num_t_tokens + self.num_r_tokens + self.num_w_tokens
        
        # Condition Embedders
        self.class_embedder = nn.Embedding(num_classes + 1, hidden_size * self.num_class_tokens) # +1 for null class
        self.t_embedder = TimestepEmbedder(hidden_size * self.num_t_tokens)
        self.r_embedder = TimestepEmbedder(hidden_size * self.num_r_tokens)
        self.w_embedder = TimestepEmbedder(hidden_size * self.num_w_tokens) # treat scalar w like time
        
        # Transformer Blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        ])
        
        # Final Layer
        self.final_layer = nn.Sequential(
            RMSNorm(hidden_size),
            nn.Linear(hidden_size, patch_size * patch_size * in_channels, bias=True)
        )
        
        # Init weights
        self.apply(self._init_weights)
        
        # Zero-init final layer (standard DiT practice)
        nn.init.constant_(self.final_layer[-1].weight, 0)
        nn.init.constant_(self.final_layer[-1].bias, 0)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            # Paper mentions conservative Gaussian init sigma^2 = 0.1 / fan_in
            # Standard Xavier is 2/fan_in (relu) or 1/fan_in.
            # 0.1 / fan_in -> std = sqrt(0.1/fan_in)
            fan_in = m.weight.shape[1]
            std = (0.1 / fan_in) ** 0.5
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Conv2d):
            fan_in = m.weight.shape[1] * m.kernel_size[0] * m.kernel_size[1]
            std = (0.1 / fan_in) ** 0.5
            nn.init.normal_(m.weight, std=std)

    def get_rope_embeddings(self, total_seq_len, device):
        # 1D RoPE
        t = torch.arange(total_seq_len, device=device).float() # [L]
        inv_freq = self.inv_freq # [D/2]
        
        freqs = torch.outer(t, inv_freq) # [L, D/2]
        emb = torch.cat((freqs, freqs), dim=-1) # [L, D]
        # cos, sin shape: [1, 1, L, D]
        rope_cos = emb.cos().view(1, 1, total_seq_len, -1)
        rope_sin = emb.sin().view(1, 1, total_seq_len, -1)
        return rope_cos, rope_sin

    def forward(self, x, timesteps_tuple, aug_cond, class_labels=None, guidance_scale=None):
        """
        x: [B, C, H, W]
        timesteps_tuple: (t, r) or (t, t-r) tuple?
                         In MeanFlow.forward_with_loss: u_func(z, t, r) gets passed.
                         But MeanFlow model call is self.net(z, (t, t-r), aug_cond).
                         So timesteps_tuple is (t, h) where h = t-r.
        aug_cond: Tensor of augmentation labels or dict.
        class_labels: [B]
        guidance_scale: [B] or float
        """
        device = x.device
        
        # Unwrap timesteps
        # Check standard MeanFlow call: self.net(z, (t, h), aug_cond) or (z, t, aug_cond)?
        # Original code: self.net(z, (t.view(-1), h.view(-1)), aug_cond)
        t, h = timesteps_tuple
        r = t - h # Reconstruct r

        # Conditions
        # t
        t_tokens = self.t_embedder(t).view(-1, self.num_t_tokens, self.hidden_size)
        # r
        r_tokens = self.r_embedder(r).view(-1, self.num_r_tokens, self.hidden_size)
        
        # Class
        if class_labels is None:
            # Default to null class
            class_labels = torch.full((x.shape[0],), self.num_classes, device=device, dtype=torch.long)
        
        # Embedding
        # If class_labels has dropout applied externally, some might be self.num_classes
        c_tokens = self.class_embedder(class_labels).view(-1, self.num_class_tokens, self.hidden_size)
        
        # Guidance Scale w
        if guidance_scale is None:
            guidance_scale = torch.ones_like(t) # Default 1.0
        elif isinstance(guidance_scale, float):
             guidance_scale = torch.full_like(t, guidance_scale)
        
        w_tokens = self.w_embedder(guidance_scale).view(-1, self.num_w_tokens, self.hidden_size)
        
        # Collect Conditions
        cond_tokens = torch.cat([c_tokens, t_tokens, r_tokens, w_tokens], dim=1)
        
        # Image Patches
        x = self.x_embedder(x) # [B, D, H/p, W/p]
        x = x.flatten(2).transpose(1, 2) # [B, L, D]
        
        # Concatenate
        x_all = torch.cat([cond_tokens, x], dim=1) # [B, L_cond + L_img, D]
        
        # RoPE
        rope_cos, rope_sin = self.get_rope_embeddings(x_all.shape[1], device)
        
        # Process
        for block in self.blocks:
            x_all = block(x_all, rope_cos, rope_sin)
            
        # Extract image tokens
        x_img = x_all[:, self.total_cond_tokens:, :]
        
        # Unpatch
        x_img = self.final_layer(x_img) # [B, L_img, P*P*C]
        
        # Reshape to image
        p = self.patch_size
        h = self.h_grid
        w = self.w_grid
        c = self.in_channels
        x_img = x_img.view(-1, h, w, p, p, c)
        x_img = torch.einsum('nhwpqc->nchpwq', x_img)
        x_img = x_img.reshape(-1, c, h * p, w * p)
        
        return x_img

