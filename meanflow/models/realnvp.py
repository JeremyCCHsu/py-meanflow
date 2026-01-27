import math
from typing import List, Tuple

import torch
import torch.nn as nn


def squeeze(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    assert h % 2 == 0 and w % 2 == 0, "Squeeze expects even spatial dims."
    x = x.view(b, c, h // 2, 2, w // 2, 2)
    x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
    return x.view(b, c * 4, h // 2, w // 2)


def unsqueeze(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w = x.shape
    assert c % 4 == 0, "Unsqueeze expects channel count divisible by 4."
    x = x.view(b, c // 4, 2, 2, h, w)
    x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
    return x.view(b, c // 4, h * 2, w * 2)


class STNet(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels * 2, kernel_size=3, padding=1),
        )
        # Start close to identity for stability.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AffineCoupling(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        mask_type: str,
        mask_parity: int,
        scale: float = 2.0,
        s_clip: float = 5.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.mask_type = mask_type
        self.mask_parity = mask_parity
        self.scale = scale
        self.s_clip = s_clip
        self.st_net = STNet(in_channels, hidden_channels)

    def _mask(self, x: torch.Tensor) -> torch.Tensor:
        if self.mask_type == "checkerboard":
            h, w = x.shape[2], x.shape[3]
            rows = torch.arange(h, device=x.device).view(h, 1)
            cols = torch.arange(w, device=x.device).view(1, w)
            mask = (rows + cols) % 2
            if self.mask_parity:
                mask = 1 - mask
            mask = mask.float().view(1, 1, h, w)
        elif self.mask_type == "channel":
            mask = torch.zeros(1, self.in_channels, 1, 1, device=x.device)
            half = self.in_channels // 2
            if self.mask_parity:
                mask[:, half:] = 1.0
            else:
                mask[:, :half] = 1.0
        else:
            raise ValueError(f"Unsupported mask_type {self.mask_type}")
        return mask

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = self._mask(x)
        x_masked = x * mask
        st = self.st_net(x_masked)
        s, t = st.chunk(2, dim=1)
        s = torch.tanh(s) * self.scale
        if self.s_clip is not None:
            s = torch.clamp(s, -self.s_clip, self.s_clip)
        y = x_masked + (1.0 - mask) * (x * torch.exp(s) + t)
        logdet = ((1.0 - mask) * s).sum(dim=(1, 2, 3))
        return y, logdet

    def inverse(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = self._mask(y)
        y_masked = y * mask
        st = self.st_net(y_masked)
        s, t = st.chunk(2, dim=1)
        s = torch.tanh(s) * self.scale
        if self.s_clip is not None:
            s = torch.clamp(s, -self.s_clip, self.s_clip)
        x_unmasked = (y * (1.0 - mask) - t) * torch.exp(-s)
        x = y_masked + (1.0 - mask) * x_unmasked
        logdet = -((1.0 - mask) * s).sum(dim=(1, 2, 3))
        return x, logdet


class RealNVP(nn.Module):
    """
    RealNVP for images (Dinh et al., 2017).
    Implements affine coupling layers with multi-scale squeezing/splitting.
    """

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        n_levels: int = 3,
        n_checkerboard: int = 4,
        n_channel: int = 4,
        hidden_channels: int = 64,
        scale: float = 2.0,
        alpha: float = 1e-5,
        s_clip: float = 5.0,
    ):
        super().__init__()
        assert image_size % (2**n_levels) == 0, "image_size must be divisible by 2**n_levels"
        self.in_channels = in_channels
        self.image_size = image_size
        self.n_levels = n_levels
        self.n_checkerboard = n_checkerboard
        self.n_channel = n_channel
        self.hidden_channels = hidden_channels
        self.scale = scale
        self.alpha = alpha
        self.s_clip = s_clip
        self.data_dim = in_channels * image_size * image_size

        self.checkerboard_layers = nn.ModuleList()
        self.channel_layers = nn.ModuleList()
        self.do_split: List[bool] = []

        c = in_channels
        for level in range(n_levels):
            checkerboard = nn.ModuleList()
            for i in range(n_checkerboard):
                checkerboard.append(
                    AffineCoupling(
                        in_channels=c,
                        hidden_channels=hidden_channels,
                        mask_type="checkerboard",
                        mask_parity=i % 2,
                        scale=scale,
                        s_clip=s_clip,
                    )
                )
            self.checkerboard_layers.append(checkerboard)

            c = c * 4  # squeeze
            channelwise = nn.ModuleList()
            for i in range(n_channel):
                channelwise.append(
                    AffineCoupling(
                        in_channels=c,
                        hidden_channels=hidden_channels,
                        mask_type="channel",
                        mask_parity=i % 2,
                        scale=scale,
                        s_clip=s_clip,
                    )
                )
            self.channel_layers.append(channelwise)

            if level < n_levels - 1:
                self.do_split.append(True)
                c = c // 2
            else:
                self.do_split.append(False)

    def _logit_transform(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = (x * 255.0 + torch.rand_like(x)) / 256.0
        x = self.alpha + (1.0 - 2.0 * self.alpha) * x
        eps = 1e-6
        x = torch.clamp(x, min=self.alpha + eps, max=1.0 - self.alpha - eps)
        logit = torch.log(x) - torch.log(1.0 - x)
        const = math.log(1.0 - 2.0 * self.alpha)
        logdet = (const - torch.log(x) - torch.log(1.0 - x)).sum(dim=(1, 2, 3))
        return logit, logdet

    def _inv_logit_transform(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.sigmoid(x)
        y = (y - self.alpha) / (1.0 - 2.0 * self.alpha)
        return torch.clamp(y, 0.0, 1.0)

    def _base_log_prob(self, z: torch.Tensor) -> torch.Tensor:
        return (-0.5 * (z**2 + math.log(2 * math.pi))).sum(dim=(1, 2, 3))

    def _z_shapes(self, samples_shape: Tuple[int, int, int, int]) -> List[Tuple[int, int, int, int]]:
        b, c, h, w = samples_shape
        shapes: List[Tuple[int, int, int, int]] = []
        for level in range(self.n_levels):
            c = c * 4
            h = h // 2
            w = w // 2
            if self.do_split[level]:
                shapes.append((b, c // 2, h, w))
                c = c // 2
        shapes.append((b, c, h, w))
        return shapes

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x, logdet = self._logit_transform(x)
        logdet = logdet.double()

        z_list = []
        for level in range(self.n_levels):
            for layer in self.checkerboard_layers[level]:
                x, ld = layer(x)
                logdet = logdet + ld
            x = squeeze(x)
            for layer in self.channel_layers[level]:
                x, ld = layer(x)
                logdet = logdet + ld
            if self.do_split[level]:
                x, z = x.chunk(2, dim=1)
                z_list.append(z)
        z_list.append(x)

        log_pz = torch.zeros_like(logdet, dtype=torch.float64)
        for z in z_list:
            log_pz = log_pz + self._base_log_prob(z).double()

        log_prob = log_pz + logdet
        nll = -log_prob.mean()
        # Report discrete NLL/bpd (adds constant; does not change gradients).
        nll_discrete = nll + self.data_dim * math.log(256.0)
        bpd = nll_discrete / (math.log(2.0) * self.data_dim)
        return nll_discrete, bpd

    def sample(self, samples_shape: Tuple[int, int, int, int], net=None, device=None) -> torch.Tensor:
        if device is None:
            device = next(self.parameters()).device

        z_shapes = self._z_shapes(samples_shape)
        z_list = [torch.randn(shape, device=device) for shape in z_shapes]

        x = z_list[-1]
        z_index = len(z_list) - 2

        for level in reversed(range(self.n_levels)):
            if self.do_split[level]:
                z = z_list[z_index]
                z_index -= 1
                x = torch.cat([z, x], dim=1)

            for layer in reversed(self.channel_layers[level]):
                x, _ = layer.inverse(x)

            x = unsqueeze(x)

            for layer in reversed(self.checkerboard_layers[level]):
                x, _ = layer.inverse(x)

        x = self._inv_logit_transform(x)
        return x * 2.0 - 1.0
