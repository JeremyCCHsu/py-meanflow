import torch
from models.meanflow import MeanFlow
from models.time_sampler import sample_two_timesteps


class ImprovedMeanFlow(MeanFlow):
    """
    Improved MeanFlow (iMF) implementation.
    Reference: https://arxiv.org/abs/2512.02012
    """       
    def forward_with_loss(self, x, aug_cond, **kwargs):
        device = x.device
        
        # Sample guidance_scale if not provided
        if 'guidance_scale' not in kwargs or kwargs['guidance_scale'] is None:
            # Sample uniform [1, 4] for training
            kwargs['guidance_scale'] = torch.rand((x.shape[0],), device=device) * 3.0 + 1.0

        e = torch.randn_like(x).to(device)
        t, r = sample_two_timesteps(self.args, num_samples=x.shape[0], device=device)
        t, r = t.view(-1, 1, 1, 1), r.view(-1, 1, 1, 1)

        z = (1 - t) * x + t * e
        v = e - x

        # define network function with kwargs captured
        def u_func(z, t, r):
            h = t - r
            # Note: inputs to u_func might be (N, 1, 1, 1) but net expects flat t/h for DiT usually.
            # But the original code passed (t.view(-1), h.view(-1)).
            # We follow that pattern.
            return self.net(z, (t.view(-1), h.view(-1)), aug_cond, **kwargs)

        dtdt = torch.ones_like(t)
        drdt = torch.zeros_like(r)

        # iMF: Use predicted velocity as tangent
        # v = u(z, t, t) -> r=t => h=0
        v_tangent = u_func(z, t, t).detach()
        v_target = v # Straight path target

        with torch.amp.autocast("cuda", enabled=False):
            u_pred, dudt = torch.func.jvp(u_func, (z, t, r), (v_tangent, dtdt, drdt))
        
            u_tgt = (v_target - (t - r) * dudt).detach()

            loss = (u_pred - u_tgt)**2
            loss = loss.sum(dim=(1, 2, 3))  # squared l2 loss
            
            # adaptive weighting
            adp_wt = (loss.detach() + self.args.norm_eps) ** self.args.norm_p
            loss = loss / adp_wt

            loss = loss.mean()  # mean over batch dimension
        
        return loss

    def sample(self, samples_shape, net=None, device=None, **kwargs):
        net = net if net is not None else self.net_ema                

        e = torch.randn(samples_shape, dtype=torch.float32, device=device)
        z_1 = e
        t = torch.ones(samples_shape[0], device=device)
        r = torch.zeros(samples_shape[0], device=device)
        # Pass kwargs (like guidance_scale) to net
        u = net(z_1, (t, t - r), aug_cond=None, **kwargs)
        z_0 = z_1 - u
        return z_0
