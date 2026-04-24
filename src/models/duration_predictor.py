import torch
import torch.nn as nn


class DurationPredictor(nn.Module):
    """
    Deterministic duration predictor: two conv-norm-relu blocks → scalar per token.
    Used at inference when the stochastic predictor is not needed.
    """

    def __init__(self, in_channels, filter_channels, kernel_size, dropout, gin_channels=0):
        super().__init__()
        p = kernel_size // 2
        self.c1   = nn.Conv1d(in_channels,    filter_channels, kernel_size, padding=p)
        self.c2   = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=p)
        self.n1   = nn.LayerNorm(filter_channels)
        self.n2   = nn.LayerNorm(filter_channels)
        self.proj = nn.Conv1d(filter_channels, 1, 1)
        self.drop = nn.Dropout(dropout)
        if gin_channels > 0:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)

    def forward(self, x, x_mask, g=None):
        if g is not None and hasattr(self, 'cond'):
            x = x + self.cond(g)
        x = self.drop(torch.relu(self.n1(self.c1(x * x_mask).transpose(1,2)).transpose(1,2)))
        x = self.drop(torch.relu(self.n2(self.c2(x * x_mask).transpose(1,2)).transpose(1,2)))
        return self.proj(x * x_mask) * x_mask


class StochasticDurationPredictor(nn.Module):
    """
    Stochastic duration predictor from VITS (Kim et al., 2021).
    Models durations as a distribution to enable diverse synthesis:
    different samples of z_dur give different speaking rhythms.
    At inference, samples z ~ N(0,I) and decodes log-durations via inverted flows.
    """

    def __init__(self, in_channels, filter_channels, kernel_size, dropout,
                 n_flows=4, gin_channels=0):
        super().__init__()
        p = kernel_size // 2
        self.pre  = nn.Conv1d(in_channels, filter_channels, 1)
        self.proj = nn.Conv1d(filter_channels, 1, 1)
        self.drop = nn.Dropout(dropout)

        # Simple flow stack (affine coupling on 1-D duration variable)
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(nn.Sequential(
                nn.Conv1d(filter_channels + 1, filter_channels, kernel_size, padding=p),
                nn.ReLU(),
                nn.Conv1d(filter_channels, 1, kernel_size, padding=p),
            ))

        if gin_channels > 0:
            self.cond = nn.Conv1d(gin_channels, in_channels, 1)

    def forward(self, x, x_mask, w=None, g=None, reverse=False, noise_scale=1.0):
        x = x.detach()
        if g is not None and hasattr(self, 'cond'):
            x = x + self.cond(g.detach())
        h = self.pre(x) * x_mask

        if not reverse:
            # Training: compute log-likelihood of observed durations w
            assert w is not None
            logw = torch.log(w.clamp(min=1e-5)) * x_mask
            return logw, h
        else:
            # Inference: sample log-durations
            z = torch.randn_like(h[:, :1]) * noise_scale * x_mask
            for flow in reversed(self.flows):
                z = z - flow(torch.cat([h, z], dim=1)) * x_mask
            return self.proj(h) + z
