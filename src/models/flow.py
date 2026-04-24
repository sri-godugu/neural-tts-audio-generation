import torch
import torch.nn as nn
from .posterior_encoder import WaveNet


class ResidualCouplingLayer(nn.Module):
    """
    Affine coupling layer: splits z into (z0, z1), transforms z1 via a
    small WaveNet conditioned on z0.  Bijective and analytically invertible.
    """

    def __init__(self, channels, hidden_channels, kernel_size,
                 dilation_rate, n_layers, gin_channels=0):
        super().__init__()
        half = channels // 2
        self.half = half
        self.enc  = WaveNet(half, hidden_channels, kernel_size,
                            dilation_rate, n_layers, gin_channels)
        self.post = nn.Conv1d(hidden_channels, half, 1)
        nn.init.zeros_(self.post.weight)
        nn.init.zeros_(self.post.bias)

    def forward(self, x, x_mask=None, g=None, reverse=False):
        m = x_mask if x_mask is not None else 1
        x0, x1 = x.split(self.half, dim=1)
        h    = self.enc(x0, x_mask, g)
        bias = self.post(h) * m
        x1   = x1 - bias if reverse else x1 + bias
        return torch.cat([x0, x1], dim=1)


class Flip(nn.Module):
    def forward(self, x, *args, **kwargs):
        return x.flip(1)


class ResidualCouplingBlock(nn.Module):
    """
    Stack of residual coupling layers with channel-flip between each pair,
    forming an expressive normalising flow.
    """

    def __init__(self, channels, hidden_channels, kernel_size,
                 dilation_rate, n_layers, n_flows=4, gin_channels=0):
        super().__init__()
        self.flows = nn.ModuleList()
        for _ in range(n_flows):
            self.flows.append(ResidualCouplingLayer(
                channels, hidden_channels, kernel_size,
                dilation_rate, n_layers, gin_channels,
            ))
            self.flows.append(Flip())

    def forward(self, x, x_mask=None, g=None, reverse=False):
        for flow in (reversed(self.flows) if reverse else self.flows):
            x = flow(x, x_mask=x_mask, g=g, reverse=reverse) \
                if isinstance(flow, ResidualCouplingLayer) \
                else flow(x)
        return x
