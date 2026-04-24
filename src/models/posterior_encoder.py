import torch
import torch.nn as nn
from .encoder import sequence_mask


class WaveNetLayer(nn.Module):
    """Single dilated residual layer used in both WaveNet and the posterior encoder."""

    def __init__(self, hidden_channels, kernel_size, dilation, gin_channels=0):
        super().__init__()
        pad = (kernel_size * dilation - dilation) // 2
        self.conv = nn.Conv1d(hidden_channels, 2 * hidden_channels,
                              kernel_size, dilation=dilation, padding=pad)
        self.res_skip = nn.Conv1d(hidden_channels, 2 * hidden_channels, 1)
        if gin_channels > 0:
            self.cond = nn.Conv1d(gin_channels, 2 * hidden_channels, 1)

    def forward(self, x, g=None):
        h = self.conv(x)
        if g is not None and hasattr(self, 'cond'):
            h = h + self.cond(g)
        h_t = torch.tanh(h[:, :h.shape[1] // 2])
        h_s = torch.sigmoid(h[:, h.shape[1] // 2:])
        h   = h_t * h_s
        rs  = self.res_skip(h)
        return rs[:, :x.shape[1]], rs[:, x.shape[1]:]   # (residual, skip)


class WaveNet(nn.Module):
    """Stack of dilated residual WaveNet layers."""

    def __init__(self, in_channels, hidden_channels, kernel_size,
                 dilation_rate, n_layers, gin_channels=0):
        super().__init__()
        self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
        self.layers = nn.ModuleList([
            WaveNetLayer(hidden_channels, kernel_size, dilation_rate ** i, gin_channels)
            for i in range(n_layers)
        ])

    def forward(self, x, x_mask=None, g=None):
        x = self.pre(x) * (x_mask if x_mask is not None else 1)
        skip_sum = 0
        for layer in self.layers:
            res, skip = layer(x, g)
            x = (x + res) * (x_mask if x_mask is not None else 1)
            skip_sum = skip_sum + skip
        return skip_sum * (x_mask if x_mask is not None else 1)


class PosteriorEncoder(nn.Module):
    """
    Encodes the linear spectrogram to the posterior q(z|x_mel, speaker).
    Only active during training — at inference, z is sampled from the prior.
    """

    def __init__(self, in_channels, out_channels, hidden_channels,
                 kernel_size=5, dilation_rate=1, n_layers=16, gin_channels=0):
        super().__init__()
        self.out_channels = out_channels
        self.pre  = nn.Conv1d(in_channels, hidden_channels, 1)
        self.enc  = WaveNet(hidden_channels, hidden_channels, kernel_size,
                            dilation_rate, n_layers, gin_channels)
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

    def forward(self, x, x_lengths, g=None):
        x_mask = sequence_mask(x_lengths, x.size(2)).unsqueeze(1).float()
        x  = self.pre(x) * x_mask
        x  = self.enc(x, x_mask, g)
        stats = self.proj(x) * x_mask
        m, logs = stats.split(self.out_channels, dim=1)
        z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
        return z, m, logs, x_mask
