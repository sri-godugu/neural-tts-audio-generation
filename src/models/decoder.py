import torch
import torch.nn as nn
import torch.nn.functional as F

LRELU = 0.1


class ResBlock(nn.Module):
    """Multi-dilation residual block from HiFi-GAN."""

    def __init__(self, channels, kernel_size=3, dilations=(1, 3, 5)):
        super().__init__()
        self.layers = nn.ModuleList()
        for d in dilations:
            p = (kernel_size * d - d) // 2
            self.layers.append(nn.Sequential(
                nn.Conv1d(channels, channels, kernel_size, dilation=d, padding=p),
                nn.LeakyReLU(LRELU),
                nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2),
            ))

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(F.leaky_relu(x, LRELU))
        return x


class Generator(nn.Module):
    """
    HiFi-GAN V1 generator used as the VITS decoder.
    Converts latent z directly to a raw waveform via progressive upsampling.
    Each upsampling stage is followed by a stack of multi-resolution ResBlocks.
    """

    def __init__(self, in_channels=192,
                 upsample_rates=(8, 8, 2, 2),
                 upsample_kernel_sizes=(16, 16, 4, 4),
                 upsample_initial_channel=512,
                 resblock_kernel_sizes=(3, 7, 11),
                 resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
                 gin_channels=0):
        super().__init__()
        self.n_up    = len(upsample_rates)
        self.n_res   = len(resblock_kernel_sizes)

        self.conv_pre = nn.Conv1d(in_channels, upsample_initial_channel, 7, padding=3)

        ch = upsample_initial_channel
        self.ups     = nn.ModuleList()
        self.resblks = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                nn.ConvTranspose1d(ch, ch // 2, k, stride=u, padding=(k - u) // 2)
            )
            ch //= 2
            for kr, dr in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblks.append(ResBlock(ch, kr, dr))

        self.conv_post = nn.Conv1d(ch, 1, 7, padding=3, bias=False)
        if gin_channels > 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    def forward(self, x, g=None):
        x = self.conv_pre(x)
        if g is not None and hasattr(self, 'cond'):
            x = x + self.cond(g)

        rb = 0
        for i, up in enumerate(self.ups):
            x = F.leaky_relu(x, LRELU)
            x = up(x)
            xs = None
            for _ in range(self.n_res):
                out = self.resblks[rb](x)
                xs  = out if xs is None else xs + out
                rb += 1
            x = xs / self.n_res

        return torch.tanh(self.conv_post(F.leaky_relu(x, LRELU)))
