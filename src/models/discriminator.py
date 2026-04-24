import torch
import torch.nn as nn
import torch.nn.functional as F

LRELU = 0.1


class DiscriminatorP(nn.Module):
    """Sub-discriminator for one period in the Multi-Period Discriminator."""

    def __init__(self, period, kernel_size=5, stride=3):
        super().__init__()
        self.period = period
        ch = [1, 32, 128, 512, 1024, 1024]
        self.convs = nn.ModuleList([
            nn.utils.weight_norm(
                nn.Conv2d(ch[i], ch[i+1], (kernel_size, 1), (stride, 1), (2, 0))
            )
            for i in range(len(ch) - 1)
        ])
        self.conv_post = nn.utils.weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, x):
        fmap = []
        b, c, t = x.shape
        if t % self.period:
            x = F.pad(x, (0, self.period - t % self.period), 'reflect')
        x = x.view(b, c, -1, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), LRELU)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class MultiPeriodDiscriminator(nn.Module):
    """MPD: five sub-discriminators with periods 2, 3, 5, 7, 11."""

    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discs = nn.ModuleList([DiscriminatorP(p) for p in periods])

    def forward(self, real, fake):
        r_outs, f_outs, r_fmaps, f_fmaps = [], [], [], []
        for d in self.discs:
            r, rf = d(real)
            f, ff = d(fake)
            r_outs.append(r);  f_outs.append(f)
            r_fmaps.append(rf); f_fmaps.append(ff)
        return r_outs, f_outs, r_fmaps, f_fmaps
