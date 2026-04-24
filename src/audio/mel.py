import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MelSpectrogram(nn.Module):
    """
    Differentiable mel spectrogram using PyTorch STFT.
    No librosa dependency at runtime — filterbank is built from first principles.
    """

    def __init__(self, sample_rate=22050, n_fft=1024, hop_length=256,
                 win_length=1024, n_mels=80, f_min=0.0, f_max=None,
                 center=False, power=1.0):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft       = n_fft
        self.hop_length  = hop_length
        self.win_length  = win_length
        self.n_mels      = n_mels
        self.f_min       = f_min
        self.f_max       = f_max or sample_rate / 2.0
        self.center      = center
        self.power       = power

        self.register_buffer('window', torch.hann_window(win_length))
        self.register_buffer('mel_fb', self._build_filterbank())

    def _build_filterbank(self):
        def hz_to_mel(f):
            return 2595.0 * math.log10(1.0 + f / 700.0)
        def mel_to_hz(m):
            return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

        mel_pts = torch.linspace(hz_to_mel(self.f_min), hz_to_mel(self.f_max), self.n_mels + 2)
        hz_pts  = torch.tensor([mel_to_hz(m.item()) for m in mel_pts])
        bins    = torch.floor((self.n_fft + 1) * hz_pts / self.sample_rate).long()

        fb = torch.zeros(self.n_mels, self.n_fft // 2 + 1)
        for m in range(1, self.n_mels + 1):
            lo, mid, hi = bins[m - 1], bins[m], bins[m + 1]
            for k in range(int(lo), int(mid)):
                if mid > lo:
                    fb[m - 1, k] = (k - lo) / (mid - lo)
            for k in range(int(mid), int(hi)):
                if hi > mid:
                    fb[m - 1, k] = (hi - k) / (hi - mid)
        return fb

    def forward(self, waveform):
        """waveform: (B, T) or (T,)  →  (B, n_mels, frames)"""
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if self.center:
            waveform = F.pad(waveform, (self.n_fft // 2, self.n_fft // 2), mode='reflect')

        spec = torch.stft(
            waveform, self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        ).abs() ** self.power                          # (B, freq, T)

        mel = torch.matmul(self.mel_fb, spec)
        return torch.log(mel.clamp(min=1e-5))

    def spec_to_mel(self, spec):
        """Linear spectrogram (B, freq, T) → log-mel (B, n_mels, T)."""
        return torch.log(torch.matmul(self.mel_fb, spec).clamp(min=1e-5))
