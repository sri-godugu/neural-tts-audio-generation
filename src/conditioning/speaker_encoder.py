import torch
import torch.nn as nn


class SpeakerEmbedding(nn.Module):
    """Lookup-table speaker embedding for known speaker IDs."""

    def __init__(self, n_speakers, embedding_dim):
        super().__init__()
        self.embed = nn.Embedding(n_speakers, embedding_dim)

    def forward(self, speaker_ids):
        return self.embed(speaker_ids).unsqueeze(-1)   # (B, dim, 1)


class ReferenceEncoder(nn.Module):
    """
    Reference encoder for zero-shot voice cloning / style transfer.
    Encodes a reference mel spectrogram to a fixed-size speaker embedding
    without requiring a known speaker ID at inference time.

    Architecture: stack of strided Conv2d → GRU → linear projection.
    """

    def __init__(self, n_mels=80, ref_filters=(32, 32, 64, 64, 128, 128),
                 kernel=3, strides=(2, 2, 2, 2, 2), out_dim=128):
        super().__init__()
        chs = [1] + list(ref_filters)
        self.convs = nn.ModuleList([
            nn.Conv2d(chs[i], chs[i + 1], kernel,
                      stride=(strides[i] if i < len(strides) else 1, 1),
                      padding=kernel // 2)
            for i in range(len(ref_filters))
        ])
        self.bns = nn.ModuleList([nn.BatchNorm2d(c) for c in ref_filters])

        # Compute frequency dim after strides
        freq = n_mels
        for s in strides:
            freq = (freq + 2 * (kernel // 2) - kernel) // s + 1

        self.gru  = nn.GRU(ref_filters[-1] * freq, out_dim, batch_first=True)
        self.proj = nn.Linear(out_dim, out_dim)

    def forward(self, mel):
        """mel: (B, n_mels, T) or (B, 1, T, n_mels)"""
        if mel.dim() == 3:
            mel = mel.unsqueeze(1).transpose(2, 3)   # (B, 1, n_mels, T) → (B, 1, T, n_mels)
            mel = mel.transpose(2, 3)                 # back to (B, 1, n_mels, T) — handled below
            mel = mel.permute(0, 1, 3, 2)            # (B, 1, T, n_mels)

        x = mel
        for conv, bn in zip(self.convs, self.bns):
            x = torch.relu(bn(conv(x)))

        B, C, T_, F = x.shape
        x = x.permute(0, 2, 1, 3).contiguous().view(B, T_, C * F)
        _, h = self.gru(x)
        return self.proj(h.squeeze(0)).unsqueeze(-1)   # (B, out_dim, 1)
