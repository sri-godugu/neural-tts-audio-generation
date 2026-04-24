import math
import torch
import torch.nn as nn


def sequence_mask(lengths, max_len=None):
    if max_len is None:
        max_len = lengths.max()
    return torch.arange(max_len, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)


class LayerNorm(nn.Module):
    """Channel-last LayerNorm operating on (B, C, T) tensors."""
    def __init__(self, channels, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta  = nn.Parameter(torch.zeros(channels))
        self.eps   = eps

    def forward(self, x):
        mean = x.mean(1, keepdim=True)
        var  = ((x - mean) ** 2).mean(1, keepdim=True)
        x    = (x - mean) / (var + self.eps).sqrt()
        return x * self.gamma.unsqueeze(-1) + self.beta.unsqueeze(-1)


class MultiHeadAttention(nn.Module):
    def __init__(self, channels, n_heads, dropout=0.0):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = channels // n_heads
        self.qkv  = nn.Conv1d(channels, channels * 3, 1)
        self.out  = nn.Conv1d(channels, channels, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, C, T = x.shape
        h, d = self.n_heads, self.head_dim
        qkv  = self.qkv(x).view(B, 3, h, d, T)
        Q, K, V = qkv[:, 0], qkv[:, 1], qkv[:, 2]         # (B, h, d, T)

        attn = torch.einsum('bhdt,bhds->bhts', Q, K) * (d ** -0.5)
        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, -1e9)
        attn = self.drop(attn.softmax(dim=-1))

        out = torch.einsum('bhts,bhds->bhdt', attn, V).contiguous().view(B, C, T)
        return self.out(out)


class FFN(nn.Module):
    def __init__(self, channels, filter_channels, kernel_size=3, dropout=0.0):
        super().__init__()
        p = kernel_size // 2
        self.c1   = nn.Conv1d(channels, filter_channels, kernel_size, padding=p)
        self.c2   = nn.Conv1d(filter_channels, channels, kernel_size, padding=p)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.drop(torch.relu(self.c1(x)))
        x = self.c2(x)
        return x * mask if mask is not None else x


class EncoderLayer(nn.Module):
    def __init__(self, channels, n_heads, filter_channels, dropout=0.1):
        super().__init__()
        self.attn  = MultiHeadAttention(channels, n_heads, dropout)
        self.ffn   = FFN(channels, filter_channels, dropout=dropout)
        self.norm1 = LayerNorm(channels)
        self.norm2 = LayerNorm(channels)
        self.drop  = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        x = self.norm1(x + self.drop(self.attn(x, mask)))
        x = self.norm2(x + self.drop(self.ffn(x, mask)))
        return x


class TextEncoder(nn.Module):
    """
    Transformer encoder over phoneme/character embeddings.
    Returns hidden states, and the mean/log-variance of the prior p(z|text).
    """

    def __init__(self, n_vocab, out_channels, hidden_channels, filter_channels,
                 n_heads=2, n_layers=6, kernel_size=3, dropout=0.1, gin_channels=0):
        super().__init__()
        self.out_channels = out_channels
        self.embed = nn.Embedding(n_vocab, hidden_channels)
        nn.init.normal_(self.embed.weight, 0.0, hidden_channels ** -0.5)

        self.layers = nn.ModuleList([
            EncoderLayer(hidden_channels, n_heads, filter_channels, dropout)
            for _ in range(n_layers)
        ])
        self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

        if gin_channels > 0:
            self.spk_proj = nn.Linear(gin_channels, hidden_channels)

    def forward(self, x, x_lengths, g=None):
        x    = self.embed(x).transpose(1, 2) * math.sqrt(self.embed.embedding_dim)
        mask = sequence_mask(x_lengths, x.size(2)).unsqueeze(1).float()

        if g is not None and hasattr(self, 'spk_proj'):
            x = x + self.spk_proj(g.squeeze(-1)).unsqueeze(-1)

        for layer in self.layers:
            x = layer(x, mask)

        stats  = self.proj(x) * mask
        m, logs = stats.split(self.out_channels, dim=1)
        return x, m, logs, mask
