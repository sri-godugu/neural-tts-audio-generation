import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import TextEncoder, sequence_mask
from .posterior_encoder import PosteriorEncoder
from .flow import ResidualCouplingBlock
from .duration_predictor import StochasticDurationPredictor
from .decoder import Generator


def generate_path(durations, mask):
    """Convert integer durations (B, T_text) to a hard attention path (B, T_text, T_mel)."""
    b, t_x = durations.shape
    t_y    = int(durations.sum(dim=1).max().item())
    path   = torch.zeros(b, t_x, t_y, device=durations.device)
    cum    = torch.cumsum(durations, dim=1)
    for b_i in range(b):
        for x_i in range(t_x):
            start = int(cum[b_i, x_i - 1].item()) if x_i > 0 else 0
            end   = int(cum[b_i, x_i].item())
            path[b_i, x_i, start:end] = 1
    return path * mask


def rand_slice(x, x_lengths, segment_size):
    """Randomly slice a fixed-size segment from each item in a batch."""
    b, d, t  = x.shape
    max_start = (x_lengths - segment_size).clamp(min=0)
    starts    = (torch.rand(b, device=x.device) * max_start).long()
    slices    = torch.stack([x[i, :, starts[i]:starts[i] + segment_size] for i in range(b)])
    return slices, starts


class VITS(nn.Module):
    """
    VITS: Conditional Variational Autoencoder with Adversarial Learning
    for End-to-End Text-to-Speech.

    Training:  text + spectrogram  →  {waveform, KL, duration, alignment}
    Inference: text                →  waveform (single forward pass, no AR)

    Reference: Kim et al. NeurIPS 2021  https://arxiv.org/abs/2106.06103
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.segment_size = cfg.get('segment_size', 8192)
        n_vocab    = cfg['n_vocab']
        out_ch     = cfg.get('inter_channels', 192)
        hidden_ch  = cfg.get('hidden_channels', 192)
        filter_ch  = cfg.get('filter_channels', 768)
        n_heads    = cfg.get('n_heads', 2)
        n_layers   = cfg.get('n_layers', 6)
        k_size     = cfg.get('kernel_size', 3)
        dropout    = cfg.get('dropout', 0.1)
        n_speakers = cfg.get('n_speakers', 0)
        gin_ch     = cfg.get('gin_channels', 0)
        spec_ch    = cfg.get('spec_channels', 513)

        self.n_speakers = n_speakers
        if n_speakers > 1:
            self.emb_g = nn.Embedding(n_speakers, gin_ch)

        self.enc_p = TextEncoder(
            n_vocab, out_ch, hidden_ch, filter_ch,
            n_heads, n_layers, k_size, dropout,
            gin_channels=gin_ch if n_speakers > 1 else 0,
        )
        self.enc_q = PosteriorEncoder(
            spec_ch, out_ch, hidden_ch,
            kernel_size=5, dilation_rate=1, n_layers=16, gin_channels=gin_ch,
        )
        self.flow = ResidualCouplingBlock(
            out_ch, hidden_ch, kernel_size=5, dilation_rate=1,
            n_layers=4, n_flows=4, gin_channels=gin_ch,
        )
        self.dp = StochasticDurationPredictor(
            hidden_ch, 256, kernel_size=3, dropout=0.5,
            n_flows=4, gin_channels=gin_ch,
        )
        self.dec = Generator(
            in_channels=out_ch,
            upsample_rates=cfg.get('upsample_rates', (8, 8, 2, 2)),
            upsample_kernel_sizes=cfg.get('upsample_kernel_sizes', (16, 16, 4, 4)),
            upsample_initial_channel=cfg.get('upsample_initial_channel', 512),
            resblock_kernel_sizes=cfg.get('resblock_kernel_sizes', (3, 7, 11)),
            resblock_dilation_sizes=cfg.get('resblock_dilation_sizes', ((1,3,5),(1,3,5),(1,3,5))),
            gin_channels=gin_ch,
        )

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------

    def forward(self, x, x_lengths, y, y_lengths, sid=None):
        g = self.emb_g(sid).unsqueeze(-1) if self.n_speakers > 1 and sid is not None else None

        x_h, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, g=g)
        z,   m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)
        z_p = self.flow(z, y_mask, g=g)

        # Soft monotonic alignment: score text positions against each mel frame
        with torch.no_grad():
            sp_sq_r = torch.exp(-2 * logs_p)
            neg_cent = (
                torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, 1, keepdim=True)
                + torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), sp_sq_r)
                + torch.matmul(z_p.transpose(1, 2), m_p * sp_sq_r)
                + torch.sum(-0.5 * (m_p ** 2) * sp_sq_r, 1, keepdim=True)
            )
            attn_mask = x_mask.unsqueeze(2) * y_mask.unsqueeze(-1)
            attn = neg_cent.softmax(dim=2) * attn_mask        # (B, T_y, T_x)

        w = attn.sum(2).unsqueeze(1)                           # durations (B,1,T_x)
        logw_hat, _ = self.dp(x_h, x_mask, w=w, g=g)
        l_length = F.mse_loss(logw_hat, torch.log(w.clamp(min=1e-5)) * x_mask,
                              reduction='sum') / x_mask.sum()

        # Expand text hidden to mel length
        m_p   = torch.matmul(attn, m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn, logs_p.transpose(1, 2)).transpose(1, 2)

        z_slice, ids = rand_slice(z, y_lengths, self.segment_size)
        audio = self.dec(z_slice, g=g)

        return audio, l_length, attn, ids, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def infer(self, x, x_lengths, sid=None,
              noise_scale=0.667, noise_scale_w=0.8, length_scale=1.0):
        g = self.emb_g(sid).unsqueeze(-1) if self.n_speakers > 1 and sid is not None else None

        x_h, m_p, logs_p, x_mask = self.enc_p(x, x_lengths, g=g)

        # Sample durations
        logw = self.dp(x_h, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)
        w_ceil = torch.ceil(torch.exp(logw) * x_mask * length_scale)
        y_lengths = w_ceil.squeeze(1).sum(1).long().clamp(min=1)
        y_mask = sequence_mask(y_lengths).unsqueeze(1).float()

        # Hard alignment from predicted durations
        attn = generate_path(w_ceil.squeeze(1).long(), x_mask.squeeze(1).bool())
        m_p    = torch.matmul(attn, m_p.transpose(1, 2)).transpose(1, 2)
        logs_p = torch.matmul(attn, logs_p.transpose(1, 2)).transpose(1, 2)

        z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
        z   = self.flow(z_p, y_mask, g=g, reverse=True)
        audio = self.dec(z * y_mask, g=g)
        return audio, attn, y_mask, (z, z_p, m_p, logs_p)
