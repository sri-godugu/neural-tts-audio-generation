"""
Unit tests for VITS model components.
Run with: pytest tests/test_model.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import torch

from src.models.encoder import TextEncoder
from src.models.posterior_encoder import PosteriorEncoder
from src.models.flow import ResidualCouplingBlock
from src.models.duration_predictor import StochasticDurationPredictor
from src.models.decoder import Generator
from src.models.discriminator import MultiPeriodDiscriminator
from src.models.vits import VITS


# ── Minimal config ──────────────────────────────────────────────────────

def minimal_cfg():
    return {
        'n_vocab':            148,
        'hidden_channels':    64,
        'filter_channels':    128,
        'n_heads':            2,
        'n_layers':           2,
        'kernel_size':        3,
        'p_dropout':          0.0,
        'in_channels':        80,
        'out_channels':       64,
        'n_layers_enc':       4,
        'kernel_size_enc':    5,
        'n_flows':            2,
        'n_layers_flow':      2,
        'n_layers_sdp':       2,
        'upsample_rates':            [8, 8],
        'upsample_initial_channel':  64,
        'upsample_kernel_sizes':     [16, 16],
        'resblock_kernel_sizes':     [3, 7],
        'resblock_dilation_sizes':   [[1, 3], [1, 3]],
        'segment_size':       512,
        'n_speakers':         1,
        'speaker_embed_dim':  64,
        'use_prosody':        False,
        'n_f0_bins':          64,
        'n_energy_bins':      64,
        'prosody_embed_dim':  32,
    }


# ── Text encoder ────────────────────────────────────────────────────────

class TestTextEncoder:
    def test_output_shape(self):
        cfg = minimal_cfg()
        enc = TextEncoder(cfg['n_vocab'], cfg['hidden_channels'],
                          cfg['filter_channels'], cfg['n_heads'],
                          cfg['n_layers'], cfg['kernel_size'],
                          cfg['p_dropout'])
        x = torch.randint(0, cfg['n_vocab'], (2, 20))
        x_len = torch.LongTensor([20, 15])
        out, m, logs, mask = enc(x, x_len)
        assert out.shape   == (2, cfg['hidden_channels'], 20)
        assert m.shape     == out.shape
        assert logs.shape  == out.shape
        assert mask.shape  == (2, 1, 20)

    def test_padding_masked(self):
        cfg = minimal_cfg()
        enc = TextEncoder(cfg['n_vocab'], cfg['hidden_channels'],
                          cfg['filter_channels'], cfg['n_heads'],
                          cfg['n_layers'], cfg['kernel_size'],
                          cfg['p_dropout'])
        x = torch.randint(0, cfg['n_vocab'], (1, 10))
        x_len = torch.LongTensor([5])
        _, _, _, mask = enc(x, x_len)
        # Positions 5..9 should be masked (0)
        assert mask[0, 0, 5:].sum() == 0


# ── Posterior encoder ───────────────────────────────────────────────────

class TestPosteriorEncoder:
    def test_output_shape(self):
        cfg = minimal_cfg()
        enc = PosteriorEncoder(cfg['in_channels'], cfg['out_channels'],
                               cfg['hidden_channels'], cfg['n_layers_enc'],
                               cfg['kernel_size_enc'])
        spec = torch.randn(2, cfg['in_channels'], 50)
        spec_len = torch.LongTensor([50, 40])
        z, m, logs, mask = enc(spec, spec_len)
        assert z.shape == (2, cfg['out_channels'], 50)

    def test_reparametrize_stochastic(self):
        cfg = minimal_cfg()
        enc = PosteriorEncoder(cfg['in_channels'], cfg['out_channels'],
                               cfg['hidden_channels'], cfg['n_layers_enc'],
                               cfg['kernel_size_enc'])
        enc.train()
        spec = torch.randn(1, cfg['in_channels'], 30)
        spec_len = torch.LongTensor([30])
        z1, _, _, _ = enc(spec, spec_len)
        z2, _, _, _ = enc(spec, spec_len)
        assert not torch.allclose(z1, z2)


# ── Normalizing flow ─────────────────────────────────────────────────────

class TestFlow:
    def test_forward_inverse(self):
        cfg = minimal_cfg()
        flow = ResidualCouplingBlock(cfg['out_channels'], cfg['hidden_channels'],
                                     5, 1, cfg['n_flows'])
        z = torch.randn(2, cfg['out_channels'], 40)
        mask = torch.ones(2, 1, 40)
        z_p  = flow(z, mask)
        z_r  = flow(z_p, mask, reverse=True)
        assert torch.allclose(z, z_r, atol=1e-4), \
            f"max diff: {(z - z_r).abs().max().item()}"


# ── Duration predictor ──────────────────────────────────────────────────

class TestDurationPredictor:
    def test_training_returns_logw(self):
        cfg = minimal_cfg()
        sdp = StochasticDurationPredictor(cfg['hidden_channels'],
                                          cfg['hidden_channels'] // 2,
                                          3, cfg['n_layers_sdp'])
        h  = torch.randn(2, cfg['hidden_channels'], 15)
        wl = torch.rand(2, 1, 15)
        x_mask = torch.ones(2, 1, 15)
        w = torch.randint(1, 5, (2, 1, 15)).float()
        logw, loss_w = sdp(h, x_mask, w=w, g=None)
        assert logw.shape == (2, 1, 15)
        assert loss_w.numel() == 1

    def test_inference_samples_durations(self):
        cfg = minimal_cfg()
        sdp = StochasticDurationPredictor(cfg['hidden_channels'],
                                          cfg['hidden_channels'] // 2,
                                          3, cfg['n_layers_sdp'])
        h  = torch.randn(1, cfg['hidden_channels'], 10)
        x_mask = torch.ones(1, 1, 10)
        logw = sdp(h, x_mask, reverse=True)
        assert logw.shape == (1, 1, 10)


# ── HiFi-GAN decoder ────────────────────────────────────────────────────

class TestGenerator:
    def test_output_length(self):
        cfg = minimal_cfg()
        gen = Generator(cfg['hidden_channels'],
                        cfg['upsample_rates'],
                        cfg['upsample_initial_channel'],
                        cfg['upsample_kernel_sizes'],
                        cfg['resblock_kernel_sizes'],
                        cfg['resblock_dilation_sizes'])
        z = torch.randn(1, cfg['hidden_channels'], 10)
        y = gen(z)
        upsample = 1
        for r in cfg['upsample_rates']:
            upsample *= r
        assert y.shape == (1, 1, 10 * upsample)


# ── Discriminator ───────────────────────────────────────────────────────

class TestDiscriminator:
    def test_real_fake_shape(self):
        mpd = MultiPeriodDiscriminator()
        real = torch.randn(2, 1, 8192)
        fake = torch.randn(2, 1, 8192)
        r_out, f_out, r_fm, f_fm = mpd(real, fake)
        assert len(r_out) == 5
        assert len(f_out) == 5


# ── Full VITS forward pass ───────────────────────────────────────────────

class TestVITS:
    def _build(self):
        return VITS(minimal_cfg())

    def test_training_forward_shapes(self):
        model = self._build()
        model.eval()
        B, T_tok, T_mel = 2, 15, 50
        x     = torch.randint(0, 148, (B, T_tok))
        x_len = torch.LongTensor([T_tok, 10])
        y     = torch.randn(B, 80, T_mel)
        y_len = torch.LongTensor([T_mel, 40])
        audio, l_len, attn, ids, x_mask, y_mask, extras = \
            model(x, x_len, y, y_len)
        z, z_p, m_p, logs_p, m_q, logs_q = extras
        upsample = 1
        cfg = minimal_cfg()
        for r in cfg['upsample_rates']:
            upsample *= r
        seg = cfg['segment_size']
        assert audio.shape == (B, 1, seg)

    def test_inference_no_grad(self):
        model = self._build()
        model.eval()
        x     = torch.randint(0, 148, (1, 10))
        x_len = torch.LongTensor([10])
        audio = model.infer(x, x_len)
        assert audio.dim() == 3
        assert audio.shape[1] == 1
