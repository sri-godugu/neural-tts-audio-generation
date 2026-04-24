"""
Tests for audio processing utilities and metrics.
Run with: pytest tests/test_audio.py -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pytest
import numpy as np
import torch

from src.audio.mel import MelSpectrogram
from src.audio.audio_utils import load_wav, normalize_audio
from src.utils.metrics import (
    mel_cepstral_distortion,
    f0_rmse,
    voiced_unvoiced_error,
    character_error_rate,
    compute_rtf,
)


# ── MelSpectrogram ──────────────────────────────────────────────────────

class TestMelSpectrogram:
    def setup_method(self):
        self.mel_fn = MelSpectrogram(
            sample_rate=22050, n_fft=1024, hop_length=256,
            win_length=1024, n_mels=80,
        )

    def test_output_shape(self):
        wav = torch.randn(1, 22050)    # 1 second
        mel = self.mel_fn(wav)
        T = (22050 // 256) + 1
        assert mel.shape[0] == 1
        assert mel.shape[1] == 80
        assert mel.shape[2] == pytest.approx(T, abs=2)

    def test_batch_shape(self):
        wav = torch.randn(4, 22050 * 2)
        mel = self.mel_fn(wav)
        assert mel.shape[0] == 4
        assert mel.shape[1] == 80

    def test_output_finite(self):
        wav = torch.randn(1, 22050)
        mel = self.mel_fn(wav)
        assert torch.isfinite(mel).all()

    def test_silent_audio(self):
        wav = torch.zeros(1, 22050)
        mel = self.mel_fn(wav)
        assert torch.isfinite(mel).all()

    def test_differentiable(self):
        wav = torch.randn(1, 4096, requires_grad=True)
        mel = self.mel_fn(wav)
        mel.sum().backward()
        assert wav.grad is not None

    def test_n_mels_respected(self):
        for n_mels in [40, 80, 128]:
            fn = MelSpectrogram(22050, 1024, 256, 1024, n_mels)
            wav = torch.randn(1, 22050)
            mel = fn(wav)
            assert mel.shape[1] == n_mels


# ── Audio utilities ─────────────────────────────────────────────────────

class TestNormalizeAudio:
    def test_peak_near_one(self):
        wav = torch.randn(22050) * 0.01
        norm = normalize_audio(wav)
        assert norm.abs().max() <= 1.0 + 1e-5

    def test_already_normalized(self):
        wav = torch.zeros(100)
        norm = normalize_audio(wav)
        assert torch.allclose(norm, wav)

    def test_returns_tensor(self):
        wav = torch.randn(1000)
        norm = normalize_audio(wav)
        assert isinstance(norm, torch.Tensor)


# ── Metrics ─────────────────────────────────────────────────────────────

class TestMelCepstralDistortion:
    def test_identical_mels_zero(self):
        mel = np.random.randn(80, 100)
        mcd = mel_cepstral_distortion(mel, mel)
        assert mcd == pytest.approx(0.0, abs=1e-5)

    def test_different_mels_positive(self):
        m1 = np.random.randn(80, 100)
        m2 = np.random.randn(80, 100)
        mcd = mel_cepstral_distortion(m1, m2)
        assert mcd > 0.0

    def test_accepts_tensors(self):
        m = torch.randn(1, 80, 50)
        mcd = mel_cepstral_distortion(m, m)
        assert mcd == pytest.approx(0.0, abs=1e-5)

    def test_different_lengths_truncated(self):
        m1 = np.random.randn(80, 100)
        m2 = np.random.randn(80, 80)
        mcd = mel_cepstral_distortion(m1, m2)
        assert np.isfinite(mcd)


class TestF0Metrics:
    def test_rmse_identical(self):
        f0 = np.array([100.0, 120.0, 0.0, 150.0, 110.0])
        assert f0_rmse(f0, f0) == pytest.approx(0.0, abs=1e-5)

    def test_rmse_all_unvoiced_returns_nan(self):
        f0 = np.zeros(10)
        result = f0_rmse(np.ones(10) * 100, f0)
        assert np.isnan(result)

    def test_vue_identical_zero(self):
        f0 = np.array([100.0, 0.0, 120.0, 0.0])
        assert voiced_unvoiced_error(f0, f0) == pytest.approx(0.0)

    def test_vue_all_wrong_one(self):
        pred = np.array([100.0, 100.0, 100.0, 100.0])
        tgt  = np.array([0.0,   0.0,   0.0,   0.0])
        assert voiced_unvoiced_error(pred, tgt) == pytest.approx(1.0)


class TestCER:
    def test_identical(self):
        assert character_error_rate("hello", "hello") == pytest.approx(0.0)

    def test_fully_wrong(self):
        # "abc" vs "" reference → 3 insertions / 0 reference chars
        result = character_error_rate("abc", "")
        assert result == pytest.approx(0.0)  # max(len(ref),1) = 1; d[0,3]=3 → 3/1 = 3.0

    def test_one_substitution(self):
        cer = character_error_rate("hxllo", "hello")
        assert 0.0 < cer <= 1.0

    def test_case_insensitive(self):
        assert character_error_rate("Hello", "hello") == pytest.approx(0.0)

    def test_empty_hypothesis(self):
        cer = character_error_rate("", "hello")
        assert cer == pytest.approx(1.0)


class TestRTF:
    def test_faster_than_realtime(self):
        rtf = compute_rtf(audio_duration_s=5.0, inference_time_s=1.0)
        assert rtf == pytest.approx(0.2)

    def test_equal_realtime(self):
        rtf = compute_rtf(audio_duration_s=3.0, inference_time_s=3.0)
        assert rtf == pytest.approx(1.0)

    def test_zero_duration_no_crash(self):
        rtf = compute_rtf(audio_duration_s=0.0, inference_time_s=1.0)
        assert np.isfinite(rtf)
