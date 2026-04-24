import numpy as np
import torch


def mel_cepstral_distortion(pred_mel, target_mel):
    """
    Mel Cepstral Distortion (MCD) in dB — lower is better.
    Standard objective measure of spectral similarity between
    synthesised and reference speech.
    """
    if isinstance(pred_mel,   torch.Tensor): pred_mel   = pred_mel.detach().cpu().numpy()
    if isinstance(target_mel, torch.Tensor): target_mel = target_mel.detach().cpu().numpy()
    pred_mel   = pred_mel.squeeze()
    target_mel = target_mel.squeeze()
    n = min(pred_mel.shape[-1], target_mel.shape[-1])
    diff = pred_mel[..., :n] - target_mel[..., :n]
    mcd  = (10.0 / np.log(10)) * np.sqrt(2.0 * np.mean(diff ** 2, axis=0))
    return float(mcd.mean())


def f0_rmse(pred_f0, target_f0):
    """Root mean squared F0 error (Hz) over voiced frames."""
    if isinstance(pred_f0,   torch.Tensor): pred_f0   = pred_f0.detach().cpu().numpy()
    if isinstance(target_f0, torch.Tensor): target_f0 = target_f0.detach().cpu().numpy()
    voiced = target_f0 > 0
    if voiced.sum() == 0:
        return float('nan')
    return float(np.sqrt(np.mean((pred_f0[voiced] - target_f0[voiced]) ** 2)))


def voiced_unvoiced_error(pred_f0, target_f0):
    """Fraction of frames with incorrect voiced/unvoiced decision."""
    pred_v   = (pred_f0   > 0) if not isinstance(pred_f0,   np.ndarray) else pred_f0   > 0
    target_v = (target_f0 > 0) if not isinstance(target_f0, np.ndarray) else target_f0 > 0
    return float((pred_v != target_v).mean())


def character_error_rate(hypothesis, reference):
    """
    Character Error Rate (CER) — measures TTS intelligibility via
    ASR transcription of synthesised audio.  Lower is better.
    """
    h, r = list(hypothesis.lower()), list(reference.lower())
    d = np.zeros((len(r) + 1, len(h) + 1))
    for i in range(len(r) + 1): d[i, 0] = i
    for j in range(len(h) + 1): d[0, j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost   = 0 if r[i - 1] == h[j - 1] else 1
            d[i,j] = min(d[i-1,j] + 1, d[i,j-1] + 1, d[i-1,j-1] + cost)
    return d[len(r), len(h)] / max(len(r), 1)


def compute_rtf(audio_duration_s, inference_time_s):
    """
    Real-Time Factor (RTF) = inference_time / audio_duration.
    RTF < 1.0 means the model runs faster than real time.
    """
    return inference_time_s / max(audio_duration_s, 1e-7)
