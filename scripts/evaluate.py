"""
Objective evaluation of a trained VITS model.

Computes MCD, F0-RMSE, VUE, RTF over a held-out test set.
Optionally computes CER when --asr-model is given (requires whisper).

Usage:
    python scripts/evaluate.py \
        --checkpoint checkpoints/vits_epoch1000.pt \
        --config configs/vits.yaml \
        --test-list data/test.txt \
        --output-dir eval_out/

    # With ASR-based CER
    python scripts/evaluate.py ... --asr-model base.en
"""
import argparse
import os
import sys
import time
import yaml
import numpy as np
import torch
import torchaudio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.vits import VITS
from src.audio.mel import MelSpectrogram
from src.text.phonemizer import text_to_sequence
from src.utils.metrics import (
    mel_cepstral_distortion, f0_rmse, voiced_unvoiced_error,
    character_error_rate, compute_rtf,
)
from src.utils.visualization import plot_mel, plot_alignment


def load_model(checkpoint_path, cfg, device):
    model = VITS(cfg['model']).to(device)
    ck = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ck['model'] if 'model' in ck else ck)
    model.eval()
    return model


def extract_f0(wav_np, sr, hop_length):
    """Rough F0 via zero-crossing-rate proxy — replace with pyin for accuracy."""
    try:
        import librosa
        f0, _, _ = librosa.pyin(wav_np, fmin=50, fmax=600,
                                sr=sr, hop_length=hop_length)
        f0 = np.nan_to_num(f0, nan=0.0)
    except ImportError:
        f0 = np.zeros(len(wav_np) // hop_length + 1)
    return f0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--config',     default='configs/vits.yaml')
    p.add_argument('--test-list',  required=True)
    p.add_argument('--output-dir', default='eval_out')
    p.add_argument('--asr-model',  default=None,
                   help='Whisper model name (e.g. base.en) for CER')
    p.add_argument('--device',     default=None)
    p.add_argument('--max-samples',type=int, default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ac  = cfg['audio']
    sr  = ac['sample_rate']
    hop = ac['hop_length']

    model  = load_model(args.checkpoint, cfg, device)
    mel_fn = MelSpectrogram(sr, ac['n_fft'], hop, ac['win_length'], ac['n_mels']).to(device)

    os.makedirs(args.output_dir, exist_ok=True)
    wav_dir = os.path.join(args.output_dir, 'wavs')
    os.makedirs(wav_dir, exist_ok=True)

    asr_model = None
    if args.asr_model:
        try:
            import whisper
            asr_model = whisper.load_model(args.asr_model)
        except ImportError:
            print("whisper not installed — skipping CER")

    use_ph = cfg.get('use_phonemes', False)
    multi_spk = cfg['model'].get('n_speakers', 1) > 1

    with open(args.test_list) as f:
        samples = [l.strip().split('|') for l in f if l.strip()]

    if args.max_samples:
        samples = samples[:args.max_samples]

    mcds, f0_rmses, vues, rtfs, cers = [], [], [], [], []

    for i, parts in enumerate(samples):
        wav_path, text = parts[0], parts[1]
        sid = int(parts[2]) if (len(parts) > 2 and multi_spk) else None

        # Ground-truth audio
        wav_gt, sr_gt = torchaudio.load(wav_path)
        if sr_gt != sr:
            wav_gt = torchaudio.functional.resample(wav_gt, sr_gt, sr)
        wav_gt = wav_gt.mean(0)

        # Synthesize
        tokens  = torch.LongTensor(text_to_sequence(text, use_ph)).unsqueeze(0).to(device)
        tok_len = torch.LongTensor([tokens.shape[1]]).to(device)
        sid_t   = torch.LongTensor([sid]).to(device) if sid is not None else None

        t0 = time.perf_counter()
        with torch.no_grad():
            wav_pred = model.infer(tokens, tok_len, sid=sid_t)
        elapsed = time.perf_counter() - t0

        wav_pred_cpu = wav_pred.squeeze().cpu()
        audio_dur    = len(wav_pred_cpu) / sr
        rtfs.append(compute_rtf(audio_dur, elapsed))

        # Save synthesized wav
        out_wav = os.path.join(wav_dir, f'{i:04d}.wav')
        torchaudio.save(out_wav, wav_pred_cpu.unsqueeze(0), sr)

        # MCD
        mel_gt   = mel_fn(wav_gt.unsqueeze(0).to(device))
        mel_pred = mel_fn(wav_pred)
        mcds.append(mel_cepstral_distortion(mel_pred.squeeze(0), mel_gt.squeeze(0)))

        # F0
        f0_gt   = extract_f0(wav_gt.numpy(),          sr, hop)
        f0_pred = extract_f0(wav_pred_cpu.numpy(),     sr, hop)
        n = min(len(f0_gt), len(f0_pred))
        if n > 0:
            f0_rmses.append(f0_rmse(f0_pred[:n], f0_gt[:n]))
            vues.append(voiced_unvoiced_error(f0_pred[:n] > 0, f0_gt[:n] > 0))

        # CER
        if asr_model is not None:
            result = asr_model.transcribe(out_wav)
            hyp    = result['text']
            cers.append(character_error_rate(hyp, text))

        # Mel plot for first 5
        if i < 5:
            plot_mel(mel_pred.squeeze(0), title=f'Predicted mel {i}',
                     path=os.path.join(args.output_dir, f'mel_pred_{i}.png'))
            plot_mel(mel_gt.squeeze(0),   title=f'GT mel {i}',
                     path=os.path.join(args.output_dir, f'mel_gt_{i}.png'))

        print(f"\r  [{i+1}/{len(samples)}]", end='', flush=True)

    print()
    print(f"\n{'='*50}")
    print(f"  MCD     : {np.mean(mcds):.3f} dB  (lower = better)")
    print(f"  F0-RMSE : {np.nanmean(f0_rmses):.2f} Hz")
    print(f"  VUE     : {np.mean(vues)*100:.2f}%")
    print(f"  RTF     : {np.mean(rtfs):.4f}  (< 1 = faster than real-time)")
    if cers:
        print(f"  CER     : {np.mean(cers)*100:.2f}%")
    print(f"{'='*50}")

    # Save summary
    summary = {
        'mcd_db':    float(np.mean(mcds)),
        'f0_rmse_hz':float(np.nanmean(f0_rmses)),
        'vue_pct':   float(np.mean(vues) * 100),
        'rtf':       float(np.mean(rtfs)),
    }
    if cers:
        summary['cer_pct'] = float(np.mean(cers) * 100)

    import json
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Metrics saved to {args.output_dir}/metrics.json")


if __name__ == '__main__':
    main()
