"""
Synthesize speech from text using a trained VITS checkpoint.

Usage:
    python scripts/synthesize.py --checkpoint checkpoints/vits_epoch0100.pt \
        --config configs/vits.yaml --text "Hello, world." --output out.wav

    # Multi-speaker
    python scripts/synthesize.py --checkpoint ... --text "Hi" --speaker-id 3

    # Batch from file (one utterance per line)
    python scripts/synthesize.py --checkpoint ... --text-file lines.txt --output-dir synth/
"""
import argparse
import os
import sys
import time
import yaml
import torch
import torchaudio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.vits import VITS
from src.text.phonemizer import text_to_sequence


def load_model(checkpoint_path, cfg, device):
    model = VITS(cfg['model']).to(device)
    ck = torch.load(checkpoint_path, map_location=device)
    state = ck['model'] if 'model' in ck else ck
    model.load_state_dict(state)
    model.eval()
    return model


def synthesize_text(model, text, device, sid=None,
                    noise_scale=0.667, noise_scale_w=0.8, length_scale=1.0,
                    use_phonemes=False):
    tokens = torch.LongTensor(text_to_sequence(text, use_phonemes)).unsqueeze(0).to(device)
    token_len = torch.LongTensor([tokens.shape[1]]).to(device)
    sid_t = torch.LongTensor([sid]).to(device) if sid is not None else None

    t0 = time.perf_counter()
    audio = model.infer(tokens, token_len, sid=sid_t,
                        noise_scale=noise_scale,
                        noise_scale_w=noise_scale_w,
                        length_scale=length_scale)
    elapsed = time.perf_counter() - t0
    audio = audio.squeeze().cpu()
    duration_s = len(audio) / model.dec.sample_rate if hasattr(model.dec, 'sample_rate') else len(audio) / 22050
    rtf = elapsed / max(duration_s, 1e-7)
    return audio, rtf


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint',   required=True)
    p.add_argument('--config',       default='configs/vits.yaml')
    p.add_argument('--text',         default=None)
    p.add_argument('--text-file',    default=None)
    p.add_argument('--output',       default='output.wav')
    p.add_argument('--output-dir',   default='synth')
    p.add_argument('--speaker-id',   type=int, default=None)
    p.add_argument('--noise-scale',  type=float, default=0.667)
    p.add_argument('--noise-scale-w',type=float, default=0.8)
    p.add_argument('--length-scale', type=float, default=1.0)
    p.add_argument('--device',       default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    sr = cfg['audio']['sample_rate']
    model = load_model(args.checkpoint, cfg, device)
    use_ph = cfg.get('use_phonemes', False)

    if args.text:
        audio, rtf = synthesize_text(
            model, args.text, device, sid=args.speaker_id,
            noise_scale=args.noise_scale,
            noise_scale_w=args.noise_scale_w,
            length_scale=args.length_scale,
            use_phonemes=use_ph,
        )
        torchaudio.save(args.output, audio.unsqueeze(0), sr)
        print(f"Saved: {args.output}  |  RTF: {rtf:.4f}  |  Duration: {len(audio)/sr:.2f}s")

    elif args.text_file:
        os.makedirs(args.output_dir, exist_ok=True)
        with open(args.text_file) as f:
            lines = [l.strip() for l in f if l.strip()]
        for i, line in enumerate(lines):
            audio, rtf = synthesize_text(
                model, line, device, sid=args.speaker_id,
                noise_scale=args.noise_scale,
                noise_scale_w=args.noise_scale_w,
                length_scale=args.length_scale,
                use_phonemes=use_ph,
            )
            out_path = os.path.join(args.output_dir, f'utt_{i:04d}.wav')
            torchaudio.save(out_path, audio.unsqueeze(0), sr)
            print(f"[{i+1}/{len(lines)}] {out_path}  RTF={rtf:.4f}")
    else:
        print("Provide --text or --text-file.")


if __name__ == '__main__':
    main()
