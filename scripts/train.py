"""
Train VITS end-to-end with adversarial + KL + duration + mel losses.

Usage:
    python scripts/train.py --train-list data/train.txt --config configs/vits.yaml
"""
import argparse
import os
import sys
import yaml
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.vits import VITS
from src.models.discriminator import MultiPeriodDiscriminator
from src.data.dataset import TTSDataset
from src.data.collate import tts_collate
from src.audio.mel import MelSpectrogram


# ── Loss functions ─────────────────────────────────────────────────────

def generator_adv_loss(fake_outputs):
    return sum(torch.mean((o - 1) ** 2) for o in fake_outputs)

def discriminator_loss(real_outputs, fake_outputs):
    r = sum(torch.mean((o - 1) ** 2) for o in real_outputs)
    f = sum(torch.mean(o ** 2) for o in fake_outputs)
    return r + f

def feature_matching_loss(fmaps_real, fmaps_fake):
    loss = 0.0
    for fr, ff in zip(fmaps_real, fmaps_fake):
        for r, f in zip(fr, ff):
            loss += torch.mean(torch.abs(r.detach() - f))
    return loss * 2.0

def kl_loss(z_p, logs_q, m_p, logs_p, z_mask):
    kl = logs_p - logs_q - 0.5 + 0.5 * (z_p - m_p) ** 2 * torch.exp(-2 * logs_p)
    return torch.sum(kl * z_mask) / torch.sum(z_mask)


# ── CLI ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config',      default='configs/vits.yaml')
    p.add_argument('--train-list',  required=True)
    p.add_argument('--output',      default='checkpoints')
    p.add_argument('--epochs',      type=int,   default=1000)
    p.add_argument('--batch-size',  type=int,   default=16)
    p.add_argument('--lr',          type=float, default=2e-4)
    p.add_argument('--resume',      default=None)
    p.add_argument('--device',      default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.join(args.output, 'plots'), exist_ok=True)

    model = VITS(cfg['model']).to(device)
    mpd   = MultiPeriodDiscriminator().to(device)

    opt_g = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99))
    opt_d = optim.AdamW(mpd.parameters(),   lr=args.lr, betas=(0.8, 0.99))
    sch_g = optim.lr_scheduler.ExponentialLR(opt_g, gamma=0.999875)
    sch_d = optim.lr_scheduler.ExponentialLR(opt_d, gamma=0.999875)

    ac    = cfg['audio']
    mel_fn = MelSpectrogram(
        ac['sample_rate'], ac['n_fft'], ac['hop_length'],
        ac['win_length'], ac['n_mels'],
    ).to(device)

    ds = TTSDataset(
        args.train_list,
        sample_rate=ac['sample_rate'], n_fft=ac['n_fft'],
        hop_length=ac['hop_length'], win_length=ac['win_length'],
        n_mels=ac['n_mels'],
        multi_speaker=cfg['model'].get('n_speakers', 1) > 1,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=4, collate_fn=tts_collate,
                        pin_memory=True, drop_last=True)

    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck['model']); mpd.load_state_dict(ck['mpd'])
        opt_g.load_state_dict(ck['opt_g']); opt_d.load_state_dict(ck['opt_d'])
        print(f"Resumed: {args.resume}")

    hop   = ac['hop_length']
    seg   = cfg['model'].get('segment_size', 8192)
    seg_f = seg // hop

    for epoch in range(1, args.epochs + 1):
        model.train(); mpd.train()
        g_run = d_run = 0.0

        for step, batch in enumerate(loader):
            toks   = batch['tokens'].to(device)
            tok_l  = batch['token_lens'].to(device)
            mels   = batch['mels'].to(device)
            mel_l  = batch['mel_lens'].to(device)
            sids   = batch['speaker_ids'].to(device) \
                     if cfg['model'].get('n_speakers', 1) > 1 else None

            audio, l_len, attn, ids, x_mask, y_mask, extras = \
                model(toks, tok_l, mels, mel_l, sid=sids)
            z, z_p, m_p, logs_p, m_q, logs_q = extras

            mel_hat = mel_fn(audio.squeeze(1))
            mel_gt_sl = torch.stack([
                mels[i, :, ids[i] // hop: ids[i] // hop + seg_f]
                for i in range(mels.shape[0])
            ])

            # Discriminator
            r_o, f_o, r_fm, f_fm = mpd(
                mels[:, :, :mel_l.max()].unsqueeze(1),
                audio.detach()
            )
            loss_d = discriminator_loss(r_o, f_o)
            opt_d.zero_grad(); loss_d.backward(); opt_d.step()

            # Generator
            _, f_o, r_fm, f_fm = mpd(
                mels[:, :, :mel_l.max()].unsqueeze(1), audio
            )
            loss_mel = F.l1_loss(mel_hat, mel_gt_sl) * 45
            loss_kl  = kl_loss(z_p, logs_q, m_p, logs_p, y_mask)
            loss_fm  = feature_matching_loss(r_fm, f_fm)
            loss_gen = generator_adv_loss(f_o)
            loss_g   = loss_gen + loss_fm + loss_mel + loss_kl + l_len

            opt_g.zero_grad(); loss_g.backward(); opt_g.step()

            g_run += loss_g.item(); d_run += loss_d.item()
            if step % 100 == 0:
                print(f"\r  [{epoch}] step {step:5d} | "
                      f"G: {loss_g.item():.3f}  mel: {loss_mel.item():.3f}  "
                      f"kl: {loss_kl.item():.3f}  D: {loss_d.item():.3f}",
                      end='', flush=True)

        sch_g.step(); sch_d.step()
        n = len(loader)
        print(f"\nEpoch {epoch} | G avg: {g_run/n:.4f} | D avg: {d_run/n:.4f}")

        torch.save(
            {'epoch': epoch, 'model': model.state_dict(), 'mpd': mpd.state_dict(),
             'opt_g': opt_g.state_dict(), 'opt_d': opt_d.state_dict()},
            os.path.join(args.output, f'vits_epoch{epoch:04d}.pt'),
        )


if __name__ == '__main__':
    main()
