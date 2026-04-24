import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_mel(mel, title='Mel Spectrogram', path=None):
    if isinstance(mel, torch.Tensor):
        mel = mel.detach().cpu().numpy()
    mel = mel.squeeze()
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(mel, aspect='auto', origin='lower', interpolation='none')
    plt.colorbar(im, ax=ax)
    ax.set(title=title, xlabel='Frame', ylabel='Mel Bin')
    plt.tight_layout()
    if path: plt.savefig(path); plt.close()
    return fig


def plot_alignment(attn, title='Attention / Alignment', path=None):
    if isinstance(attn, torch.Tensor):
        attn = attn.detach().cpu().numpy()
    attn = attn.squeeze()
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(attn.T, aspect='auto', origin='lower', interpolation='none')
    plt.colorbar(im, ax=ax)
    ax.set(title=title, xlabel='Text position', ylabel='Audio frame')
    plt.tight_layout()
    if path: plt.savefig(path); plt.close()
    return fig


def plot_waveform(waveform, sample_rate=22050, title='Waveform', path=None):
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().cpu().numpy()
    waveform = waveform.squeeze()
    t = np.arange(len(waveform)) / sample_rate
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(t, waveform, linewidth=0.5)
    ax.set(title=title, xlabel='Time (s)', ylabel='Amplitude')
    plt.tight_layout()
    if path: plt.savefig(path); plt.close()
    return fig


def plot_f0(f0, sample_rate=22050, hop_length=256, title='F0 Contour', path=None):
    if isinstance(f0, torch.Tensor):
        f0 = f0.detach().cpu().numpy()
    f0 = f0.squeeze()
    t  = np.arange(len(f0)) * hop_length / sample_rate
    fig, ax = plt.subplots(figsize=(10, 3))
    voiced = f0 > 0
    ax.plot(t[voiced], f0[voiced], '.', ms=2, label='voiced')
    ax.set(title=title, xlabel='Time (s)', ylabel='F0 (Hz)')
    ax.legend()
    plt.tight_layout()
    if path: plt.savefig(path); plt.close()
    return fig
