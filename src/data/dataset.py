import os
import torch
import numpy as np
from torch.utils.data import Dataset
from ..audio.mel import MelSpectrogram
from ..audio.audio_utils import load_wav, normalize_audio
from ..text.phonemizer import text_to_sequence


class TTSDataset(Dataset):
    """
    Generic TTS dataset compatible with LJSpeech / VCTK / LibriTTS.

    Filelist (pipe-separated):
        /path/to/audio.wav|transcript text
        /path/to/audio.wav|transcript text|speaker_id
    """

    def __init__(self, filelist_path, sample_rate=22050, n_fft=1024,
                 hop_length=256, win_length=1024, n_mels=80,
                 use_phonemes=False, multi_speaker=False, max_wav_len=None):
        self.sample_rate  = sample_rate
        self.max_wav_len  = max_wav_len
        self.use_phonemes = use_phonemes
        self.multi_speaker = multi_speaker
        self.mel_fn = MelSpectrogram(sample_rate, n_fft, hop_length, win_length, n_mels)

        self.samples = []
        with open(filelist_path) as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 2:
                    wav_path, text = parts[0], parts[1]
                    sid = int(parts[2]) if len(parts) > 2 else 0
                    self.samples.append((wav_path, text, sid))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        wav_path, text, sid = self.samples[idx]

        tokens = torch.LongTensor(text_to_sequence(text, self.use_phonemes))

        wav = normalize_audio(load_wav(wav_path, self.sample_rate))
        if self.max_wav_len and len(wav) > self.max_wav_len:
            start = np.random.randint(0, len(wav) - self.max_wav_len)
            wav   = wav[start:start + self.max_wav_len]

        mel = self.mel_fn(wav.unsqueeze(0)).squeeze(0)   # (n_mels, T)

        return {
            'tokens':     tokens,
            'token_len':  len(tokens),
            'mel':        mel,
            'mel_len':    mel.shape[-1],
            'wav':        wav,
            'speaker_id': sid,
            'text':       text,
        }
