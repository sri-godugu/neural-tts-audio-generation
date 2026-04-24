import wave
import numpy as np
import torch


def load_wav(path, sample_rate=22050):
    """Load a WAV file, resampling to target rate if needed."""
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype='float32')
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != sample_rate:
            try:
                import resampy
                data = resampy.resample(data, sr, sample_rate)
            except ImportError:
                import librosa
                data = librosa.resample(data, orig_sr=sr, target_sr=sample_rate)
    except ImportError:
        with wave.open(path, 'rb') as f:
            raw = f.readframes(f.getnframes())
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return torch.from_numpy(data)


def save_wav(waveform, path, sample_rate=22050):
    """Save waveform (Tensor or ndarray) as a WAV file."""
    if isinstance(waveform, torch.Tensor):
        waveform = waveform.detach().cpu().numpy()
    waveform = np.clip(waveform.squeeze(), -1.0, 1.0)
    try:
        import soundfile as sf
        sf.write(path, waveform, sample_rate)
    except ImportError:
        pcm = (waveform * 32767).astype(np.int16)
        with wave.open(path, 'wb') as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sample_rate)
            f.writeframes(pcm.tobytes())


def normalize_audio(waveform, target_db=-20.0):
    """RMS-normalise waveform to a target level in dBFS."""
    rms = (waveform ** 2).mean().sqrt()
    target_rms = 10 ** (target_db / 20.0)
    return waveform * (target_rms / rms.clamp(min=1e-7))


def trim_silence(waveform, top_db=40):
    """Remove leading/trailing silence using librosa (falls back to no-op)."""
    try:
        import librosa
        arr = waveform.numpy() if isinstance(waveform, torch.Tensor) else waveform
        _, idx = librosa.effects.trim(arr, top_db=top_db)
        return waveform[idx[0]:idx[1]]
    except ImportError:
        return waveform
