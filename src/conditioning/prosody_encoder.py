import torch
import torch.nn as nn


class ProsodyEncoder(nn.Module):
    """
    Prosody conditioning module for fine-grained control over synthesised speech.

    Supports three prosody axes:
      • Pitch  — F0 (Hz) → quantised embedding, controls intonation
      • Energy — RMS amplitude → quantised embedding, controls loudness
      • Duration scale — continuous scalar applied to predicted durations

    Embeddings are summed and added to the text hidden states before the
    duration predictor and flow, allowing each axis to be controlled
    independently at inference by passing explicit target values.
    """

    def __init__(self, hidden_channels, pitch_bins=256, energy_bins=256,
                 f0_min=50.0, f0_max=800.0):
        super().__init__()
        self.pitch_bins  = pitch_bins
        self.energy_bins = energy_bins
        self.f0_min      = f0_min
        self.f0_max      = f0_max

        self.pitch_embed  = nn.Embedding(pitch_bins,  hidden_channels)
        self.energy_embed = nn.Embedding(energy_bins, hidden_channels)

        # Learnable projection — combines prosody signal with text hidden
        self.proj = nn.Conv1d(hidden_channels, hidden_channels, 1)

    def _bucketize(self, values, n_bins, v_min, v_max):
        values = values.clamp(v_min, v_max)
        bins   = torch.linspace(v_min, v_max, n_bins, device=values.device)
        return torch.bucketize(values, bins).clamp(0, n_bins - 1)

    def forward(self, pitch=None, energy=None):
        """
        pitch  : (B, T) F0 values in Hz, or None to skip
        energy : (B, T) RMS energy values, or None to skip

        Returns additive conditioning (B, hidden_channels, T), or 0 if both are None.
        """
        out = 0
        if pitch is not None:
            idx = self._bucketize(pitch, self.pitch_bins, self.f0_min, self.f0_max)
            out = out + self.pitch_embed(idx).transpose(1, 2)
        if energy is not None:
            e_min = energy.min().item()
            e_max = energy.max().item() + 1e-7
            idx   = self._bucketize(energy, self.energy_bins, e_min, e_max)
            out   = out + self.energy_embed(idx).transpose(1, 2)
        if isinstance(out, torch.Tensor):
            out = self.proj(out)
        return out
