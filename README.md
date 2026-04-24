# Neural Text-to-Speech & Audio Generation

End-to-end neural TTS system built on the **VITS** (Variational Inference with adversarial learning for end-to-end Text-to-Speech) architecture. Generates natural-sounding waveforms directly from text in a single forward pass, with optional multi-speaker and prosody conditioning.

---

## Architecture

```
Text Input
    │
    ▼
┌─────────────────────────────────┐
│   Text Encoder                  │
│   (Transformer + Conv proj)     │
│   → mean (m_p), log-var (logs_p)│
└────────────┬────────────────────┘
             │  KL divergence
             ▼
┌─────────────────────────────────┐     ┌─────────────────────┐
│   Posterior Encoder (training)  │     │  Stochastic Duration│
│   WaveNet stack over mel        │     │  Predictor (SDP)    │
│   → z, m_q, logs_q             │     │  → log-durations    │
└────────────┬────────────────────┘     └──────────┬──────────┘
             │                                     │
             ▼                                     ▼
┌─────────────────────────────────┐     ┌─────────────────────┐
│   Normalizing Flow              │     │  Hard Alignment     │
│   (Residual Coupling Blocks)    │     │  (MAS / path from   │
│   → z_p                        │     │   durations)        │
└────────────┬────────────────────┘     └──────────┬──────────┘
             └──────────────┬──────────────────────┘
                            ▼
             ┌─────────────────────────┐
             │   HiFi-GAN Generator   │
             │   (transposed conv +   │
             │    multi-dilation res) │
             └────────────┬───────────┘
                          ▼
                     Waveform output
                          │
             ┌────────────┴───────────┐
             │  Multi-Period          │
             │  Discriminator (MPD)   │
             │  (adversarial training)│
             └────────────────────────┘
```

### Key Components

| Module | File | Description |
|--------|------|-------------|
| Text Encoder | `src/models/encoder.py` | Transformer layers + Conv1d projection → prior distribution |
| Posterior Encoder | `src/models/posterior_encoder.py` | WaveNet stack over mel-spectrogram → approximate posterior |
| Normalizing Flow | `src/models/flow.py` | Residual coupling blocks + Flip layers for bijective mapping |
| Duration Predictor | `src/models/duration_predictor.py` | Stochastic flow-based duration modelling |
| Decoder | `src/models/decoder.py` | HiFi-GAN generator (transposed conv + multi-resolution residual blocks) |
| Discriminator | `src/models/discriminator.py` | Multi-Period Discriminator (periods 2, 3, 5, 7, 11) |
| Speaker Encoder | `src/conditioning/speaker_encoder.py` | Lookup table (multi-speaker) + reference encoder (zero-shot) |
| Prosody Encoder | `src/conditioning/prosody_encoder.py` | Pitch & energy quantisation → additive conditioning |

---

## Project Structure

```
neural-tts-audio-generation/
├── configs/
│   ├── vits.yaml           # Model & audio hyperparameters
│   ├── training.yaml       # Training settings (lr, epochs, loss weights)
│   └── inference.yaml      # Synthesis settings (noise scales, speaker)
├── data/                   # Place filelists / audio here
│   └── .gitkeep
├── checkpoints/            # Saved model weights
│   └── .gitkeep
├── scripts/
│   ├── train.py            # Full adversarial training loop
│   ├── synthesize.py       # CLI for speech synthesis
│   └── evaluate.py         # Objective evaluation (MCD, F0-RMSE, CER, RTF)
├── src/
│   ├── audio/
│   │   ├── mel.py          # Differentiable MelSpectrogram (pure PyTorch)
│   │   └── audio_utils.py  # load_wav, normalize_audio
│   ├── models/
│   │   ├── vits.py         # Top-level VITS model
│   │   ├── encoder.py      # Text encoder
│   │   ├── posterior_encoder.py
│   │   ├── flow.py         # Residual coupling normalizing flow
│   │   ├── duration_predictor.py
│   │   ├── decoder.py      # HiFi-GAN generator
│   │   └── discriminator.py
│   ├── conditioning/
│   │   ├── speaker_encoder.py
│   │   └── prosody_encoder.py
│   ├── data/
│   │   ├── dataset.py      # TTSDataset (LJSpeech / VCTK / LibriTTS)
│   │   └── collate.py      # tts_collate padding function
│   ├── text/
│   │   ├── symbols.py      # Vocabulary (ASCII + ARPAbet)
│   │   ├── cleaners.py     # Text normalisation
│   │   └── phonemizer.py   # text_to_sequence
│   └── utils/
│       ├── metrics.py      # MCD, F0-RMSE, VUE, CER, RTF
│       └── visualization.py
└── tests/
    ├── test_model.py
    ├── test_text.py
    └── test_audio.py
```

---

## Setup

```bash
git clone https://github.com/sri-godugu/neural-tts-audio-generation.git
cd neural-tts-audio-generation
pip install -r requirements.txt
```

Optional extras:

```bash
pip install phonemizer      # for phoneme-based input
pip install librosa         # for pyin-based F0 extraction in evaluate.py
pip install openai-whisper  # for CER computation in evaluate.py
```

---

## Data Preparation

### LJSpeech (single-speaker)

```bash
# Download and extract
wget https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2
tar -xf LJSpeech-1.1.tar.bz2

# Generate filelist: /path/to/wav|transcript
awk -F'|' '{print "LJSpeech-1.1/wavs/"$1".wav|"$3}' \
    LJSpeech-1.1/metadata.csv > data/train.txt
```

### VCTK (multi-speaker)

```bash
# Filelist format: /path/to/wav|transcript|speaker_id
# Enable multi-speaker in config: n_speakers > 1
```

---

## Training

```bash
python scripts/train.py \
    --train-list data/train.txt \
    --config     configs/vits.yaml \
    --output     checkpoints/ \
    --epochs     1000 \
    --batch-size 16
```

Resume from a checkpoint:

```bash
python scripts/train.py \
    --train-list data/train.txt \
    --config     configs/vits.yaml \
    --resume     checkpoints/vits_epoch0500.pt
```

Training loss components:

| Loss | Description |
|------|-------------|
| `loss_gen` | Generator adversarial (MSE) |
| `loss_fm` | Feature matching (L1 on discriminator features) |
| `loss_mel` | Mel-spectrogram L1 × 45 |
| `loss_kl` | KL divergence between prior and posterior |
| `l_len` | Duration predictor NLL |

---

## Synthesis

```bash
# Single utterance
python scripts/synthesize.py \
    --checkpoint checkpoints/vits_epoch1000.pt \
    --config     configs/vits.yaml \
    --text       "The quick brown fox jumps over the lazy dog." \
    --output     output.wav

# Multi-speaker (speaker ID 2)
python scripts/synthesize.py \
    --checkpoint checkpoints/vits_epoch1000.pt \
    --text       "Hello world." \
    --speaker-id 2

# Batch synthesis from file
python scripts/synthesize.py \
    --checkpoint checkpoints/vits_epoch1000.pt \
    --text-file  sentences.txt \
    --output-dir synth/
```

---

## Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/vits_epoch1000.pt \
    --config     configs/vits.yaml \
    --test-list  data/test.txt \
    --output-dir eval_out/

# With ASR-based CER (requires whisper)
python scripts/evaluate.py \
    --checkpoint checkpoints/vits_epoch1000.pt \
    --test-list  data/test.txt \
    --asr-model  base.en
```

Metrics reported:

| Metric | Description |
|--------|-------------|
| **MCD** | Mel Cepstral Distortion (dB) — spectral similarity |
| **F0-RMSE** | Root mean squared F0 error over voiced frames (Hz) |
| **VUE** | Voiced/Unvoiced Error — fraction of misclassified frames |
| **RTF** | Real-Time Factor — inference time / audio duration |
| **CER** | Character Error Rate from ASR transcription |

---

## Tests

```bash
pytest tests/ -v
```

---

## Configuration

Edit `configs/vits.yaml` for model architecture. Key options:

```yaml
model:
  n_speakers: 1          # set > 1 for multi-speaker
  use_prosody: false     # enable pitch/energy conditioning
  segment_size: 8192     # GAN training segment (samples)

audio:
  sample_rate: 22050
  n_mels: 80
```

---

## References

- [VITS: Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech](https://arxiv.org/abs/2106.06103) — Kim et al., 2021
- [HiFi-GAN: Generative Adversarial Networks for Efficient and High Fidelity Speech Synthesis](https://arxiv.org/abs/2010.05646) — Kong et al., 2020
- [Normalizing Flows for Probabilistic Modeling and Inference](https://arxiv.org/abs/1912.02762) — Papamakarios et al., 2021
