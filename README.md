# 🔊 SoundCloak — Neural Noise Voice Privacy System

A privacy-preserving audio system that protects voice recordings from automatic speech recognition (ASR) systems by adding intelligently generated noise.

---

## 🎯 Overview

**SoundCloak** adds **AI-based perturbations** to speech audio to confuse ASR systems like Whisper — while keeping the voice understandable to humans.

It evaluates **privacy vs. usability** using:

| Metric   | Meaning               | Better for                          |
| -------- | --------------------- | ----------------------------------- |
| **WER**  | ASR mistakes          | 🛡️ Privacy (Higher = more privacy) |
| **PESQ** | Perceived clarity     | 🎧 Audio Quality (Higher = clearer) |
| **SNR**  | Noise vs speech level | 🔉 Clean sound (Higher = cleaner)   |

---

## 📊 Privacy & Quality Thresholds

### ✅ 1. Word Error Rate (WER) – Privacy Thresholds

| WER Range   | Interpretation                      | Privacy Strength       |
| ----------- | ----------------------------------- | ---------------------- |
| 0.00 – 0.30 | ASR transcription mostly accurate   | ❌ Weak privacy         |
| 0.30 – 0.60 | Moderate transcription disruption   | ⚠️ Moderate privacy     |
| 0.60 – 0.80 | ASR significantly confused          | ✔️ Strong privacy       |
| 0.80 – 1.00 | ASR output unusable or random       | 🔥 Very strong privacy  |

**Recommended Thresholds:**
- 👉 **WER ≥ 0.70** (standard privacy)
- 👉 **WER ≥ 0.85** (high-security modes)

---

### ✅ 2. Perceptual Evaluation of Speech Quality (PESQ) – Audio Quality Thresholds

| PESQ Score | Interpretation         | Human Intelligibility |
| ---------- | ---------------------- | --------------------- |
| 3.5 – 4.5  | High clarity           | 🔥 Excellent           |
| 2.5 – 3.5  | Moderate clarity       | ✔️ Understandable      |
| 2.0 – 2.5  | Noticeable distortion  | ⚠️ Acceptable          |
| 1.0 – 2.0  | Heavy distortion       | ❌ Poor                |

**Recommended Thresholds:**
- 👉 **PESQ ≥ 2.0** (minimum acceptable)
- 👉 **PESQ ≥ 2.5** (recommended balance of privacy + clarity)

---

### ✅ 3. Signal-to-Noise Ratio (SNR) – Noise Level Thresholds

| SNR Value  | Interpretation               | Noise Amount      |
| ---------- | ---------------------------- | ----------------- |
| > 15 dB    | Very clean audio             | 🔥 Low noise       |
| 10 – 15 dB | Clean but with mild noise    | ✔️ Acceptable      |
| 6 – 10 dB  | Audible distortion           | ⚠️ Moderate noise  |
| < 6 dB     | Very noisy audio             | ❌ Poor quality    |

**Recommended Thresholds:**
- 👉 **SNR ≥ 10 dB** (recommended)
- 👉 **SNR ≥ 8 dB** (acceptable for high privacy settings)

---

### ✅ 4. Language Match Check – Privacy Indicator

| Language Match | Interpretation                     | Privacy Level       |
| -------------- | ---------------------------------- | ------------------- |
| Match (True)   | ASR identifies original language   | ✔️ Normal/expected  |
| Mismatch (False) | ASR detects wrong language       | 🔥 Very high privacy |

**Interpretation:**
- **Mismatch** = Strong qualitative privacy indicator (ASR completely confused)
- **Match** = Privacy still measured via WER (mismatch not required)

---

## ✨ Key Features

* 🔐 Neural Noise Generator (**Conv1D model**)
* 🛠️ FGSM and White Noise baselines
* 🎙️ Upload WAV or use microphone
* 📊 Waveform + Spectrogram visualization
* 🤖 Whisper ASR with automatic language detection
* 🧪 WER / PESQ / SNR evaluation
* 🗂️ Results saved for research tracking

---

## 📁 Project Structure

```
soundcloak_privacy/
├── app.py                 # Streamlit UI
├── asr_and_metrics.py     # Whisper + WER/PESQ/SNR metrics
├── audio_attacks.py       # White Noise + FGSM attacks
├── lnng_model.py          # Conv1D Neural Noise Generator
├── lnng_inference.py      # Privacy-level noise generation
├── visualizer.py          # Waveform + spectrogram plots
├── research_plots.py      # Comparison charts
├── utils.py               # SNR / normalization tools
├── models/
│   └── lnng_pretrained.pth  # Pretrained Conv1D weights
├── data/                  # Uploaded/processed audio
└── results/               # Metrics logs & charts
```

---

## 🧠 Model Details — Conv1D Neural Noise Generator

* **Input**: Raw waveform (16kHz mono audio)
* **Output**: AI-generated perturbation (same length)
* **Architecture**:

  * Conv1D encoder → nonlinear layers → ConvTranspose1D decoder
* **Goal**: Break ASR accuracy while preserving speech intelligibility

> Whisper is only used for measurement — **no gradients from Whisper** during training.

---

## 🚀 Installation

```bash
python3 -m venv .venv
source .venv/bin/activate   # macOS/Linux
.\.venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

Make sure **ffmpeg** is installed on your system.

---

## ▶️ Run the Application

```bash
streamlit run app.py
```

Then open in your browser:
➡️ [http://localhost:8501/](http://localhost:8501/)

---

## 🧪 How to Use

1️⃣ Upload or record an audio sample
2️⃣ Select attack type:

* Neural Noise Generator (default)
* FGSM
* White Noise
  3️⃣ Adjust **Privacy Level** slider
  4️⃣ Click **Generate & Evaluate**
  5️⃣ Inspect:
* Original vs perturbed transcriptions
* WER / PESQ / SNR results
* Audio + visualizations
  6️⃣ Save/download perturbed audio

Metrics are logged to:

```
results/metrics_report.json
```

---

## 📊 Example Output

```json
{
  "en": {
    "NNG": {
      "WER": 0.85,
      "PESQ": 2.1,
      "SNR": 8.5,
      "language_mismatch": false
    }
  }
}
```

**Note**: With aggressive training settings (`lambda_pert=1.5`, `lambda_energy=0.1`), WER typically reaches **0.80–0.95** at high privacy levels (85–100), providing excellent privacy protection.

---

## 🔧 Custom Usage (CLI)

```python
from lnng_inference import generate_neural_noise
generate_neural_noise("data/original.wav", "data/perturbed.wav", privacy_level=80)
```

Noise behavior can be tuned in `privacy_to_params()`.

---

## 🔬 Training the Conv1D Neural Noise Generator

To train a custom Conv1D generator locally:

```bash
# Train with default settings (2 epochs, 4 batch size, synthetic tones)
.venv/bin/python train_lnng.py

# Train with custom settings
.venv/bin/python train_lnng.py --epochs 5 --batch_size 8 --lr 1e-3

# Train using real audio from a folder
.venv/bin/python train_lnng.py --data_path data/librispeech/LibriSpeech/dev-clean --epochs 3

# Help
.venv/bin/python train_lnng.py --help
```

**Key parameters**:
- `--epochs`: Number of training epochs (default: 2)
- `--batch_size`: Batch size (default: 4)
- `--lr`: Learning rate (default: 1e-3)
- `--lambda_pert`: Perturbation penalty weight (default: 2.0; lower → stronger adversarial noise for higher WER)
- `--lambda_energy`: Energy regularizer weight (default: 0.2; lower → more aggressive perturbations)
- `--data_path`: Path to audio files (WAV/FLAC). If None, uses synthetic tones
- `--save_dir`: Checkpoint directory (default: `models`)

The script saves checkpoints to `models/lnng_pretrained.pth` after each epoch and logs loss breakdown (perturbation + representation distance + energy) to terminal.

---

## 🧪 Running Tests

Simple smoke tests to verify the pipeline works:

```bash
# Test model forward pass (shape, dtype, no NaNs)
.venv/bin/python test_model.py

# Test transcription with language detection
.venv/bin/python test_transcription.py

# Test end-to-end: generate noise, evaluate metrics
.venv/bin/python application_test.py

# Run all tests with pytest
pytest test_model.py test_transcription.py application_test.py -v
```

All tests are self-contained and use temporary files; they do not require pre-recorded audio.

---

## 🎛️ Tuning the Neural Noise Generator

In `lnng_inference.py`, the function `privacy_to_params(privacy_level)` maps the UI slider (0–100) to internal parameters:
- `epsilon` (perturbation magnitude in RMS): ranges from **0.05 to 1.5** with linear scaling
- `gain` (slight input amplification, typically 1.0–1.06)
- `temperature` (randomness added to noise, typically 0.0–0.15)

**Current aggressive settings** (optimized for high WER):
- **Privacy Level 93**: epsilon ≈ 1.40 (strong ASR confusion)
- **Privacy Level 100**: epsilon = 1.50 (maximum)
- **Energy mask clamp**: 0.2–1.0 (allows stronger perturbations even in silent regions)

You can tune `min_eps`, `max_eps`, and the energy-mask clamp to control the privacy vs. quality trade-off. Lower `epsilon` keeps audio cleaner but reduces privacy; higher `epsilon` increases privacy and ASR confusion (higher WER).

---

## 🐞 Troubleshooting

| Issue                        | Fix                              |
| ---------------------------- | -------------------------------- |
| Whisper model won't download | Check internet & disk space      |
| PESQ missing                 | It will fall back to WER + SNR   |
| Mic doesn't work             | Browser + OS permission required |
| Heavy GPU usage              | Disable GPU in Whisper if needed |

---

## 📝 Metrics File Format

`results/metrics_report.json` is organized by detected language, then attack name. Example:

```json
{
  "en": {
    "NNG": {
      "WER": 0.62,
      "PESQ": 2.7,
      "SNR": 11.0,
      "original_language": "en",
      "perturbed_language": "en",
      "language_mismatch": false
    }
  }
}
```

---

## 🔗 Quick Examples

Generate a perturbed file from the command line:

```bash
.venv/bin/python -c "from lnng_inference import generate_neural_noise; generate_neural_noise('data/original.wav','data/nn_test.wav', privacy_level=80)"
```

Run a privacy sweep and log metrics:

```bash
.venv/bin/python - <<'PY'
from lnng_inference import generate_neural_noise
from asr_and_metrics import evaluate
levels=[20,50,80,100]
for lvl in levels:
    out=f'data/nn_priv{lvl}.wav'
    generate_neural_noise('data/original.wav', out, privacy_level=lvl)
    print(f"Privacy {lvl}:", evaluate('data/original.wav', out))
PY
```

---

## 🤝 Contributing

Feel free to open PRs. Suggested additions:
- Add an "aggressiveness" multiplier slider in the UI
- Add a batch-run tool that writes CSV summaries
- Expand support for additional attack methods

---

## 📜 License

MIT — free for research and personal use.

---

## 🌍 Automatic Language Detection

SoundCloak uses **Whisper's built-in multilingual capabilities** for automatic language detection—no manual language selection required.

### How It Works

- **Auto-Detection**: Whisper automatically detects the language of both original and perturbed audio
- **Multilingual Support**: Handles English, Hindi, Kannada, and 90+ other languages
- **Code-Switching Friendly**: Works with mixed-language audio (detects dominant language)
- **Privacy Signal**: Language mismatches between original and perturbed audio indicate strong ASR confusion

### Language Mismatch as Privacy Indicator

When an attack is effective enough to confuse the ASR:
- **Original**: Detected as `en` (English)
- **Perturbed**: Detected as `hi` (Hindi) or `unknown`
- **Result**: `language_mismatch: true` flag set

This is a **qualitative privacy signal** beyond WER/PESQ/SNR—if the ASR can't even identify the correct language, privacy protection is very strong.

### Metrics Organization

Results are organized by detected language:
```json
{
  "en": {
    "NNG": {
      "WER": 0.75,
      "PESQ": 2.3,
      "SNR": 10.5,
      "original_language": "en",
      "perturbed_language": "en",
      "language_mismatch": false
    }
  },
  "hi": {
    "NNG": {
      "WER": 0.82,
      "PESQ": 2.1,
      "SNR": 9.2,
      "original_language": "hi",
      "perturbed_language": "unknown",
      "language_mismatch": true
    }
  }
}
```

### Testing Scenarios

✅ **English audio** → Detected as `en`  
✅ **Hindi audio** → Detected as `hi`  
✅ **Kannada audio** → Detected as `kn`  
✅ **Mixed language** → Dominant language detected  
✅ **Strong attack** → Language mismatch flag set

---

🎉 **SoundCloak** — Protecting Voice Privacy with Neural Noise
