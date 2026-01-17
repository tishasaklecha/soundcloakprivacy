# asr_and_metrics.py
import os
import ssl
import json
import urllib.request

import numpy as np
import soundfile as sf
import librosa
import whisper
from jiwer import wer

from utils import compute_snr

# Try to import pesq, but provide fallback if unavailable
try:
    from pesq import pesq
except ImportError:
    def pesq(fs, ref, deg, mode):
        """Fallback PESQ function when pesq package is not available."""
        return -1.0

# Whisper config
MODEL_NAME = "base"
_model = None


def _get_model():
    """Lazy load Whisper model, handling SSL certificate issues."""
    global _model
    if _model is None:
        # Disable SSL verification for Whisper model download (common issue on some systems)
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE

        original_opener = urllib.request.urlopen

        def patched_urlopen(*args, **kwargs):
            kwargs.setdefault("context", ssl_context)
            return original_opener(*args, **kwargs)

        urllib.request.urlopen = patched_urlopen
        try:
            _model = whisper.load_model(MODEL_NAME)
        finally:
            urllib.request.urlopen = original_opener
    return _model


def _load_audio_for_whisper(path: str, target_sr: int = 16000) -> np.ndarray:
    """
    Load audio with soundfile + librosa and return mono float32 at target_sr.
    This bypasses Whisper's internal ffmpeg loader entirely.
    """
    audio, sr = sf.read(path, dtype="float32")  # (T,) or (T, C)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)

    # Whisper expects float32 NumPy 1D array
    return audio.astype("float32")


def transcribe(path: str) -> str:
    """
    Returns text from Whisper model's transcription.
    Uses our own loader (soundfile+librosa) so ffmpeg is NOT used.
    """
    if not os.path.exists(path):
        print(f"Warning: Audio file not found: {path}")
        return ""

    try:
        model = _get_model()
        audio = _load_audio_for_whisper(path)
        out = model.transcribe(audio)  # pass array, so no ffmpeg
        text = out.get("text", "").strip()
        if not text:
            print(f"Warning: Whisper returned empty transcription for {path}")
        return text
    except Exception as e:
        import traceback
        print(f"Error transcribing {path}: {e}")
        traceback.print_exc()
        return ""


def transcribe_with_lang(path: str):
    """
    Transcribe audio and automatically detect language.
    Returns: (text: str, language_code: str)
    
    Example:
        text, lang = transcribe_with_lang("audio.wav")
        # Returns: ("Hello world", "en") or ("नमस्ते", "hi")
    """
    if not os.path.exists(path):
        print(f"Warning: Audio file not found: {path}")
        return "", "unknown"

    try:
        model = _get_model()
        audio = _load_audio_for_whisper(path)
        result = model.transcribe(audio, task="transcribe")  # NO language= argument
        text = result.get("text", "").strip()
        lang = result.get("language", "unknown")
        
        if not text:
            print(f"Warning: Whisper returned empty transcription for {path}")
        
        return text, lang
    except Exception as e:
        import traceback
        print(f"Error transcribing {path}: {e}")
        traceback.print_exc()
        return "", "unknown"


def evaluate(original: str, perturbed: str):
    """
    Evaluate privacy metrics between original and perturbed audio.
    Auto-detects language for each audio file.
    
    Returns: (o_text, p_text, W, P, S, orig_lang, pert_lang)
    """
    # 1. ASR texts with language detection
    o_text, orig_lang = transcribe_with_lang(original)
    p_text, pert_lang = transcribe_with_lang(perturbed)

    # 2. WER
    try:
        W = wer(o_text, p_text)
    except Exception as e:
        print("WER computation failed:", e)
        W = -1.0

    # 3. PESQ (optional / best-effort)
    try:
        ref_audio, ref_sr = sf.read(original, dtype="float32")
        deg_audio, deg_sr = sf.read(perturbed, dtype="float32")

        min_len = min(len(ref_audio), len(deg_audio))
        ref_audio = ref_audio[:min_len]
        deg_audio = deg_audio[:min_len]

        if ref_sr != 16000 or deg_sr != 16000:
            print(
                f"Warning: Skipping PESQ (requires 16kHz) "
                f"(ref_sr={ref_sr}, deg_sr={deg_sr})"
            )
            P = -1.0
        else:
            P = pesq(16000, ref_audio, deg_audio, "wb")
            if isinstance(P, (list, tuple)):
                P = float(P[0]) if len(P) > 0 else -1.0
            elif isinstance(P, str):
                P = -1.0
            else:
                P = float(P)
    except Exception as e:
        print("PESQ computation failed:", e)
        P = -1.0

    # 4. SNR
    try:
        S = compute_snr(original, perturbed)
    except Exception as e:
        print("SNR computation failed:", e)
        S = float("nan")

    return o_text, p_text, W, P, S, orig_lang, pert_lang


def save_metrics(attack_name, metrics, detected_lang="unknown"):
    """
    Save metrics to JSON file organized by detected language.
    
    Args:
        attack_name: Name of the attack (e.g., "NNG", "White Noise", "FGSM")
        metrics: Tuple of (o_text, p_text, W, P, S, orig_lang, pert_lang)
        detected_lang: Primary language code (defaults to metrics[5] if available)
    """
    os.makedirs("results", exist_ok=True)
    file = "results/metrics_report.json"
    data = {}

    if os.path.exists(file):
        try:
            with open(file, "r") as f:
                content = f.read().strip()
                if content:
                    data = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            data = {}

    # Extract language info from metrics tuple
    if len(metrics) >= 7:
        orig_lang = metrics[5]
        pert_lang = metrics[6]
    else:
        orig_lang = detected_lang
        pert_lang = detected_lang

    # Use original language as the key, unless it's unknown
    lang_key = orig_lang if orig_lang != "unknown" else pert_lang
    lang_key = lang_key if lang_key != "unknown" else "unknown"

    # Ensure language key exists in data
    if lang_key not in data:
        data[lang_key] = {}

    # Store metrics with language info
    data[lang_key][attack_name] = {
        "WER": float(metrics[2]),
        "PESQ": float(metrics[3]) if isinstance(metrics[3], (int, float)) else metrics[3],
        "SNR": float(metrics[4]),
        "original_language": orig_lang,
        "perturbed_language": pert_lang,
        "language_mismatch": orig_lang != pert_lang,  # Flag if attack confused language detection
    }

    with open(file, "w") as f:
        json.dump(data, f, indent=4)
    print(f"Saved metrics for {attack_name} (detected lang: {lang_key}) in {file}")
