import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent))
from lnng_inference import generate_neural_noise
from asr_and_metrics import evaluate


def generate_short_wav(path, sr=16000, dur=2.0):
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    wav = 0.1 * np.sin(2 * np.pi * 220.0 * t).astype("float32")
    sf.write(path, wav, sr)


def test_end_to_end_generate_and_evaluate():
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src.wav")
        dst = os.path.join(td, "pert.wav")
        generate_short_wav(src)
        params = generate_neural_noise(src, dst, privacy_level=50)
        assert os.path.exists(dst), "Perturbed file not created"
        res = evaluate(src, dst)
        # ensure evaluate returns a tuple-like response
        assert isinstance(res, tuple) or isinstance(res, list)
        assert "privacy_level" in params
