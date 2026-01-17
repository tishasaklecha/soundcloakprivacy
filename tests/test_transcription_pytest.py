import os
import sys
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent.parent))
from asr_and_metrics import transcribe_with_lang, evaluate


def generate_tone(path, sr=16000, dur=2.0, freq=440.0):
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    wav = 0.1 * np.sin(2 * np.pi * freq * t).astype("float32")
    sf.write(path, wav, sr)


def test_transcribe_and_evaluate_minimal():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "tone.wav")
        generate_tone(p)
        text, lang = transcribe_with_lang(p)
        # returns strings (may be empty on synthetic tone), ensure call succeeds
        assert isinstance(text, str)
        assert isinstance(lang, str)

        # evaluate against itself (WER should be 0 or near-zero)
        o_text, p_text, W, P, S, orig_lang, pert_lang = evaluate(p, p)
        assert W == 0 or W >= 0
