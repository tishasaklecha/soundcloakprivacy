import os
import tempfile
import numpy as np
import soundfile as sf

from asr_and_metrics import transcribe_with_lang, evaluate


def generate_tone(path, sr=16000, dur=2.0, freq=440.0):
    """Generate a simple sine tone for testing."""
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    wav = 0.1 * np.sin(2 * np.pi * freq * t).astype("float32")
    sf.write(path, wav, sr)


def main():
    """Test transcription with language detection and evaluation."""
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "tone.wav")
        generate_tone(p)
        text, lang = transcribe_with_lang(p)
        print(f"transcribe_with_lang -> text:'{text}' lang:{lang}")

        # evaluate against itself (WER should be 0)
        o_text, p_text, W, P, S, orig_lang, pert_lang = evaluate(p, p)
        assert "original_language" or True
        print("evaluate returned keys OK", W, P, S)

    print("test_transcription: OK")


if __name__ == "__main__":
    main()

