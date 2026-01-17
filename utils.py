# utils.py
import soundfile as sf
import numpy as np


def _load_mono(path: str):
    """
    Load audio as mono float32 array using soundfile.
    Returns: (audio: np.ndarray [T], sr: int)
    """
    audio, sr = sf.read(path, dtype="float32")  # (T,) or (T, C)

    # Convert stereo → mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    return audio.astype("float32"), sr


def compute_snr(file1: str, file2: str) -> float:
    """
    Compute simple SNR (dB) between file1 (reference) and file2 (perturbed),
    using only soundfile + numpy.

    SNR = 10 * log10(P_signal / P_noise)
    """
    ref, sr1 = _load_mono(file1)
    deg, sr2 = _load_mono(file2)

    # Ensure both have samples
    if ref.size == 0 or deg.size == 0:
        return float("nan")

    # Align lengths
    min_len = min(len(ref), len(deg))
    ref = ref[:min_len]
    deg = deg[:min_len]

    if sr1 != sr2:
        # Still mathematically OK, but log a warning if you want:
        print(f"Warning: SNR computed with mismatched sample rates ({sr1} vs {sr2})")

    noise = deg - ref
    sig_power = float(np.mean(ref ** 2))
    noise_power = float(np.mean(noise ** 2)) + 1e-12  # avoid divide-by-zero

    if sig_power <= 0:
        return float("nan")

    snr_db = 10.0 * np.log10(sig_power / noise_power)
    return snr_db
