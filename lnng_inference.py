"""
lnng_inference.py

Inference wrapper for the Conv1D-based Neural Noise Generator.

This generates privacy-preserving perturbations on raw waveforms by:
1. Loading the pretrained Conv1D model
2. Mapping privacy slider to perturbation strength (epsilon, gain, temperature)
3. Generating noise and adding to original audio with energy masking
4. Saving the perturbed result
"""

import os
from typing import Tuple

import numpy as np
import soundfile as sf
import torch

from lnng_model import LNNoiseGenerator

MODEL_PATH = "models/lnng_pretrained.pth"
DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


def load_model() -> LNNoiseGenerator:
    """Load the pretrained Conv1D Neural Noise Generator."""
    model = LNNoiseGenerator().to(DEVICE)
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"{MODEL_PATH} not found. Train first using train_lnng.py or download pretrained weights.")
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def privacy_to_params(privacy_level: int) -> Tuple[float, float, float]:
    """
    Map privacy slider (0–100) to perturbation parameters.
    
    Args:
        privacy_level: 0–100 slider value
        
    Returns:
        (epsilon, gain, temperature)
    """
    alpha = float(privacy_level) / 100.0
    
    # Epsilon: perturbation magnitude (RMS scale)
    # Adjusted for WER 0.7-0.85 to show garbled transcription as proof
    min_eps = 0.02
    max_eps = 0.45
    epsilon = min_eps + (max_eps - min_eps) * (alpha ** 1.5)
    
    # Gain: slight input amplification
    min_gain = 1.0
    max_gain = 1.06
    gain = min_gain + (max_gain - min_gain) * alpha
    
    # Temperature: randomness
    min_temp = 0.0
    max_temp = 0.15
    temperature = min_temp + (max_temp - min_temp) * alpha
    
    return epsilon, gain, temperature


def generate_neural_noise(input_audio: str, save_to: str, privacy_level: int = 50) -> dict:
    """
    Generate LN-NG perturbed audio with dynamic strength based on privacy_level.

    Args:
        input_audio: path to input WAV file (mono, 16kHz).
        save_to: path where perturbed audio will be saved.
        privacy_level: 0–100 slider controlling epsilon, gain, temperature.

    Returns:
        dict of parameters used for the perturbation.
    """
    model = load_model()
    epsilon, gain, temperature = privacy_to_params(privacy_level)

    # Load audio
    audio, sr = sf.read(input_audio, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # Convert to mono

    # Prepare tensor: [1, 1, T]
    wav = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0).to(DEVICE)  # [1, 1, T]

    # Apply gain
    wav = wav * gain

    with torch.no_grad():
        # Generate noise
        perturb = model(wav)  # [1, 1, T]

        # Normalize noise to unit RMS
        rms = perturb.pow(2).mean().sqrt() + 1e-8
        perturb = perturb / rms

        # Add optional randomness
        if temperature > 0.0:
            perturb = perturb + temperature * torch.randn_like(perturb)

        # Energy mask: boost noise where speech is strong
        # Compute per-sample energy in ~100ms windows
        frame_len = int(16000 * 0.1)  # 100ms at 16kHz
        energy = torch.nn.functional.avg_pool1d(wav.pow(2), kernel_size=frame_len, stride=frame_len // 2, padding=0)
        
        # Upsample energy back to original length
        energy = torch.nn.functional.interpolate(energy, size=wav.size(-1), mode="linear", align_corners=False)
        energy = energy / (energy.max() + 1e-8)
        energy = energy.clamp(0.3, 1.0)  # Balance perturbation strength and audio quality

        # Scale perturbation
        perturb = perturb * energy * epsilon

        # Ensure perturbation matches input length (model may produce slightly different length)
        if perturb.size(-1) > wav.size(-1):
            perturb = perturb[..., :wav.size(-1)]
        elif perturb.size(-1) < wav.size(-1):
            pad_len = wav.size(-1) - perturb.size(-1)
            perturb = torch.nn.functional.pad(perturb, (0, pad_len), mode="constant", value=0.0)

        # Clamp perturbation
        perturb = torch.clamp(perturb, -1.0, 1.0)

        # Add to original and clamp
        perturbed = torch.clamp(wav + perturb, -1.0, 1.0)

    # Save output
    perturbed_np = perturbed.squeeze(0).squeeze(0).cpu().numpy().astype("float32")
    sf.write(save_to, perturbed_np, sr)

    print(
        f"Saved LN-NG perturbed audio to: {save_to}\n"
        f"  privacy level = {privacy_level}\n"
        f"  epsilon = {epsilon:.3f}\n"
        f"  gain = {gain:.2f}\n"
        f"  temperature = {temperature:.2f}"
    )

    return {
        "privacy_level": int(privacy_level),
        "epsilon": float(epsilon),
        "gain": float(gain),
        "temperature": float(temperature),
    }
