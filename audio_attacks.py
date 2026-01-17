# audio_attacks.py
import torch
import soundfile as sf
import numpy as np

def white_noise(path_in, path_out, factor=0.02):
    """
    Add Gaussian white noise to the audio and save.
    factor controls noise amplitude relative to signal.
    """
    audio_data, sr = sf.read(path_in, dtype='float32')
    # Convert to mono if stereo
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)
    
    # Generate white noise
    noise = np.random.randn(len(audio_data)).astype('float32') * factor
    perturbed = audio_data + noise
    # Clamp to valid range
    perturbed = np.clip(perturbed, -1.0, 1.0)
    
    sf.write(path_out, perturbed, sr)
    print(f"Saved white noise audio to: {path_out}")

def fgsm_attack(path_in, path_out, eps=0.01):
    """
    A simulated FGSM-like attack for audio (not full ASR-gradient FGSM).
    This is a simple proxy: add sign of random noise scaled by eps.
    """
    audio_data, sr = sf.read(path_in, dtype='float32')
    # Convert to mono if stereo
    if audio_data.ndim > 1:
        audio_data = audio_data.mean(axis=1)
    
    # Generate FGSM-like perturbation
    grad = np.sign(np.random.randn(len(audio_data)).astype('float32'))
    adv = audio_data + eps * grad
    # Clamp to valid audio range -1..1
    adv = np.clip(adv, -1.0, 1.0)
    
    sf.write(path_out, adv, sr)
    print(f"Saved FGSM-like audio to: {path_out}")

if __name__ == "__main__":
    white_noise("data/original.wav", "data/white_noise.wav")
    fgsm_attack("data/original.wav", "data/fgsm_attack.wav")
