"""
Enhanced training script for the Conv1D Neural Noise Generator.
Optimized for higher WER to improve privacy protection.
"""

import os
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchaudio
import soundfile as sf
import numpy as np
from pathlib import Path
from lnng_model import LNNoiseGenerator

class LibriSpeechDataset(Dataset):
    """Loads FLAC files from LibriSpeech dataset."""
    
    def __init__(self, data_path: str, sr: int = 16000, seg_sec: float = 2.0, max_items: int = 500):
        self.sr = sr
        self.seg_samples = int(seg_sec * sr)
        self.files = []
        
        if data_path and os.path.exists(data_path):
            p = Path(data_path)
            for f in p.rglob("*.flac"):
                self.files.append(f)
            self.files = self.files[:max_items]
        
        print(f"Found {len(self.files)} audio files")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        path = self.files[idx]
        audio, sr = sf.read(str(path), dtype="float32")
        
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        
        if sr != self.sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sr)
        
        # Ensure correct length
        if len(audio) < self.seg_samples:
            n_repeat = (self.seg_samples + len(audio) - 1) // len(audio)
            audio = np.tile(audio, n_repeat)[:self.seg_samples]
        else:
            start = np.random.randint(0, len(audio) - self.seg_samples + 1)
            audio = audio[start:start + self.seg_samples]
        
        return audio.astype("float32")

def collate_batch(batch):
    arr = np.stack(batch, axis=0)
    return torch.from_numpy(arr)

def train():
    # Hyperparameters optimized for higher WER
    EPOCHS = 30
    BATCH_SIZE = 8
    LR = 0.0005
    LAMBDA_PERT = 1.8  # Lower = more perturbation allowed
    LAMBDA_ENERGY = 0.15  # Lower = higher energy noise
    DATA_PATH = "data/librispeech/LibriSpeech/dev-clean"
    SAVE_DIR = "models"
    
    os.makedirs(SAVE_DIR, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Dataset
    ds = LibriSpeechDataset(data_path=DATA_PATH, sr=16000, seg_sec=2.0, max_items=500)
    if len(ds) == 0:
        print("No audio files found! Training with synthetic data.")
        # Fallback to synthetic data
        class SyntheticDataset(Dataset):
            def __len__(self):
                return 100
            def __getitem__(self, idx):
                t = np.linspace(0, 2, 32000, endpoint=False)
                freq = 220 + idx * 10
                return (0.1 * np.sin(2 * np.pi * freq * t)).astype("float32")
        ds = SyntheticDataset()
    
    dl = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch, num_workers=0)
    
    # Model
    model = LNNoiseGenerator(latent_dim=256).to(device)  # Larger latent dim
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    # Feature extractors
    mfcc = torchaudio.transforms.MFCC(
        sample_rate=16000,
        n_mfcc=40,
        melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 64},
    ).to(device)
    
    print(f"\nTraining Configuration:")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LR}")
    print(f"  Lambda Perturbation: {LAMBDA_PERT}")
    print(f"  Lambda Energy: {LAMBDA_ENERGY}")
    print(f"  Dataset Size: {len(ds)}")
    print(f"\nStarting training...\n")
    
    best_rep_dist = 0.0
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        epoch_pert = 0.0
        epoch_rep = 0.0
        epoch_energy = 0.0
        num_batches = 0
        
        for i, batch in enumerate(dl):
            batch = batch.to(device).unsqueeze(1)  # [B, 1, T]
            
            # Forward pass
            perturb = model(batch)
            perturbed = torch.clamp(batch + perturb, -1.0, 1.0)
            
            # Loss 1: Perturbation penalty (encourage small but effective noise)
            pert_loss = F.mse_loss(perturb, torch.zeros_like(perturb))
            
            # Loss 2: Maximize representation distance (MFCC)
            norm_batch = batch / (batch.abs().max(dim=-1, keepdim=True).values + 1e-9)
            norm_pert = perturbed / (perturbed.abs().max(dim=-1, keepdim=True).values + 1e-9)
            
            rep_orig = mfcc(norm_batch)
            rep_pert = mfcc(norm_pert)
            rep_dist = F.l1_loss(rep_pert, rep_orig)
            
            # Loss 3: Energy regularizer
            energy_loss = perturb.pow(2).mean()
            
            # Total loss (negative rep_dist to maximize it)
            loss = LAMBDA_PERT * pert_loss - 2.0 * rep_dist + LAMBDA_ENERGY * energy_loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            epoch_pert += pert_loss.item()
            epoch_rep += rep_dist.item()
            epoch_energy += energy_loss.item()
            num_batches += 1
        
        scheduler.step()
        
        # Epoch summary
        avg_loss = epoch_loss / num_batches
        avg_pert = epoch_pert / num_batches
        avg_rep = epoch_rep / num_batches
        avg_energy = epoch_energy / num_batches
        
        print(f"Epoch [{epoch}/{EPOCHS}]  Loss: {avg_loss:.4f}  |  "
              f"Pert: {avg_pert:.4f}  Rep: {avg_rep:.4f}  Energy: {avg_energy:.4f}  |  "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Save best model based on representation distance
        if avg_rep > best_rep_dist:
            best_rep_dist = avg_rep
            ckpt_path = Path(SAVE_DIR) / "lnng_pretrained.pth"
            torch.save(model.state_dict(), ckpt_path)
            print(f"  ✓ Saved best model (rep_dist: {avg_rep:.4f})")
    
    print(f"\nTraining complete! Best representation distance: {best_rep_dist:.4f}")
    print(f"Model saved to: {SAVE_DIR}/lnng_pretrained.pth")

if __name__ == "__main__":
    train()
