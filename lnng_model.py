import torch
import torch.nn as nn


class LNNoiseGenerator(nn.Module):
    """
    Lightweight Neural Noise Generator (LNNG) using Conv1D architecture.
    
    - Input: Raw waveform [B, 1, T] (16kHz mono audio)
    - Output: Perturbation noise [B, 1, T] (same shape as input)
    
    Architecture:
    - Conv1D encoder (downsampling)
    - Bottleneck layers
    - ConvTranspose1D decoder (upsampling back to original length)
    
    Design: Lightweight, no recurrence, learns to produce smooth perturbations.
    """
    
    def __init__(self, in_channels: int = 1, latent_dim: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        
        # Encoder: Conv1D layers with stride for downsampling (more capacity)
        self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=15, stride=4, padding=7)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=15, stride=4, padding=7)
        self.bn2 = nn.BatchNorm1d(64)
        self.conv3 = nn.Conv1d(64, 128, kernel_size=15, stride=4, padding=7)
        self.bn3 = nn.BatchNorm1d(128)
        self.conv4 = nn.Conv1d(128, latent_dim, kernel_size=15, stride=2, padding=7)
        self.bn4 = nn.BatchNorm1d(latent_dim)
        
        # Bottleneck with nonlinearity
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU(0.2)
        
        # Decoder: ConvTranspose1D layers with stride for upsampling (more capacity)
        self.deconv1 = nn.ConvTranspose1d(latent_dim, 128, kernel_size=15, stride=2, padding=7, output_padding=1)
        self.bn5 = nn.BatchNorm1d(128)
        self.deconv2 = nn.ConvTranspose1d(128, 64, kernel_size=15, stride=4, padding=7, output_padding=3)
        self.bn6 = nn.BatchNorm1d(64)
        self.deconv3 = nn.ConvTranspose1d(64, 32, kernel_size=15, stride=4, padding=7, output_padding=3)
        self.bn7 = nn.BatchNorm1d(32)
        self.deconv4 = nn.ConvTranspose1d(32, in_channels, kernel_size=15, stride=4, padding=7, output_padding=3)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 1, T] raw waveform
        returns: noise [B, 1, T] perturbation
        """
        # Encoder with batch normalization
        h = self.leaky_relu(self.bn1(self.conv1(x)))  # [B, 32, T/4]
        h = self.leaky_relu(self.bn2(self.conv2(h)))  # [B, 64, T/16]
        h = self.leaky_relu(self.bn3(self.conv3(h)))  # [B, 128, T/64]
        h = self.leaky_relu(self.bn4(self.conv4(h)))  # [B, latent_dim, T/128]
        
        # Decoder with batch normalization
        h = self.leaky_relu(self.bn5(self.deconv1(h)))  # [B, 128, T/64]
        h = self.leaky_relu(self.bn6(self.deconv2(h)))  # [B, 64, T/16]
        h = self.leaky_relu(self.bn7(self.deconv3(h)))  # [B, 32, T/4]
        noise = torch.tanh(self.deconv4(h))              # [B, 1, T] - tanh for bounded output
        
        # Ensure output shape matches input by padding or truncating
        if noise.shape[-1] < x.shape[-1]:
            # Pad with zeros if too short
            pad_amount = x.shape[-1] - noise.shape[-1]
            noise = torch.nn.functional.pad(noise, (0, pad_amount))
        elif noise.shape[-1] > x.shape[-1]:
            # Truncate if too long
            noise = noise[..., :x.shape[-1]]
        
        return noise
