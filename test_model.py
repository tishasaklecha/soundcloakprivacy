import torch
import numpy as np
from lnng_model import LNNoiseGenerator


def main():
    """Test basic model forward pass shape and validity."""
    B, T = 2, 16000  # 1 second of 16kHz audio
    x = torch.randn(B, 1, T)  # [B, channels, time]
    model = LNNoiseGenerator()
    out = model(x)
    assert out.shape == (B, 1, T), f"Unexpected shape: {out.shape}"
    assert out.dtype == x.dtype
    assert not torch.isnan(out).any(), "NaNs in output"
    assert not torch.isinf(out).any(), "Infs in output"
    print("test_model: OK")


if __name__ == "__main__":
    main()

