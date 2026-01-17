import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from lnng_model import LNNoiseGenerator


def test_model_forward_shape_and_validity():
    """Test basic model forward pass shape and validity."""
    B, T = 2, 16000  # 1 second of 16kHz audio
    x = torch.randn(B, 1, T)
    model = LNNoiseGenerator()
    out = model(x)
    assert out.shape == (B, 1, T), f"Unexpected shape: {out.shape}"
    assert out.dtype == x.dtype
    assert not torch.isnan(out).any(), "NaNs in output"
    assert not torch.isinf(out).any(), "Infs in output"
