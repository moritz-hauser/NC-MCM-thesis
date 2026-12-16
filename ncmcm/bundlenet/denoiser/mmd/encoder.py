"""Reload the BunDLe-Net checkpoint used by the decoder experiments."""

import json
from pathlib import Path

import numpy as np
import torch

from ncmcm.bundlenet.bundlenet import BunDLeNet


def load_encoder(run_dir: str | Path) -> BunDLeNet:
    """Load a frozen CPU encoder from a run directory."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    encoder = BunDLeNet(**config["model"])
    weights = torch.load(run_dir / "bundlenet.pt", map_location="cpu", weights_only=True)
    encoder.load_state_dict(weights)
    return encoder.eval().requires_grad_(False)


def load_encoder1() -> BunDLeNet:
    """Load the first worm 0 encoder run."""
    run_dir = Path(__file__).resolve().parent / "artifacts" / "worm_0" / "encoder_01"
    return load_encoder(run_dir)


@torch.no_grad()
def encode_frames(encoder: BunDLeNet, neuronal_states: np.ndarray) -> torch.Tensor:
    """Encode each frame with a frozen window-size-one encoder, in input order."""
    parameter = next(encoder.parameters())
    frames = torch.as_tensor(neuronal_states, dtype=parameter.dtype, device=parameter.device)
    return encoder.tau(frames.unsqueeze(1))
