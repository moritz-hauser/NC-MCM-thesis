"""Build and load the decoder used in the worm 0 experiments."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import TensorDataset

from ncmcm.bundlenet.bundlenet import BunDLeNet
from ncmcm.bundlenet.denoiser.denoiser import Denoiser
from ncmcm.bundlenet.denoiser.mmd.data import FrameSplit
from ncmcm.bundlenet.denoiser.mmd.encoder import encode_frames, load_encoder1


MSE_BASELINE_DIR = Path(__file__).resolve().parent / "artifacts" / "worm_0" / "mse_01"


def build_decoder(encoder: BunDLeNet) -> nn.Sequential:
    """Use the existing denoiser's latent-to-neuronal network on its own."""
    return Denoiser(bundlenet_model=encoder, window_size=1).tau_d_inv


def decoder_dataset(encoder: BunDLeNet, split: FrameSplit) -> TensorDataset:
    """Encode a split once and pair each latent with its own frame and label."""
    latents = encode_frames(encoder, split.neuronal_states)
    states = torch.from_numpy(split.neuronal_states)
    labels = torch.from_numpy(split.behavior_labels)
    return TensorDataset(latents, states, labels)


def load_mse_decoder1() -> nn.Sequential:
    """Load the first worm 0 MSE decoder in evaluation mode."""
    decoder = build_decoder(load_encoder1())
    weights = torch.load(MSE_BASELINE_DIR / "decoder.pt", map_location="cpu", weights_only=True)
    decoder.load_state_dict(weights)
    return decoder.eval()
