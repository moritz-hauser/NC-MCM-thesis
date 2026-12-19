"""Reconstruction training and evaluation shared by the decoder experiments."""

import torch
from torch import nn
from torch.nn.functional import mse_loss
from torch.optim import Optimizer
from torch.utils.data import DataLoader


def train_mse_epoch(decoder: nn.Module, loader: DataLoader, optimizer: Optimizer) -> float:
    """Run one epoch of MSE updates and return MSE per neuronal value."""
    decoder.train()
    squared_error = 0.0
    num_values = 0
    for latents, states, _labels in loader:
        optimizer.zero_grad()
        reconstructed = decoder(latents)
        loss = mse_loss(reconstructed, states)
        loss.backward()
        optimizer.step()

        squared_error += loss.item() * states.numel()
        num_values += states.numel()
    return squared_error / num_values


@torch.no_grad()
def evaluate_mse(decoder: nn.Module, loader: DataLoader) -> float:
    """Return MSE per neuronal value with the decoder in evaluation mode."""
    decoder.eval()
    squared_error = 0.0
    num_values = 0
    for latents, states, _labels in loader:
        reconstructed = decoder(latents)
        squared_error += mse_loss(reconstructed, states, reduction="sum").item()
        num_values += states.numel()
    return squared_error / num_values
