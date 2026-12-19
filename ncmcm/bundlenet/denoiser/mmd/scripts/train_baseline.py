"""Train the worm 0 neuronal reconstruction baseline with MSE."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from ncmcm.bundlenet.denoiser.mmd.data import load_worm0_data
from ncmcm.bundlenet.denoiser.mmd.decoder import MSE_BASELINE_DIR, build_decoder, decoder_dataset
from ncmcm.bundlenet.denoiser.mmd.encoder import load_encoder1
from ncmcm.bundlenet.denoiser.mmd.trainer import evaluate_mse, train_mse_epoch


def train_baseline(output_dir: Path, epochs: int, seed: int) -> None:
    """Fit the decoder and save the epoch with the lowest validation MSE."""
    if epochs < 1:
        raise ValueError("The number of epochs must be positive.")
    if output_dir.exists():
        raise FileExistsError(f"The decoder run directory already exists: {output_dir}")

    worm = load_worm0_data()
    encoder = load_encoder1()
    torch.manual_seed(seed)
    decoder = build_decoder(encoder)
    initial_weights = deepcopy(decoder.state_dict())

    batch_size = 64
    learning_rate = 0.001
    train_loader = DataLoader(
        decoder_dataset(encoder, worm.splits["train"]),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    validation_loader = DataLoader(
        decoder_dataset(encoder, worm.splits["validation"]), batch_size=batch_size
    )
    optimizer = torch.optim.Adam(decoder.parameters(), lr=learning_rate)

    train_history = []
    validation_history = []
    best_validation_mse = float("inf")
    for epoch in range(1, epochs + 1):
        train_mse = train_mse_epoch(decoder, train_loader, optimizer)
        validation_mse = evaluate_mse(decoder, validation_loader)
        if not np.isfinite(validation_mse):
            raise RuntimeError(f"Validation MSE became non-finite at epoch {epoch}.")
        train_history.append(train_mse)
        validation_history.append(validation_mse)

        if validation_mse < best_validation_mse:
            best_validation_mse = validation_mse
            best_epoch = epoch
            best_weights = deepcopy(decoder.state_dict())
        if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch}/{epochs} | train MSE {train_mse:.5f} | "
                f"validation MSE {validation_mse:.5f}",
                flush=True,
            )

    config = {
        "worm_id": 0,
        "encoder_run": "encoder_01",
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "best_epoch": best_epoch,
        "best_validation_mse": best_validation_mse,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp_dir:
        run_dir = Path(temp_dir)
        torch.save(initial_weights, run_dir / "decoder_initial.pt")
        torch.save(best_weights, run_dir / "decoder.pt")
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        np.savez(run_dir / "loss_history.npz", train=train_history, validation=validation_history)
        run_dir.rename(output_dir)

    print(f"Saved epoch {best_epoch} (validation MSE {best_validation_mse:.5f}) to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=MSE_BASELINE_DIR)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train_baseline(args.output_dir, args.epochs, args.seed)


if __name__ == "__main__":
    main()
