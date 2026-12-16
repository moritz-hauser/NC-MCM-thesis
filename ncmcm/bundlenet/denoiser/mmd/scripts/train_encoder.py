"""Train BunDLe-Net on the fixed worm 0 training split."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ncmcm.bundlenet.bundlenet import BunDLeNet, BunDLeTrainer
from ncmcm.bundlenet.denoiser.mmd.data import DEFAULT_DATA_PATH, EXCLUDED_NEURONS, load_worm0_data
from ncmcm.bundlenet.utils import torch_batch_prep


def train_encoder(output_dir: Path, epochs: int, seed: int) -> None:
    """Fit the encoder on train and save the epoch with the lowest validation loss."""
    if epochs < 1:
        raise ValueError("The number of epochs must be positive.")
    if output_dir.exists():
        raise FileExistsError(f"The encoder run directory already exists: {output_dir}")

    torch.manual_seed(seed)
    device = torch.device("cpu")
    batch_size = 100
    learning_rate = 0.001
    gamma = 0.9
    worm = load_worm0_data()
    train_states, train_labels = worm.splits["train"].encoder_arrays()
    validation_states, validation_labels = worm.splits["validation"].encoder_arrays()
    train_loader = torch_batch_prep(train_states, train_labels, device, batch_size=batch_size)
    validation_loader = torch_batch_prep(
        validation_states, validation_labels, device, batch_size=batch_size, shuffle=False
    )

    model_config = {
        "latent_dim": 3,
        "num_behaviour": len(worm.behavior_names),
        "input_shape": list(train_states.shape[-2:]),
    }
    model = BunDLeNet(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    trainer = BunDLeTrainer(model, optimizer, b_type="discrete", gamma=gamma)

    train_history = []
    validation_history = []
    best_validation_loss = float("inf")
    for epoch in range(1, epochs + 1):
        train_loss = trainer.train_loop(train_loader)
        validation_loss = trainer.test_loop(validation_loader)
        if not np.isfinite(train_loss).all() or not np.isfinite(validation_loss).all():
            raise RuntimeError(f"BunDLe-Net returned a non-finite loss at epoch {epoch}.")
        train_history.append(train_loss)
        validation_history.append(validation_loss)
        total_validation_loss = float(validation_loss[-1])
        if total_validation_loss < best_validation_loss:
            best_validation_loss = total_validation_loss
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch}/{epochs} | train {train_loss[-1]:.5f} | "
                f"validation {total_validation_loss:.5f}",
                flush=True,
            )

    config = {
        "model": model_config,
        "data_path": str(DEFAULT_DATA_PATH),
        "worm_id": 0,
        "window_size": 1,
        "neuron_names": list(worm.neuron_names),
        "behavior_names": worm.behavior_names,
        "excluded_neurons": list(EXCLUDED_NEURONS),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "gamma": gamma,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish the directory after all files have been written successfully.
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temp_dir:
        run_dir = Path(temp_dir)
        torch.save(best_weights, run_dir / "bundlenet.pt")
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        worm.save_split_indices(run_dir)
        np.savez(run_dir / "loss_history.npz", train=train_history, validation=validation_history)
        if output_dir.exists():
            raise FileExistsError(f"The encoder run directory already exists: {output_dir}")
        run_dir.rename(output_dir)

    print(f"Saved epoch {best_epoch} (validation {best_validation_loss:.5f}) to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New encoder run directory")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train_encoder(args.output_dir, args.epochs, args.seed)


if __name__ == "__main__":
    main()
