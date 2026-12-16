"""Prepare the fixed worm 0 splits for the decoder experiments."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ncmcm.bundlenet.utils import prep_data
from ncmcm.data_loaders.matlab_dataset import Database


DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parents[4] / "datasets/raw/c_elegans/NoStim_Data.mat"
)
EXCLUDED_NEURONS = ("AVAR", "AVAL", "SMDVR", "SMDVL", "SMDDR", "SMDDL", "RIBR", "RIBL")

# Half-open ranges fixed for this recording. The gaps keep bouts across the
# nominal split boundaries from appearing in two splits.
WORM_0_RANGES = {
    "train": (0, 1872),
    "validation": (1883, 2499),
    "test": (2509, 3137),
}


@dataclass
class FrameSplit:
    """One contiguous stretch of the recording with per-frame labels."""

    frame_indices: np.ndarray
    neuronal_states: np.ndarray
    behavior_labels: np.ndarray

    def encoder_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Return adjacent frame pairs and the label of each pair's second frame."""
        pairs, next_labels = prep_data(self.neuronal_states, self.behavior_labels, win=1)
        return pairs.astype(np.float32, copy=False), next_labels


@dataclass
class WormData:
    """Prepared splits and the metadata needed to interpret their columns."""

    splits: dict[str, FrameSplit]
    neuron_names: tuple[str, ...]
    behavior_names: dict[int, str]
    fps: float

    def save_split_indices(self, output_dir: str | Path) -> Path:
        """Save all three splits using zero-based indices into the original recording."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "split_indices.npz"
        np.savez(path, **{name: split.frame_indices for name, split in self.splits.items()})
        return path


def load_worm0_data(data_path: str | Path = DEFAULT_DATA_PATH) -> WormData:
    """Load worm 0, apply the demo's neuron exclusions, and split the raw frames."""
    recording = Database(str(data_path), dataset_no=0)
    recording.exclude_neurons(EXCLUDED_NEURONS)

    neuronal_states = np.asarray(recording.neuron_traces.T, dtype=np.float32)
    behavior_labels = np.asarray(recording.behaviour, dtype=np.int64)
    n_frames = WORM_0_RANGES["test"][1]
    if neuronal_states.shape[0] != n_frames or behavior_labels.shape != (n_frames,):
        raise ValueError(f"The fixed worm 0 splits expect {n_frames} labeled frames.")

    splits = {
        name: FrameSplit(
            frame_indices=np.arange(start, stop),
            neuronal_states=neuronal_states[start:stop],
            behavior_labels=behavior_labels[start:stop],
        )
        for name, (start, stop) in WORM_0_RANGES.items()
    }
    return WormData(
        splits=splits,
        neuron_names=tuple(map(str, recording.neuron_names)),
        behavior_names=dict(recording.behaviour_names),
        fps=float(np.asarray(recording.fps).item()),
    )
