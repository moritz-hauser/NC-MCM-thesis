"""Compare neuronal reconstructions and behavior prediction on aligned frames."""

import numpy as np
import pandas as pd

from ncmcm.bundlenet.denoiser.evaluation.correlation_matrices import CorrelationMatrixAnalysis
from ncmcm.bundlenet.denoiser.evaluation.cross_decoding import CrossDecoder
from .data import FrameSplit, WormData


def check_activity(activity: dict[str, np.ndarray], split: FrameSplit) -> None:
    """Expect one [frames, neurons] array per series in the split's original order."""
    if "Original" not in activity or len(activity) < 2:
        raise ValueError("Provide Original and at least one reconstruction.")
    for name, states in activity.items():
        if states.shape != split.neuronal_states.shape:
            raise ValueError(f"{name} must have shape {split.neuronal_states.shape}.")
    if not np.array_equal(activity["Original"], split.neuronal_states):
        raise ValueError("Original must match the selected split in frame and neuron order.")


def summarize_cross_decoding(
    train_activity: dict[str, np.ndarray],
    eval_activity: dict[str, np.ndarray],
    train: FrameSplit,
    evaluation: FrameSplit,
) -> pd.DataFrame:
    """Compare each reconstruction with Original using the toolbox's linear SVMs.

    Both dictionaries must contain the same series, aligned with their split.
    Scores are fractions. Balanced accuracy uses behaviors shared by both splits.
    """
    check_activity(train_activity, train)
    check_activity(eval_activity, evaluation)
    if train_activity.keys() != eval_activity.keys():
        raise ValueError("Training and evaluation must contain the same decoder names.")
    if np.intersect1d(train.frame_indices, evaluation.frame_indices).size:
        raise ValueError("Training and evaluation frames must be disjoint.")

    # Report descriptive scores only. Shuffling individual labels would
    # ignore temporal dependence between consecutive recording frames.
    scorer = CrossDecoder(behavior_type="discrete", n_permutations=0)
    rows = []
    for name in eval_activity:
        if name == "Original":
            continue
        scores = scorer.score_from_arrays(
            train_activity["Original"], eval_activity["Original"],
            train_activity[name], eval_activity[name],
            train.behavior_labels, evaluation.behavior_labels,
        )
        # CrossDecoder calls original activity "noisy". Its original-to-original
        # reference is identical for every decoder, so show it just once.
        conditions = [
            ("Original", name, "noisy_denoised"),
            (name, "Original", "denoised_noisy"),
            (name, name, "denoised_denoised"),
        ]
        if not rows:
            conditions.insert(0, ("Original", "Original", "noisy_noisy"))
        for trained_on, evaluated_on, key in conditions:
            rows.append({
                "Trained on": trained_on,
                "Evaluated on": evaluated_on,
                "Accuracy": scores[f"acc_{key}"],
                "Balanced accuracy": scores[f"bal_acc_{key}"],
            })
    return pd.DataFrame(rows)


def correlation_matrices(activity: dict[str, np.ndarray], split: FrameSplit) -> dict:
    """Return {behavior ID: {series name: Pearson matrix}} in one shared order."""
    check_activity(activity, split)
    original = activity["Original"]
    matrices = {label: {} for label in np.unique(split.behavior_labels)}
    # Ward clustering requires finite correlations. If even the full split
    # has a constant neuron, preserve recording order for every series.
    if original.shape[1] < 2 or np.any(np.ptp(original, axis=0) == 0):
        for label, series in matrices.items():
            mask = split.behavior_labels == label
            with np.errstate(invalid="ignore", divide="ignore"):
                for name, states in activity.items():
                    series[name] = np.atleast_2d(np.corrcoef(states[mask].T))
        return matrices

    for name, states in activity.items():
        if name == "Original":
            continue
        # The toolbox clusters its second argument. Put the original there so
        # adding a decoder cannot change the order across models or behaviors.
        analysis = CorrelationMatrixAnalysis(states, original, split.behavior_labels)
        # Within a behavior, a constant neuron has undefined correlations.
        # Keep NaNs visible instead of reporting them as zero correlation.
        with np.errstate(invalid="ignore", divide="ignore"):
            result = analysis.hierarchical_clustering(base="full")
        for label, series in matrices.items():
            series["Original"] = result["denoised"][label]
            series[name] = result["original"][label]
    return matrices


def summarize_reconstructions(
    activity: dict[str, np.ndarray], split: FrameSplit, worm: WormData
) -> pd.DataFrame:
    """Report framewise MSE, median per-neuron SD ratio and correlation distance."""
    rows = []
    for label, matrices in correlation_matrices(activity, split).items():
        mask = split.behavior_labels == label
        original = activity["Original"][mask]
        original_sd = original.std(axis=0)
        # Ratios have no meaning for neurons with zero reference variation.
        varying = np.ptp(original, axis=0) > 0
        for name, matrix in matrices.items():
            if name == "Original":
                continue
            states = activity[name][mask]
            ratios = states.std(axis=0)[varying] / original_sd[varying]
            rows.append({
                "Behavior": worm.behavior_names[label],
                "Frames": len(states),
                "Decoder": name,
                "MSE": np.mean((states - original) ** 2),
                "Median SD ratio": np.median(ratios) if ratios.size else np.nan,
                # Same distance as CorrelationMatrixAnalysis.frobenius_norms(),
                # using the matrices above to avoid reclustering and printing.
                "Correlation distance": np.linalg.norm(matrix - matrices["Original"], ord="fro"),
            })
    return pd.DataFrame(rows)
