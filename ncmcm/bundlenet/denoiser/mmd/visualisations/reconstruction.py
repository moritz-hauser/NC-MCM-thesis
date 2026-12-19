"""Plot aligned [frames, neurons] arrays keyed by Original and decoder names."""

import matplotlib.pyplot as plt
import numpy as np

from ncmcm.visualisers.neuronal_behavioural import plotting_neuronal_behavioural
from ..data import FrameSplit, WormData
from ..evaluation import check_activity, correlation_matrices


def _behavior_id(split: FrameSplit, worm: WormData, behavior: str) -> int:
    available = {worm.behavior_names[i]: i for i in np.unique(split.behavior_labels)}
    if behavior not in available:
        raise ValueError(f"Choose a behavior present in this split from {list(available)}.")
    return available[behavior]


def plot_neuronal_activity(activity: dict[str, np.ndarray], split: FrameSplit, worm: WormData):
    """Stack all series above one behavior strip with a shared activity scale."""
    check_activity(activity, split)
    # The toolbox expects one colorbar label per observed ID. Validation
    # omits 'No state', so close gaps in the IDs for display only.
    labels, codes = np.unique(split.behavior_labels, return_inverse=True)
    names = {code: worm.behavior_names[label] for code, label in enumerate(labels)}
    fig, axes = plotting_neuronal_behavioural(
        np.column_stack(list(activity.values())), b=codes, b_names=names, show_fig=False
    )
    heatmap, strip = axes
    count = len(activity)
    n_neurons = len(worm.neuron_names)
    # The helper makes equally tall panels. Reserve most space for activity
    # while keeping the behavior colorbar labels readable.
    fig.set_size_inches(12, 2 * count + 2.5)
    grid = heatmap.get_subplotspec().get_topmost_subplotspec().get_gridspec()
    grid.set_height_ratios([2 * count, 1.4])
    fig.subplots_adjust(hspace=0.08)
    for i in range(1, count):
        heatmap.axhline(i * n_neurons - 0.5, color="white", linewidth=1.5)
    heatmap.set_yticks((np.arange(count) + 0.5) * n_neurons - 0.5, labels=list(activity))
    heatmap.set(title=f"Neuronal activity · {n_neurons} neurons", xlabel="", ylabel="", xticks=[])
    strip.set(xlabel="Frame in split", ylabel="Behavior")
    return fig, axes


def _select_neurons(
    worm: WormData, label: int, neurons: list[str] | None, top_k: int | None,
) -> tuple[np.ndarray, str]:
    """Choose one set of columns for the original activity and every decoder."""
    names = worm.neuron_names
    if neurons is not None:
        if top_k is not None:
            raise ValueError("Provide either neurons or top_k, not both.")
        if not neurons:
            raise ValueError("Select at least one neuron.")
        for name in neurons:
            if name not in names:
                raise ValueError(f"Unknown neuron: {name}")
        return np.array([names.index(name) for name in neurons]), "Custom selection"

    if top_k is None:
        return np.arange(len(names)), f"All {len(names)} neurons"

    if (isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer))
            or not 1 <= top_k <= len(names)):
        raise ValueError(f"top_k must be an integer from 1 to {len(names)}.")
    if "train" not in worm.splits:
        raise ValueError("top_k requires the original training split.")

    # Rank within the behavior so differences between behaviors don't drive
    # selection. Neither validation frames nor decoder outputs enter the ranking.
    train = worm.splits["train"]
    states = train.neuronal_states[train.behavior_labels == label]
    if len(states) < 2:
        raise ValueError(
            f"top_k requires at least two training frames for {worm.behavior_names[label]} "
            f"(found {len(states)})."
        )
    variance = states.var(axis=0, dtype=np.float64)
    indices = np.argsort(-variance, kind="stable")[:top_k]
    return indices, f"Top {top_k} by within-behavior variance · {len(states)} training frames"


def plot_activity_distributions(
    activity: dict[str, np.ndarray], split: FrameSplit, worm: WormData,
    *, behavior: str, neurons: list[str] | None = None, top_k: int | None = None,
):
    """Show all neurons in recording order, a named list in the supplied order,
    or the top_k neurons by original training variance within this behavior.
    Ties follow recording order. Only the plotted split supplies the box values.
    """
    check_activity(activity, split)
    label = _behavior_id(split, worm, behavior)
    mask = split.behavior_labels == label
    indices, selection = _select_neurons(worm, label, neurons, top_k)
    names = [worm.neuron_names[i] for i in indices]
    fig, ax = plt.subplots(figsize=(max(8, len(indices) * 0.3), 6))

    # Adapt denoiser_analysis.compare_average_neuronal_activity: it accepts
    # only one decoder and closes the figure after saving a PDF. Keep its
    # decoder-first order, colors, mean markers and hidden outliers.
    decoders = [name for name in activity if name != "Original"]
    series = [decoders[0], "Original", *decoders[1:]]
    positions = np.arange(len(indices))
    # Two series reproduce the original offsets (+/-0.2) and width (0.35).
    spacing = 0.8 / len(series)
    for i, name in enumerate(series):
        offset = (i - (len(series) - 1) / 2) * spacing
        boxes = ax.boxplot(
            activity[name][mask][:, indices],
            positions=positions + offset, widths=0.875 * spacing,
            patch_artist=True, manage_ticks=False, showfliers=False,
            showmeans=True, label=name,
        )
        for patch in boxes["boxes"]:
            patch.set_facecolor(plt.get_cmap("tab10")(i))
            patch.set_alpha(0.6)

    ax.set_xticks(positions, names, rotation=90)
    ax.set(
        xlabel="Neuron", ylabel="Activity",
        title=f"Activity distributions · {behavior} · {mask.sum()} frames\n{selection}",
    )
    ax.legend()
    fig.tight_layout()
    return fig, ax


def plot_correlation_matrices(
    activity: dict[str, np.ndarray], split: FrameSplit, worm: WormData, *, behavior: str,
):
    """Compare Pearson correlations in the neuron order learned from original activity."""
    label = _behavior_id(split, worm, behavior)
    frames = np.count_nonzero(split.behavior_labels == label)
    matrices = correlation_matrices(activity, split)[label]
    fig, axes = plt.subplots(
        1, len(matrices), figsize=(4.5 * len(matrices), 4.5),
        sharex=True, sharey=True, layout="constrained",
    )
    # Gray distinguishes undefined correlations from values close to zero.
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="0.7")
    for ax, (name, matrix) in zip(axes, matrices.items()):
        image = ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.set(title=name, xlabel="Neuron index")
    axes[0].set_ylabel("Neuron index")
    fig.colorbar(image, ax=axes, label="Pearson correlation", shrink=0.8)
    fig.suptitle(f"Neuron correlations · {behavior} · {frames} frames")
    return fig, axes
