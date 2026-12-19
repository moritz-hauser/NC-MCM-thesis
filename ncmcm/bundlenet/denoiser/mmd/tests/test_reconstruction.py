"""Check comparison plots and metrics without a trained encoder or worm dataset."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from ncmcm.bundlenet.denoiser.mmd.data import FrameSplit, WormData
from ncmcm.bundlenet.denoiser.mmd.evaluation import summarize_reconstructions
from ncmcm.bundlenet.denoiser.mmd.visualisations import (
    plot_activity_distributions,
    plot_correlation_matrices,
    plot_neuronal_activity,
)


@pytest.fixture
def comparison():
    original = np.random.default_rng(42).normal(size=(12, 4))
    split = FrameSplit(np.arange(12), original, np.repeat([0, 2], 6))
    worm = WormData(
        {"validation": split}, ("A", "B", "C", "D"),
        {0: "Forward", 1: "Absent", 2: "Slowing"}, 5.0,
    )
    activity = {"Original": original, "MSE": original / 2, "Other": original[:, ::-1]}
    yield activity, split, worm
    plt.close("all")


def test_activity_stacks_aligned_frames_and_maps_only_observed_behaviors(comparison):
    activity, split, worm = comparison
    fig, (heatmap, strip) = plot_neuronal_activity(activity, split, worm)
    fig.canvas.draw()
    np.testing.assert_array_equal(heatmap.images[0].get_array(), np.vstack([x.T for x in activity.values()]))
    np.testing.assert_array_equal(strip.images[0].get_array()[0], np.repeat([0, 1], 6))
    ticks = strip.images[0].colorbar.ax.get_yticklabels()
    assert [tick.get_text() for tick in ticks] == ["Forward", "Slowing"]
    np.testing.assert_array_equal(split.behavior_labels, np.repeat([0, 2], 6))


def test_boxplots_default_to_all_neurons_in_recording_order(comparison):
    activity, split, worm = comparison
    _, ax = plot_activity_distributions(activity, split, worm, behavior="Forward")
    assert [tick.get_text() for tick in ax.get_xticklabels()] == list(worm.neuron_names)


def test_boxplots_rank_within_training_behavior_and_plot_validation_values(comparison):
    activity, split, worm = comparison
    # A has the largest overall variance because it changes between behaviors.
    # Within Forward, B and C tie, so their recording order breaks the tie.
    worm.splits["train"] = FrameSplit(
        np.arange(5),
        np.array([[0, 0, 0, 0], [0, 4, 4, 1], [100, 0, 0, 0],
                  [100, 1, 3, 10], [100, 2, 6, 20]]),
        np.array([0, 0, 2, 2, 2]),
    )
    for behavior, count, columns in [("Forward", 2, [1, 2]), ("Slowing", 3, [3, 2])]:
        _, ax = plot_activity_distributions(activity, split, worm, behavior=behavior, top_k=2)
        assert [t.get_text() for t in ax.get_xticklabels()] == [worm.neuron_names[i] for i in columns]
        assert f"{count} training frames" in ax.get_title()
        mask = split.behavior_labels == (0 if behavior == "Forward" else 2)
        expected = [activity[key][mask][:, columns].mean(axis=0) for key in ("MSE", "Original", "Other")]
        means = [line.get_ydata()[0] for line in ax.lines if line.get_marker() == "^"]
        np.testing.assert_allclose(means, np.ravel(expected))


@pytest.mark.parametrize("top_k", [0, -1, 5, 1.5, True])
def test_boxplots_reject_invalid_top_k(comparison, top_k):
    with pytest.raises(ValueError, match="top_k must be an integer"):
        plot_activity_distributions(*comparison, behavior="Forward", top_k=top_k)


def test_boxplots_reject_conflicting_or_invalid_custom_selections(comparison):
    with pytest.raises(ValueError, match="either neurons or top_k"):
        plot_activity_distributions(*comparison, behavior="Forward", neurons=["A"], top_k=1)
    with pytest.raises(ValueError, match="Unknown neuron"):
        plot_activity_distributions(*comparison, behavior="Forward", neurons=["X"])
    with pytest.raises(ValueError, match="at least one neuron"):
        plot_activity_distributions(*comparison, behavior="Forward", neurons=[])


@pytest.mark.parametrize("count", [0, 1])
def test_top_k_requires_enough_training_frames_for_the_behavior(comparison, count):
    activity, split, worm = comparison
    worm.splits["train"] = FrameSplit(np.arange(2), np.zeros((2, 4)), np.array([2, 2 if not count else 0]))
    with pytest.raises(ValueError, match="at least two training frames for Forward"):
        plot_activity_distributions(activity, split, worm, behavior="Forward", top_k=1)


def test_boxplots_keep_supervisor_offsets_and_selected_means(comparison):
    activity, split, worm = comparison
    for series in (dict(list(activity.items())[:2]), activity):
        _, ax = plot_activity_distributions(
            series, split, worm, behavior="Slowing", neurons=["C", "A"]
        )
        assert [t.get_text() for t in ax.get_xticklabels()] == ["C", "A"]
        expected_order = ["MSE", "Original", *list(series)[2:]]
        assert [t.get_text() for t in ax.get_legend().get_texts()] == expected_order
        means = [line for line in ax.lines if line.get_marker() == "^"]
        expected = [series[name][6:, [2, 0]].mean(axis=0) for name in expected_order]
        np.testing.assert_allclose([line.get_ydata()[0] for line in means], np.ravel(expected))
        if len(series) == 2:
            np.testing.assert_allclose([line.get_xdata()[0] for line in means], [-0.2, 0.8, 0.2, 1.2])


def test_correlations_use_one_order_and_scale_for_every_decoder(comparison):
    activity, split, worm = comparison
    _, axes = plot_correlation_matrices(activity, split, worm, behavior="Forward")
    images = [ax.images[0] for ax in axes]
    assert all(image.get_clim() == (-1, 1) for image in images)
    np.testing.assert_allclose(images[0].get_array(), images[1].get_array())
    expected = np.corrcoef(activity["Original"][:6].T) - np.corrcoef(activity["Other"][:6].T)
    actual = images[0].get_array() - images[2].get_array()
    assert np.linalg.norm(actual) == pytest.approx(np.linalg.norm(expected))


def test_summary_uses_within_behavior_variation_and_distance(comparison):
    activity, split, worm = comparison
    summary = summarize_reconstructions(activity, split, worm)
    assert len(summary) == 4
    assert (summary["Frames"] == 6).all()
    half = summary[summary["Decoder"] == "MSE"]
    np.testing.assert_allclose(half["Median SD ratio"], 0.5)
    np.testing.assert_allclose(half["Correlation distance"], 0)
    expected = np.mean((activity["Original"][:6] / 2) ** 2)
    assert half.iloc[0]["MSE"] == pytest.approx(expected)


def test_constant_neuron_is_excluded_from_ratio_and_leaves_distance_undefined(comparison):
    activity, split, worm = comparison
    activity["Original"][:, 0] = 0
    summary = summarize_reconstructions(activity, split, worm)
    assert summary["Correlation distance"].isna().all()
    np.testing.assert_allclose(summary.loc[summary["Decoder"] == "MSE", "Median SD ratio"], 0.5)


def test_missing_behavior_and_misaligned_activity_are_rejected(comparison):
    activity, split, worm = comparison
    with pytest.raises(ValueError, match="present in this split"):
        plot_activity_distributions(activity, split, worm, behavior="Absent", neurons=["A"])
    with pytest.raises(ValueError, match="shape"):
        plot_neuronal_activity({**activity, "MSE": activity["MSE"][:-1]}, split, worm)
    with pytest.raises(ValueError, match="frame and neuron order"):
        summarize_reconstructions({**activity, "Original": activity["Original"][::-1]}, split, worm)
