"""Verify that named reconstruction comparisons preserve the toolbox scores."""

import numpy as np
import pytest

from ncmcm.bundlenet.denoiser.evaluation.cross_decoding import CrossDecoder
from ncmcm.bundlenet.denoiser.mmd.data import FrameSplit
from ncmcm.bundlenet.denoiser.mmd.evaluation import summarize_cross_decoding


@pytest.fixture
def splits():
    rng = np.random.default_rng(42)
    train = FrameSplit(np.arange(20), rng.normal(size=(20, 4)), np.repeat([0, 3], [12, 8]))
    validation = FrameSplit(np.arange(24, 34), rng.normal(size=(10, 4)), np.repeat([0, 3], [7, 3]))

    def activity(split):
        x = split.neuronal_states
        return {"Original": x, "MSE": x + 1, "Other": x[:, ::-1]}

    return activity(train), activity(validation), train, validation


def test_cross_decoding_matches_toolbox_in_both_directions_for_each_decoder(splits):
    training, validation, train, val = splits
    # Match decoders by name even if the two dictionaries have different orders.
    training = dict(reversed(training.items()))
    scores = summarize_cross_decoding(training, validation, train, val)
    table = scores.set_index(["Trained on", "Evaluated on"], verify_integrity=True)
    assert len(table) == 7
    for name in ("MSE", "Other"):
        expected = CrossDecoder("discrete", n_permutations=0).score_from_arrays(
            train.neuronal_states, val.neuronal_states, training[name], validation[name],
            train.behavior_labels, val.behavior_labels,
        )
        for source, source_key in [("Original", "noisy"), (name, "denoised")]:
            for target, target_key in [("Original", "noisy"), (name, "denoised")]:
                row = table.loc[(source, target)]
                key = f"{source_key}_{target_key}"
                assert row["Accuracy"] == pytest.approx(expected[f"acc_{key}"])
                assert row["Balanced accuracy"] == pytest.approx(expected[f"bal_acc_{key}"])


def test_cross_decoding_requires_matching_decoders(splits):
    training, validation, train, val = splits
    del validation["Other"]
    with pytest.raises(ValueError, match="same decoder names"):
        summarize_cross_decoding(training, validation, train, val)


def test_cross_decoding_rejects_overlapping_frames(splits):
    training, validation, train, val = splits
    val.frame_indices[0] = train.frame_indices[-1]
    with pytest.raises(ValueError, match="disjoint"):
        summarize_cross_decoding(training, validation, train, val)
