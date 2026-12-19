import math

import torch

from ncmcm.bundlenet.denoiser.mmd.kernels import GaussianKernel, KernelFactory


def test_gaussian_similarity_at_one_bandwidth_is_exp_minus_one():
    x = torch.tensor([[0.0, 0.0]])
    y = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
    similarities = GaussianKernel(bandwidth=5.0).compute_similarities(x, y)
    torch.testing.assert_close(similarities, torch.tensor([[1.0, math.exp(-1)]]))


def test_factory_uses_median_of_positive_distances():
    data = torch.tensor([[0.0], [0.0], [1.0], [4.0], [10.0], [20.0]])
    kernel = KernelFactory.fit_gaussian_with_median_heuristic(data)
    # After excluding the zero distance, the two middle distances are 9 and 10.
    assert kernel.bandwidth == 9.5
