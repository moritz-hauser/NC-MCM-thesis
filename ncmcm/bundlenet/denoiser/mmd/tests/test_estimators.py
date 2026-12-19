import math

import pytest
import torch

from ncmcm.bundlenet.denoiser.mmd.estimators import VStatisticMMDEstimator
from ncmcm.bundlenet.denoiser.mmd.kernels import GaussianKernel


@pytest.mark.parametrize("x, y, expected", [
    # Gretton's mmdTestSpec returns m * MMD² for equal sample sizes.
    ([0, 1, 2], [1, 2, 3], 0.21975355632483498),
    # For unequal sizes use the three matrix means from Gretton's rbf_dot.
    ([0, 1], [0, 2, 3], 0.47231280004129139),
])
def test_v_statistic_matches_gretton_octave_results(x, y, expected):
    # Both reference values use MATLAB σ = 1, hence Schrab's λ = sqrt(2).
    estimator = VStatisticMMDEstimator(GaussianKernel(bandwidth=math.sqrt(2)))
    x = torch.tensor(x, dtype=torch.float64).reshape(-1, 1)
    y = torch.tensor(y, dtype=torch.float64).reshape(-1, 1)
    assert estimator.estimate_mmd_squared(x, y).item() == pytest.approx(expected, abs=1e-12)


def test_permuted_sample_has_zero_mmd_and_gradient():
    estimator = VStatisticMMDEstimator(GaussianKernel(bandwidth=2.0))
    x = torch.tensor([[0.0], [1.0], [3.0]], dtype=torch.float64)
    y = x.flip(0).requires_grad_()
    value = estimator.estimate_mmd_squared(x, y)
    value.backward()
    assert value.item() == pytest.approx(0.0, abs=1e-12)
    torch.testing.assert_close(y.grad, torch.zeros_like(y))


def test_v_statistic_gradient_matches_finite_differences():
    estimator = VStatisticMMDEstimator(GaussianKernel(bandwidth=1.5))
    x = torch.tensor([[0.0, 1.0], [2.0, 0.0]], dtype=torch.float64)
    y = torch.tensor([[0.5, 1.0], [1.0, -0.5], [2.0, 2.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(estimator.estimate_mmd_squared, (x, y))
