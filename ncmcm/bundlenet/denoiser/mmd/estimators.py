"""Differentiable estimators of squared maximum mean discrepancy."""

from abc import ABC, abstractmethod

import torch

from .kernels import Kernel


class MMDEstimator(ABC):
    def __init__(self, kernel: Kernel):
        self.kernel = kernel

    @abstractmethod
    def estimate_mmd_squared(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return a scalar estimate for samples [m, d] and [n, d]."""


class VStatisticMMDEstimator(MMDEstimator):
    """Biased V-statistic for MMD² including all diagonal terms (Schrab, 2025, Eq. 7)."""

    def estimate_mmd_squared(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0 or y.numel() == 0:
            raise ValueError("MMD requires two nonempty samples.")

        k_xx = self.kernel.compute_similarities(x, x)
        k_xy = self.kernel.compute_similarities(x, y)
        k_yy = self.kernel.compute_similarities(y, y)
        return k_xx.mean() - 2 * k_xy.mean() + k_yy.mean()
