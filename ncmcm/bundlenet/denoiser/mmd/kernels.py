"""Pairwise kernels for comparing samples of neuronal states."""

from abc import ABC, abstractmethod
import math

import torch


class Kernel(ABC):
    @abstractmethod
    def compute_similarities(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return the [m, n] kernel matrix for samples [m, d] and [n, d]."""


class GaussianKernel(Kernel):
    """Gaussian kernel exp(-||x - y||² / λ²) with fixed bandwidth λ > 0.

    We use Schrab's parameterization (2025, p. 4) so his bandwidth
    collections can be used directly. For Gretton's MATLAB rbf_dot,
    the equivalent parameter is σ = λ / sqrt(2).
    """

    def __init__(self, bandwidth: float):
        if not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("The Gaussian bandwidth must be finite and positive.")
        self.bandwidth = float(bandwidth)

    def compute_similarities(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
            raise ValueError("Expected two sample matrices with the same number of features.")
        # Direct distances avoid cancellation on the diagonal of self-kernel matrices.
        distances = torch.cdist(x, y, p=2, compute_mode="donot_use_mm_for_euclid_dist")
        return torch.exp(-(distances / self.bandwidth).square())


class KernelFactory:
    @staticmethod
    @torch.no_grad()
    def fit_gaussian_with_median_heuristic(data: torch.Tensor) -> GaussianKernel:
        """Fit λ to the median positive pairwise distance (Schrab, 2025, Eq. 79)."""
        if data.ndim != 2 or data.shape[0] < 2:
            raise ValueError("Expected a matrix with at least two samples.")
        if not torch.isfinite(data).all():
            raise ValueError("Bandwidth fitting requires finite data.")

        distances = torch.pdist(data, p=2)
        positive = distances[distances > 0]
        if positive.numel() == 0:
            raise ValueError("Bandwidth fitting requires at least two distinct samples.")

        # For an even count, average the two middle distances.
        bandwidth = torch.quantile(positive, 0.5).item()
        return GaussianKernel(bandwidth)
