"""Signal difference coefficients (SDC).

* :func:`pearson_sdc` -- ``1 - |rho|`` between baseline and test signal of
  each path.
* :class:`QIndexSDC` -- PCA Q-statistic (squared reconstruction error) used
  as SDC in RAPID-W/Q, paper Eqs. (8)-(9).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def pearson_sdc(baseline: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Return ``1 - |Pearson correlation|`` per path.

    ``baseline`` and ``test`` have shape (..., n_samples, n_paths) -- time
    along axis -2, paths along the last axis -- and are broadcast against each
    other, so a batch of test cases can be compared with one baseline.
    Constant signals (zero variance) give correlation 0, i.e. SDC = 1.
    """
    b = np.asarray(baseline, dtype=float)
    t = np.asarray(test, dtype=float)
    b = b - b.mean(axis=-2, keepdims=True)
    t = t - t.mean(axis=-2, keepdims=True)
    num = (b * t).sum(axis=-2)
    den = np.sqrt((b**2).sum(axis=-2) * (t**2).sum(axis=-2))
    corr = np.divide(num, den, out=np.zeros(np.broadcast_shapes(num.shape, den.shape)), where=den > 0)
    return 1.0 - np.abs(corr)


@dataclass
class _PathPCA:
    mean: np.ndarray
    scale: np.ndarray
    loadings: np.ndarray  # (n_samples, n_components)


class QIndexSDC:
    """Per-path PCA model of the intact structure; SDC = Q-statistic.

    For each path the baseline matrix X (n_baselines x n_samples) is
    standardised with the baseline mean/std, the loading matrix C is formed by
    the eigenvectors of the covariance matrix with the largest eigenvalues
    (computed via SVD), and for a test signal x::

        Q = || x_std - x_std C C^T ||^2 = x_std (I - C C^T) x_std^T   (Eq. 9)

    Parameters
    ----------
    n_components:
        Number of retained principal components l.  If ``None``,
        ``explained_variance`` decides.
    explained_variance:
        Fraction of variance to retain when ``n_components`` is ``None``.
    normalize:
        If ``True`` divide Q by the number of samples so SDC magnitudes do
        not depend on signal length.
    """

    def __init__(
        self,
        n_components: int | None = None,
        explained_variance: float = 0.95,
        normalize: bool = True,
    ) -> None:
        if n_components is not None and n_components < 1:
            raise ValueError("n_components must be >= 1")
        if not 0 < explained_variance <= 1:
            raise ValueError("explained_variance must be in (0, 1]")
        self.n_components = n_components
        self.explained_variance = explained_variance
        self.normalize = normalize
        self._models: list[_PathPCA] | None = None

    def fit(self, baselines: np.ndarray) -> "QIndexSDC":
        """Fit on baselines of shape (n_baselines, n_samples, n_paths)."""
        x = np.asarray(baselines, dtype=float)
        if x.ndim != 3 or x.shape[0] < 2:
            raise ValueError("baselines must have shape (n_baselines >= 2, n_samples, n_paths)")
        models = []
        for p in range(x.shape[2]):
            xp = x[:, :, p]
            mean = xp.mean(axis=0)
            scale = xp.std(axis=0, ddof=1)
            scale = np.where(scale > 0, scale, 1.0)
            z = (xp - mean) / scale
            _, s, vt = np.linalg.svd(z, full_matrices=False)
            var = s**2
            if self.n_components is not None:
                k = min(self.n_components, len(s))
            else:
                frac = np.cumsum(var) / var.sum() if var.sum() > 0 else np.ones_like(var)
                k = int(np.searchsorted(frac, self.explained_variance) + 1)
                k = min(k, len(s))
            models.append(_PathPCA(mean, scale, vt[:k].T))
        self._models = models
        return self

    @property
    def n_paths(self) -> int:
        if self._models is None:
            raise RuntimeError("QIndexSDC is not fitted")
        return len(self._models)

    def components_per_path(self) -> list[int]:
        if self._models is None:
            raise RuntimeError("QIndexSDC is not fitted")
        return [m.loadings.shape[1] for m in self._models]

    def transform(self, test: np.ndarray) -> np.ndarray:
        """Q-index per path for test data of shape (..., n_samples, n_paths)."""
        if self._models is None:
            raise RuntimeError("QIndexSDC is not fitted")
        t = np.asarray(test, dtype=float)
        if t.shape[-1] != len(self._models):
            raise ValueError(f"expected {len(self._models)} paths, got {t.shape[-1]}")
        out = np.empty(t.shape[:-2] + (len(self._models),))
        for p, m in enumerate(self._models):
            z = (t[..., :, p] - m.mean) / m.scale
            resid = z - (z @ m.loadings) @ m.loadings.T
            q = (resid**2).sum(axis=-1)
            out[..., p] = q / z.shape[-1] if self.normalize else q
        return out
