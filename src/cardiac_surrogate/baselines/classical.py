"""Baselines without a neural network.

Each model maps a parameter matrix ``[n_runs, n_parameters]`` to displacement fields
``[n_runs, N, 3]`` on the shared mesh, with ``fit(params, displacements)`` and
``predict(params)``.
"""

from __future__ import annotations

import numpy as np


class NoMotion:
    """Predict the reference geometry unchanged."""

    def fit(self, params: np.ndarray, displacements: np.ndarray) -> NoMotion:
        self._shape = displacements.shape[1:]
        return self

    def predict(self, params: np.ndarray) -> np.ndarray:
        return np.zeros((len(params), *self._shape))


class MeanDisplacement:
    """Predict the mean training displacement for every run, ignoring the parameters."""

    def fit(self, params: np.ndarray, displacements: np.ndarray) -> MeanDisplacement:
        self.mean_ = displacements.mean(axis=0)
        return self

    def predict(self, params: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.mean_, (len(params), *self.mean_.shape)).copy()


class PcaGp:
    """Principal components of the displacement field, each regressed on the parameters
    with a Gaussian process.

    The training fields are reduced to ``n_components`` modes; one Gaussian process per
    mode (anisotropic RBF kernel plus a noise term) maps parameters to that mode's weight.
    """

    def __init__(self, n_components: int, random_state: int = 0):
        self.n_components = int(n_components)
        self.random_state = random_state

    def fit(self, params: np.ndarray, displacements: np.ndarray) -> PcaGp:
        from sklearn.decomposition import PCA
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

        n_runs = len(displacements)
        if self.n_components > n_runs - 1:
            raise ValueError(
                f"n_components={self.n_components} needs at least {self.n_components + 1} "
                f"training runs, got {n_runs}"
            )
        self._shape = displacements.shape[1:]
        self.pca_ = PCA(n_components=self.n_components, random_state=self.random_state)
        weights = self.pca_.fit_transform(displacements.reshape(n_runs, -1))

        self.gps_ = []
        for k in range(self.n_components):
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
                length_scale=np.ones(params.shape[1]), length_scale_bounds=(1e-2, 1e2)
            ) + WhiteKernel(1e-3, (1e-8, 1e1))
            gp = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                n_restarts_optimizer=2,
                random_state=self.random_state,
            )
            self.gps_.append(gp.fit(params, weights[:, k]))
        return self

    def predict(self, params: np.ndarray) -> np.ndarray:
        weights = np.column_stack([gp.predict(params) for gp in self.gps_])
        return self.pca_.inverse_transform(weights).reshape(len(params), *self._shape)

    @property
    def explained_variance_(self) -> float:
        """Fraction of the training fields' variance kept by the components."""
        return float(self.pca_.explained_variance_ratio_.sum())


def select_pca_gp(
    train_params: np.ndarray,
    train_displacements: np.ndarray,
    val_params: np.ndarray,
    val_displacements: np.ndarray,
    candidates=(5, 10, 20, 40),
) -> tuple[PcaGp, dict[int, float]]:
    """Fit one ``PcaGp`` per candidate number of components and keep the one with the
    lowest mean node error on the validation runs.

    Returns the chosen model and the validation error (mm) of every candidate tried.
    Candidates that need more training runs than are available are skipped.
    """
    usable = [c for c in candidates if c <= len(train_displacements) - 1]
    if not usable:
        raise ValueError(
            f"no candidate in {tuple(candidates)} fits {len(train_displacements)} training runs"
        )
    best, errors = None, {}
    for n_components in usable:
        model = PcaGp(n_components).fit(train_params, train_displacements)
        distance = np.linalg.norm(model.predict(val_params) - val_displacements, axis=-1)
        errors[n_components] = float(distance.mean())
        if best is None or errors[n_components] < errors[best.n_components]:
            best = model
    return best, errors
