from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .math3d import is_positive_definite, solve_lu


@dataclass
class SpringSystem:
    stiffness: np.ndarray
    forces: np.ndarray

    def equilibrium(self) -> np.ndarray:
        if not is_positive_definite(self.stiffness):
            raise ValueError("Stiffness matrix must be positive definite for a stable solution.")
        return solve_lu(self.stiffness, self.forces)


@dataclass
class StabilityAnalyzer:
    matrix: np.ndarray

    def eigenvalues(self) -> np.ndarray:
        return np.linalg.eigvals(self.matrix)

    def is_stable(self) -> bool:
        values = self.eigenvalues()
        return bool(np.all(np.real(values) < 0))
