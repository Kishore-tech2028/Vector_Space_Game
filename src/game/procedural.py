from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .math3d import vec3


@dataclass
class ChaosNebula:
    seed: int = 7
    point_count: int = 6000
    spread: float = 70.0
    points: np.ndarray = field(init=False)
    colors: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        anchors = np.array([
            vec3(-1.0, 0.2, 0.0),
            vec3(1.0, 0.1, 0.0),
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, 1.0),
        ], dtype=np.float64)
        p = vec3(0.0, 0.0, 0.0)
        points = []
        colors = []
        for _ in range(self.point_count):
            anchor = anchors[rng.integers(0, len(anchors))]
            p = 0.63 * p + 0.37 * anchor
            jitter = rng.normal(0.0, 0.06, size=3)
            sample = (p + jitter) * self.spread
            points.append(sample)
            c = np.clip(np.array([160, 90, 255]) + rng.integers(-35, 35, size=3), 0, 255)
            colors.append(c)
        self.points = np.asarray(points, dtype=np.float64)
        self.colors = np.asarray(colors, dtype=np.uint8)


@dataclass
class MilkyWayBand:
    seed: int = 31
    point_count: int = 3200
    radius: float = 120.0
    thickness: float = 7.5
    points: np.ndarray = field(init=False)
    colors: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        theta = rng.uniform(0.0, 2.0 * np.pi, size=self.point_count)
        ring = self.radius + rng.normal(0.0, 14.0, size=self.point_count)
        y = rng.normal(16.0, self.thickness, size=self.point_count)
        x = np.cos(theta) * ring
        z = np.sin(theta) * ring + 65.0

        self.points = np.stack([x, y, z], axis=1).astype(np.float64)

        warm_core = np.array([255, 214, 170], dtype=np.float64)
        cool_haze = np.array([170, 190, 255], dtype=np.float64)
        blend = rng.uniform(0.0, 1.0, size=self.point_count)[:, None]
        noise = rng.normal(0.0, 9.0, size=(self.point_count, 3))
        colors = warm_core * (1.0 - blend) + cool_haze * blend + noise
        self.colors = np.clip(colors, 0, 255).astype(np.uint8)
