from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cpp_backend import load_cpp_engine
from .math3d import Mat4, Vec3, gram_schmidt, perspective, vec3, view_matrix


CPP_ENGINE = load_cpp_engine()


@dataclass
class Camera:
    position: Vec3 = field(default_factory=lambda: vec3(0.0, 1.8, -8.0))
    forward: Vec3 = field(default_factory=lambda: vec3(0.0, 0.0, 1.0))
    up: Vec3 = field(default_factory=lambda: vec3(0.0, 1.0, 0.0))
    right: Vec3 = field(default_factory=lambda: vec3(1.0, 0.0, 0.0))
    fov: float = 70.0
    near: float = 0.1
    far: float = 200.0

    def follow(self, target_position: Vec3, target_forward: Vec3, target_up: Vec3) -> None:
        if CPP_ENGINE is not None:
            position, forward, up, right = CPP_ENGINE.camera_follow(
                target_position,
                target_forward,
                target_up,
                10.0,
                3.0,
            )
            self.position = np.asarray(position, dtype=np.float64)
            self.forward = np.asarray(forward, dtype=np.float64)
            self.up = np.asarray(up, dtype=np.float64)
            self.right = np.asarray(right, dtype=np.float64)
            return

        self.forward = target_forward.copy()
        self.up = target_up.copy()
        self.right, self.up, self.forward = gram_schmidt(self.forward, self.up)
        self.position = target_position - self.forward * 10.0 + self.up * 3.0

    def orbit(self, target_position: Vec3, angle: float) -> None:
        offset = np.array([np.sin(angle) * 10.0, 3.0, -np.cos(angle) * 10.0], dtype=np.float64)
        self.position = target_position + offset
        self.forward = target_position - self.position
        self.right, self.up, self.forward = gram_schmidt(self.forward, vec3(0.0, 1.0, 0.0))

    def view(self) -> Mat4:
        self.right, self.up, self.forward = gram_schmidt(self.forward, self.up)
        return view_matrix(self.position, self.right, self.up, self.forward)

    def projection(self, aspect: float) -> Mat4:
        return perspective(self.fov, aspect, self.near, self.far)
