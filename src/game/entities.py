from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cpp_backend import load_cpp_engine
from .math3d import Mat4, Vec3, euler_matrix, normalize, scaling_matrix, transform_points, translation_matrix, vec3


CPP_ENGINE = load_cpp_engine()


@dataclass
class Mesh:
    vertices: np.ndarray
    edges: list[tuple[int, int]]
    faces: list[tuple[int, int, int]]
    color: tuple[int, int, int]


@dataclass
class Entity:
    position: Vec3 = field(default_factory=lambda: vec3(0.0, 0.0, 0.0))
    rotation: Vec3 = field(default_factory=lambda: vec3(0.0, 0.0, 0.0))
    scale: Vec3 = field(default_factory=lambda: vec3(1.0, 1.0, 1.0))
    mesh: Mesh | None = None

    def model_matrix(self) -> Mat4:
        return translation_matrix(self.position) @ euler_matrix(self.rotation[0], self.rotation[1], self.rotation[2]) @ scaling_matrix(self.scale)

    def transformed_vertices(self) -> np.ndarray:
        if self.mesh is None:
            return np.zeros((0, 3), dtype=np.float64)
        return transform_points(self.mesh.vertices, self.model_matrix())


class Ship(Entity):
    def __init__(self) -> None:
        vertices = np.array(
            [
                [0.0, 0.12, 2.25],
                [0.0, 0.42, 1.05],
                [-1.2, -0.03, 0.22],
                [1.2, -0.03, 0.22],
                [-0.56, -0.32, 0.64],
                [0.56, -0.32, 0.64],
                [-1.35, -0.16, -1.25],
                [1.35, -0.16, -1.25],
                [-0.45, -0.37, -1.7],
                [0.45, -0.37, -1.7],
                [0.0, 0.22, -1.85],
                [0.0, -0.55, -0.62],
            ],
            dtype=np.float64,
        )
        edges = [
            (0, 1), (0, 2), (0, 3),
            (2, 6), (3, 7),
            (6, 8), (7, 9),
            (8, 10), (9, 10),
            (4, 5), (4, 11), (5, 11),
        ]
        faces = [
            (0, 2, 1), (0, 1, 3),
            (0, 4, 2), (0, 3, 5),
            (0, 5, 4),
            (2, 4, 6), (3, 7, 5),
            (4, 8, 6), (5, 7, 9),
            (4, 5, 11),
            (6, 8, 10), (7, 10, 9),
            (6, 10, 7),
            (2, 6, 7), (2, 7, 3),
            (8, 9, 10),
        ]
        super().__init__(position=vec3(0.0, 0.0, 0.0), mesh=Mesh(vertices, edges, faces, (80, 220, 255)))
        self.velocity = vec3(0.0, 0.0, 0.0)
        self.thrust = 0.0
        self.max_speed = 22.0

    def reset(self) -> None:
        self.position[:] = 0.0
        self.rotation[:] = 0.0
        self.velocity[:] = 0.0

    @property
    def forward(self) -> Vec3:
        rot = euler_matrix(self.rotation[0], self.rotation[1], self.rotation[2])
        return rot[:3, 2]

    @property
    def right(self) -> Vec3:
        rot = euler_matrix(self.rotation[0], self.rotation[1], self.rotation[2])
        return rot[:3, 0]

    @property
    def up(self) -> Vec3:
        rot = euler_matrix(self.rotation[0], self.rotation[1], self.rotation[2])
        return rot[:3, 1]

    def update(self, dt: float, input_state: dict[str, bool]) -> None:
        pitch_speed = 1.4
        yaw_speed = 1.8
        roll_speed = 1.8
        accel = 18.0
        drag = 0.6
        if CPP_ENGINE is not None:
            position, rotation, velocity, _, _ = CPP_ENGINE.update_ship(
                self.position,
                self.rotation,
                self.velocity,
                input_state.get("thrust_forward", False),
                input_state.get("thrust_back", False),
                input_state.get("yaw_left", False),
                input_state.get("yaw_right", False),
                input_state.get("pitch_up", False),
                input_state.get("pitch_down", False),
                input_state.get("roll_left", False),
                input_state.get("roll_right", False),
                input_state.get("boost", False),
                dt,
                self.max_speed,
                accel,
                drag,
                pitch_speed,
                yaw_speed,
                roll_speed,
                2.0,
            )
            self.position = np.asarray(position, dtype=np.float64)
            self.rotation = np.asarray(rotation, dtype=np.float64)
            self.velocity = np.asarray(velocity, dtype=np.float64)
            return

        boost = 2.0 if input_state.get("boost", False) else 1.0

        if input_state.get("pitch_up", False):
            self.rotation[0] -= pitch_speed * dt
        if input_state.get("pitch_down", False):
            self.rotation[0] += pitch_speed * dt
        if input_state.get("yaw_left", False):
            self.rotation[1] += yaw_speed * dt
        if input_state.get("yaw_right", False):
            self.rotation[1] -= yaw_speed * dt
        if input_state.get("roll_left", False):
            self.rotation[2] += roll_speed * dt
        if input_state.get("roll_right", False):
            self.rotation[2] -= roll_speed * dt

        thrust_axis = 0.0
        if input_state.get("thrust_forward", False):
            thrust_axis += 1.0
        if input_state.get("thrust_back", False):
            thrust_axis -= 1.0

        self.velocity += self.forward * (thrust_axis * accel * dt * boost)
        speed = np.linalg.norm(self.velocity)
        if speed > self.max_speed * boost:
            self.velocity *= (self.max_speed * boost) / speed

        self.position += self.velocity * dt
        self.velocity *= max(0.0, 1.0 - drag * dt)


class Planet(Entity):
    def __init__(self, radius: float = 4.0, rings: int = 26, segments: int = 40, roughness: float = 0.05) -> None:
        vertices: list[list[float]] = []
        edges: list[tuple[int, int]] = []
        faces: list[tuple[int, int, int]] = []
        for i in range(rings + 1):
            phi = np.pi * i / rings
            for j in range(segments):
                theta = 2 * np.pi * j / segments
                ripple = 1.0 + roughness * (
                    0.45 * np.sin(3.0 * phi + 2.0 * theta)
                    + 0.35 * np.cos(5.0 * phi - theta)
                    + 0.2 * np.sin(7.0 * theta)
                )
                local_radius = radius * ripple
                x = local_radius * np.sin(phi) * np.cos(theta)
                y = local_radius * np.cos(phi)
                z = local_radius * np.sin(phi) * np.sin(theta)
                vertices.append([x, y, z])
        for i in range(rings + 1):
            for j in range(segments):
                idx = i * segments + j
                if j + 1 < segments:
                    edges.append((idx, idx + 1))
                else:
                    edges.append((idx, i * segments))
                if i < rings:
                    edges.append((idx, idx + segments))
                    next_j = (j + 1) % segments
                    a = idx
                    b = i * segments + next_j
                    c = idx + segments
                    d = (i + 1) * segments + next_j
                    faces.append((a, c, b))
                    faces.append((b, c, d))
        super().__init__(position=vec3(12.0, -1.0, 24.0), mesh=Mesh(np.array(vertices, dtype=np.float64), edges, faces, (90, 120, 255)))
        self.scale[:] = 1.0


class BlackHole(Planet):
    def __init__(self, position: Vec3, radius: float = 5.2) -> None:
        super().__init__(radius=radius, rings=36, segments=56, roughness=0.01)
        self.position = position.copy()
        self.scale[:] = 1.0


class Comet(Entity):
    def __init__(self, position: Vec3, velocity: Vec3) -> None:
        vertices = np.array(
            [
                [0.0, 0.0, 1.2],
                [-0.35, 0.22, -0.5],
                [0.35, 0.22, -0.5],
                [0.0, -0.35, -0.6],
            ],
            dtype=np.float64,
        )
        edges = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        faces = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]
        super().__init__(position=position.copy(), mesh=Mesh(vertices, edges, faces, (210, 235, 255)))
        self.velocity = velocity.copy()
        self.radius = 0.55

    @property
    def forward(self) -> Vec3:
        direction = normalize(self.velocity)
        if np.linalg.norm(direction) < 1e-8:
            return vec3(0.0, 0.0, 1.0)
        return direction

    def update(self, dt: float) -> None:
        self.position = self.position + self.velocity * dt


class Meteoroid(Entity):
    def __init__(self, position: Vec3, velocity: Vec3, scale_factor: float = 1.0) -> None:
        vertices = np.array(
            [
                [0.0, 0.55, 0.35],
                [0.68, 0.12, 0.15],
                [0.34, -0.48, 0.5],
                [-0.62, -0.33, 0.18],
                [-0.56, 0.26, -0.3],
                [0.22, 0.42, -0.54],
                [0.52, -0.2, -0.38],
                [-0.18, -0.6, -0.52],
            ],
            dtype=np.float64,
        )
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (0, 4), (1, 5), (2, 6), (3, 7),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (4, 6), (5, 7),
        ]
        faces = [
            (0, 1, 2), (0, 2, 3),
            (0, 4, 1), (1, 5, 2),
            (2, 6, 3), (3, 7, 0),
            (4, 5, 6), (4, 6, 7),
            (1, 4, 5), (2, 5, 6),
            (3, 6, 7), (0, 7, 4),
        ]
        super().__init__(position=position.copy(), mesh=Mesh(vertices, edges, faces, (170, 155, 140)))
        self.velocity = velocity.copy()
        self.scale[:] = np.array([scale_factor, scale_factor, scale_factor], dtype=np.float64)
        self.radius = 0.72 * scale_factor
        self.spin = vec3(
            float(np.random.uniform(-0.9, 0.9)),
            float(np.random.uniform(-0.9, 0.9)),
            float(np.random.uniform(-0.9, 0.9)),
        )

    def update(self, dt: float) -> None:
        self.position = self.position + self.velocity * dt
        self.rotation = self.rotation + self.spin * dt


class Bot(Entity):
    def __init__(self, position: Vec3) -> None:
        vertices = np.array(
            [
                [0.0, 0.12, 1.38],
                [-0.78, 0.22, 0.0],
                [0.78, 0.22, 0.0],
                [0.0, 0.68, -0.06],
                [0.0, -0.58, -0.22],
                [-0.72, -0.06, -0.96],
                [0.72, -0.06, -0.96],
                [0.0, 0.08, -1.22],
            ],
            dtype=np.float64,
        )
        edges = [(0, 1), (0, 2), (0, 3), (1, 5), (2, 6), (5, 7), (6, 7), (3, 7), (4, 5), (4, 6)]
        faces = [
            (0, 1, 3), (0, 3, 2),
            (0, 2, 4), (0, 4, 1),
            (1, 4, 5), (2, 6, 4),
            (1, 5, 3), (2, 3, 6),
            (3, 5, 7), (3, 7, 6),
            (4, 6, 7), (4, 7, 5),
        ]
        super().__init__(position=position.copy(), mesh=Mesh(vertices, edges, faces, (255, 130, 90)))
        self.velocity = vec3(0.0, 0.0, 0.0)
        self.radius = 0.9
        self.alive = True

    @property
    def forward(self) -> Vec3:
        rot = euler_matrix(self.rotation[0], self.rotation[1], self.rotation[2])
        return rot[:3, 2]


@dataclass
class Projectile:
    position: Vec3
    velocity: Vec3
    ttl: float = 3.0
    owner: str = "player"
    radius: float = 0.25

    def update(self, dt: float) -> None:
        self.position = self.position + self.velocity * dt
        self.ttl -= dt

    @property
    def alive(self) -> bool:
        return self.ttl > 0.0
