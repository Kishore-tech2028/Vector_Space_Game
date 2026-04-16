from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pygame

from .camera import Camera
from .cpp_backend import load_cpp_engine
from .entities import Entity
from .math3d import project_point


CPP_ENGINE = load_cpp_engine()


@dataclass
class Renderer:
    screen: pygame.Surface
    supports_overlay: bool = True
    is_opengl: bool = False

    def begin_frame(self, camera: Camera, background: tuple[int, int, int]) -> None:
        # Software renderer clears in Game.draw_space_background.
        return

    def end_frame(self) -> None:
        pygame.display.flip()

    def draw_hud(
        self,
        font: pygame.font.Font,
        small_font: pygame.font.Font,
        lines: list[str],
        small_lines: list[str],
        color: tuple[int, int, int],
        small_color: tuple[int, int, int],
    ) -> None:
        x = 18
        y = 16
        line_step = max(24, font.get_height() + 4)
        for i, line in enumerate(lines):
            self.screen.blit(font.render(line, True, color), (x, y + i * line_step))
        small_start_y = y + len(lines) * line_step + 10
        small_step = max(18, small_font.get_height() + 2)
        for i, line in enumerate(small_lines):
            self.screen.blit(small_font.render(line, True, small_color), (x, small_start_y + i * small_step))

    @staticmethod
    def _shade_color(color: tuple[int, int, int], intensity: float) -> tuple[int, int, int]:
        r = max(0, min(255, int(color[0] * intensity)))
        g = max(0, min(255, int(color[1] * intensity)))
        b = max(0, min(255, int(color[2] * intensity)))
        return (r, g, b)

    def _project_batch(
        self,
        points: np.ndarray,
        camera: Camera,
        width: int,
        height: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        view = camera.view()
        projection = camera.projection(width / height)
        if CPP_ENGINE is not None and points.size > 0:
            visible, screen_points, depths = CPP_ENGINE.project_points(points, view, projection, width, height)
            return (
                np.asarray(visible, dtype=bool),
                np.asarray(screen_points, dtype=np.float64),
                np.asarray(depths, dtype=np.float64),
            )

        visible = np.zeros(points.shape[0], dtype=bool)
        screen_points = np.zeros((points.shape[0], 2), dtype=np.float64)
        depths = np.zeros(points.shape[0], dtype=np.float64)
        for i, point in enumerate(points):
            is_visible, sp, z = project_point(point, view, projection, width, height)
            visible[i] = is_visible
            screen_points[i] = sp
            depths[i] = z
        return visible, screen_points, depths

    def _project_points_styled(
        self,
        points: np.ndarray,
        camera: Camera,
        width: int,
        height: int,
        min_radius: float,
        max_radius: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        view = camera.view()
        projection = camera.projection(width / height)
        if CPP_ENGINE is not None and points.size > 0 and hasattr(CPP_ENGINE, "project_points_styled"):
            visible, screen_points, _, intensity, radius = CPP_ENGINE.project_points_styled(
                points,
                view,
                projection,
                width,
                height,
                min_radius,
                max_radius,
            )
            return (
                np.asarray(visible, dtype=bool),
                np.asarray(screen_points, dtype=np.float64),
                np.asarray(intensity, dtype=np.float64),
                np.asarray(radius, dtype=np.float64),
            )

        visible, screen_points, depths = self._project_batch(points, camera, width, height)
        closeness = np.clip(1.0 - ((depths + 1.0) * 0.5), 0.0, 1.0)
        intensity = 0.35 + 0.65 * closeness
        radius = min_radius + (max_radius - min_radius) * closeness
        return visible, screen_points, intensity, radius

    def draw_wireframe(self, entity: Entity, camera: Camera, color: tuple[int, int, int]) -> None:
        if entity.mesh is None:
            return
        width, height = self.screen.get_size()
        vertices = entity.transformed_vertices()

        if CPP_ENGINE is not None and vertices.size > 0 and hasattr(CPP_ENGINE, "project_edges_styled"):
            edges = np.asarray(entity.mesh.edges, dtype=np.int32)
            visible, lines, intensity, thickness = CPP_ENGINE.project_edges_styled(
                vertices,
                edges,
                camera.view(),
                camera.projection(width / height),
                width,
                height,
                1.0,
            )
            visible = np.asarray(visible, dtype=bool)
            lines = np.asarray(lines, dtype=np.float64)
            intensity = np.asarray(intensity, dtype=np.float64)
            thickness = np.asarray(thickness, dtype=np.int32)

            for i in range(lines.shape[0]):
                if not visible[i]:
                    continue
                p1 = (int(lines[i, 0]), int(lines[i, 1]))
                p2 = (int(lines[i, 2]), int(lines[i, 3]))
                shade = self._shade_color(color, float(intensity[i]))
                pygame.draw.aaline(self.screen, shade, p1, p2)
                if thickness[i] > 1:
                    pygame.draw.line(self.screen, shade, p1, p2, int(thickness[i]))
            return

        visible, screen_points, depths = self._project_batch(vertices, camera, width, height)
        for start, end in entity.mesh.edges:
            vis_a, pa, za = visible[start], screen_points[start], depths[start]
            vis_b, pb, zb = visible[end], screen_points[end], depths[end]
            if vis_a and vis_b:
                depth = max(0.15, min(1.0, 1.0 - ((za + zb) * 0.5 + 1.0) * 0.25))
                shade = tuple(max(0, min(255, int(c * depth))) for c in color)
                pygame.draw.line(self.screen, shade, pa, pb, 2)

    def draw_solid(self, entity: Entity, camera: Camera, color: tuple[int, int, int]) -> None:
        if entity.mesh is None or not entity.mesh.faces:
            return
        width, height = self.screen.get_size()
        vertices = entity.transformed_vertices()
        view = camera.view()
        projection = camera.projection(width / height)

        if CPP_ENGINE is not None and vertices.size > 0 and hasattr(CPP_ENGINE, "project_triangles_styled"):
            faces = np.asarray(entity.mesh.faces, dtype=np.int32)
            visible, tris, depths, intensity = CPP_ENGINE.project_triangles_styled(
                vertices,
                faces,
                view,
                projection,
                width,
                height,
            )
            vis = np.asarray(visible, dtype=bool)
            tri_data = np.asarray(tris, dtype=np.float64)
            dep = np.asarray(depths, dtype=np.float64)
            light = np.asarray(intensity, dtype=np.float64)

            order = np.argsort(dep)[::-1]
            for idx in order:
                if not vis[idx]:
                    continue
                shade = self._shade_color(color, float(max(0.12, min(1.25, light[idx]))))
                tri = [
                    (int(tri_data[idx, 0]), int(tri_data[idx, 1])),
                    (int(tri_data[idx, 2]), int(tri_data[idx, 3])),
                    (int(tri_data[idx, 4]), int(tri_data[idx, 5])),
                ]
                pygame.draw.polygon(self.screen, shade, tri)
            return

        # Python fallback for solid rendering.
        visible, screen_points, _ = self._project_batch(vertices, camera, width, height)
        view_dir = camera.forward / max(np.linalg.norm(camera.forward), 1e-9)
        light_dir = np.array([0.2, 0.7, 1.0], dtype=np.float64)
        light_dir /= max(np.linalg.norm(light_dir), 1e-9)

        triangles: list[tuple[float, tuple[int, int, int], list[tuple[int, int]]]] = []
        for a, b, c in entity.mesh.faces:
            if not (visible[a] and visible[b] and visible[c]):
                continue
            va = vertices[a]
            vb = vertices[b]
            vc = vertices[c]

            normal = np.cross(vb - va, vc - va)
            nrm = np.linalg.norm(normal)
            if nrm < 1e-9:
                continue
            normal /= nrm
            if np.dot(normal, view_dir) >= 0.0:
                continue

            diffuse = max(0.0, float(np.dot(normal, light_dir)))
            depth = float((va[2] + vb[2] + vc[2]) / 3.0)
            intensity = 0.22 + 0.68 * diffuse
            shade = self._shade_color(color, intensity)
            tri = [
                (int(screen_points[a, 0]), int(screen_points[a, 1])),
                (int(screen_points[b, 0]), int(screen_points[b, 1])),
                (int(screen_points[c, 0]), int(screen_points[c, 1])),
            ]
            triangles.append((depth, shade, tri))

        triangles.sort(key=lambda item: item[0], reverse=True)
        for _, shade, tri in triangles:
            pygame.draw.polygon(self.screen, shade, tri)

    def draw_points(self, points: np.ndarray, colors: np.ndarray, camera: Camera, size: int = 2) -> None:
        width, height = self.screen.get_size()
        visible, screen_points, intensity, radius = self._project_points_styled(
            points,
            camera,
            width,
            height,
            max(1.0, float(size)),
            max(2.0, float(size) * 2.8),
        )
        for i, color in enumerate(colors):
            if visible[i]:
                base_color = (int(color[0]), int(color[1]), int(color[2]))
                shade = self._shade_color(base_color, float(intensity[i]))
                center = (int(screen_points[i, 0]), int(screen_points[i, 1]))
                point_radius = max(1, int(round(radius[i])))
                pygame.draw.circle(self.screen, shade, center, point_radius)

    def draw_world_points(
        self,
        points: list[np.ndarray],
        camera: Camera,
        color: tuple[int, int, int],
        size: int = 3,
    ) -> None:
        width, height = self.screen.get_size()
        if not points:
            return
        arr = np.asarray(points, dtype=np.float64)
        visible, screen_points, intensity, radius = self._project_points_styled(
            arr,
            camera,
            width,
            height,
            max(1.0, float(size)),
            max(2.0, float(size) * 2.2),
        )
        for i in range(arr.shape[0]):
            if visible[i]:
                shade = self._shade_color(color, float(intensity[i]))
                point_radius = max(1, int(round(radius[i])))
                center = (int(screen_points[i, 0]), int(screen_points[i, 1]))
                pygame.draw.circle(self.screen, shade, center, point_radius)
