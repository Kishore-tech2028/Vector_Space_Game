from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.linalg import lu, lu_factor, lu_solve


Vec3 = np.ndarray
Mat4 = np.ndarray


def vec3(x: float, y: float, z: float) -> Vec3:
    return np.array([x, y, z], dtype=np.float64)


def normalize(v: Vec3, eps: float = 1e-9) -> Vec3:
    n = np.linalg.norm(v)
    if n < eps:
        return v.copy()
    return v / n


def dot(a: Vec3, b: Vec3) -> float:
    return float(np.dot(a, b))


def cross(a: Vec3, b: Vec3) -> Vec3:
    return np.cross(a, b)


def translation_matrix(position: Vec3) -> Mat4:
    m = np.eye(4, dtype=np.float64)
    m[:3, 3] = position[:3]
    return m


def scaling_matrix(scale: Vec3) -> Mat4:
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = scale[0]
    m[1, 1] = scale[1]
    m[2, 2] = scale[2]
    return m


def rotation_x(angle: float) -> Mat4:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )


def rotation_y(angle: float) -> Mat4:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )


def rotation_z(angle: float) -> Mat4:
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float64,
    )


def euler_matrix(pitch: float, yaw: float, roll: float) -> Mat4:
    return rotation_y(yaw) @ rotation_x(pitch) @ rotation_z(roll)


def transform_points(points: np.ndarray, matrix: Mat4) -> np.ndarray:
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    hom = np.hstack([points, ones])
    transformed = hom @ matrix.T
    return transformed[:, :3]


def gram_schmidt(forward: Vec3, up: Vec3) -> tuple[Vec3, Vec3, Vec3]:
    f = normalize(forward)
    u = up - dot(up, f) * f
    u = normalize(u)
    r = normalize(cross(f, u))
    u = normalize(cross(r, f))
    return r, u, f


def look_at(position: Vec3, target: Vec3, world_up: Vec3) -> Mat4:
    forward = normalize(target - position)
    right = normalize(cross(forward, world_up))
    up = cross(right, forward)
    view = np.eye(4, dtype=np.float64)
    view[0, :3] = right
    view[1, :3] = up
    view[2, :3] = -forward
    view[0, 3] = -dot(right, position)
    view[1, 3] = -dot(up, position)
    view[2, 3] = dot(forward, position)
    return view


def view_matrix(position: Vec3, right: Vec3, up: Vec3, forward: Vec3) -> Mat4:
    view = np.eye(4, dtype=np.float64)
    view[0, :3] = right
    view[1, :3] = up
    view[2, :3] = -forward
    view[0, 3] = -dot(right, position)
    view[1, 3] = -dot(up, position)
    view[2, 3] = dot(forward, position)
    return view


def perspective(fov_degrees: float, aspect: float, near: float, far: float) -> Mat4:
    f = 1.0 / np.tan(np.deg2rad(fov_degrees) / 2.0)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def project_point(point: Vec3, view: Mat4, projection: Mat4, width: int, height: int) -> tuple[bool, np.ndarray, float]:
    hom = np.array([point[0], point[1], point[2], 1.0], dtype=np.float64)
    clip = projection @ (view @ hom)
    w = clip[3]
    if abs(w) < 1e-9:
        return False, np.zeros(2), float("inf")
    ndc = clip[:3] / w
    if np.any(np.abs(ndc[:2]) > 1.4) or ndc[2] < -1.0 or ndc[2] > 1.0:
        pass
    x = (ndc[0] + 1.0) * 0.5 * width
    y = (1.0 - ndc[1]) * 0.5 * height
    return True, np.array([x, y], dtype=np.float64), float(ndc[2])


def solve_lu(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lu, piv = lu_factor(a)
    return lu_solve((lu, piv), b)


def gaussian_elimination(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Matrix a must be square.")
    if b.ndim != 1 or b.shape[0] != a.shape[0]:
        raise ValueError("Vector b must match matrix dimensions.")

    n = a.shape[0]
    u = a.astype(np.float64).copy()
    y = b.astype(np.float64).copy()
    for k in range(n - 1):
        pivot = k + int(np.argmax(np.abs(u[k:, k])))
        if abs(u[pivot, k]) < 1e-12:
            raise np.linalg.LinAlgError("Singular matrix in Gaussian elimination.")
        if pivot != k:
            u[[k, pivot]] = u[[pivot, k]]
            y[[k, pivot]] = y[[pivot, k]]

        for i in range(k + 1, n):
            factor = u[i, k] / u[k, k]
            u[i, k:] -= factor * u[k, k:]
            y[i] -= factor * y[k]
    return u, y


def back_substitution(u: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = u.shape[0]
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        if abs(u[i, i]) < 1e-12:
            raise np.linalg.LinAlgError("Singular matrix in back substitution.")
        x[i] = (y[i] - np.dot(u[i, i + 1 :], x[i + 1 :])) / u[i, i]
    return x


def solve_gaussian(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    u, y = gaussian_elimination(a, b)
    return back_substitution(u, y)


def elimination_matrix(n: int, target_row: int, pivot_row: int, factor: float) -> np.ndarray:
    e = np.eye(n, dtype=np.float64)
    e[target_row, pivot_row] = -factor
    return e


def lu_decomposition_with_pivoting(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Matrix must be square.")
    p, l, u = lu(a.astype(np.float64), permute_l=False)
    return p, l, u


def matrix_inverse_gauss_jordan(a: np.ndarray) -> np.ndarray:
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("Matrix must be square.")
    n = a.shape[0]
    aug = np.hstack([a.astype(np.float64), np.eye(n, dtype=np.float64)])

    row = 0
    for col in range(n):
        pivot = row + int(np.argmax(np.abs(aug[row:, col])))
        if abs(aug[pivot, col]) < 1e-12:
            continue
        if pivot != row:
            aug[[row, pivot]] = aug[[pivot, row]]

        aug[row] /= aug[row, col]
        for r in range(n):
            if r == row:
                continue
            aug[r] -= aug[r, col] * aug[row]
        row += 1
        if row == n:
            break

    left = aug[:, :n]
    if not np.allclose(left, np.eye(n), atol=1e-8):
        raise np.linalg.LinAlgError("Matrix is singular and has no inverse.")
    return aug[:, n:]


def rref(matrix: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, list[int]]:
    m = matrix.astype(np.float64).copy()
    rows, cols = m.shape
    pivot_cols: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        pivot = r + int(np.argmax(np.abs(m[r:, c])))
        if abs(m[pivot, c]) < tol:
            continue
        if pivot != r:
            m[[r, pivot]] = m[[pivot, r]]

        m[r] = m[r] / m[r, c]
        for rr in range(rows):
            if rr != r:
                m[rr] -= m[rr, c] * m[r]

        m[np.abs(m) < tol] = 0.0
        pivot_cols.append(c)
        r += 1
    return m, pivot_cols


def fundamental_subspaces(a: np.ndarray, tol: float = 1e-10) -> dict[str, np.ndarray]:
    u, s, vh = np.linalg.svd(a.astype(np.float64), full_matrices=True)
    rank = int(np.sum(s > tol))
    row_space = vh[:rank, :]
    null_space = vh[rank:, :]
    col_space = u[:, :rank]
    left_null_space = u[:, rank:]
    return {
        "row_space_basis": row_space,
        "null_space_basis": null_space,
        "column_space_basis": col_space,
        "left_null_space_basis": left_null_space,
    }


def rank_nullity(a: np.ndarray, tol: float = 1e-10) -> tuple[int, int]:
    rank = int(np.linalg.matrix_rank(a, tol=tol))
    nullity = int(a.shape[1] - rank)
    return rank, nullity


def least_squares_projection(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, _, _, _ = np.linalg.lstsq(a.astype(np.float64), b.astype(np.float64), rcond=None)
    projection = a @ x
    return x, projection


def is_positive_definite(matrix: np.ndarray) -> bool:
    if matrix.shape[0] != matrix.shape[1]:
        return False
    try:
        np.linalg.cholesky(matrix)
        return True
    except np.linalg.LinAlgError:
        return False


def svd_compress(matrix: np.ndarray, rank: int) -> np.ndarray:
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    r = max(1, min(rank, len(s)))
    return (u[:, :r] * s[:r]) @ vh[:r, :]


def pca_components(samples: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = samples - samples.mean(axis=0, keepdims=True)
    u, s, vh = np.linalg.svd(centered, full_matrices=False)
    components = vh[:n_components]
    transformed = centered @ components.T
    return transformed, components, samples.mean(axis=0)


def colley_ranking(teams: list[str], results: list[tuple[int, int]]) -> list[tuple[str, float]]:
    n = len(teams)
    c = np.zeros((n, n), dtype=np.float64)
    b = np.ones(n, dtype=np.float64)
    np.fill_diagonal(c, 2.0)

    wins = np.zeros(n, dtype=np.float64)
    losses = np.zeros(n, dtype=np.float64)

    for winner, loser in results:
        wins[winner] += 1
        losses[loser] += 1
        c[winner, loser] -= 1
        c[loser, winner] -= 1
        c[winner, winner] += 1
        c[loser, loser] += 1

    b += 0.5 * (wins - losses)
    rankings = np.linalg.solve(c, b)
    ordered = sorted(zip(teams, rankings), key=lambda item: item[1], reverse=True)
    return ordered
