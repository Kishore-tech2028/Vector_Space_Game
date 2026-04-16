from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .entities import Bot, Ship
from .math3d import euler_matrix, normalize, vec3


def null_space_direction(directions: list[np.ndarray]) -> np.ndarray:
    if not directions:
        return vec3(1.0, 0.0, 0.0)
    a = np.vstack([normalize(d) for d in directions if np.linalg.norm(d) > 1e-8])
    if a.size == 0:
        return vec3(1.0, 0.0, 0.0)
    _, _, vh = np.linalg.svd(a, full_matrices=True)
    candidate = vh[-1]
    if np.linalg.norm(candidate) < 1e-8:
        return vec3(1.0, 0.0, 0.0)
    return normalize(candidate)


@dataclass
class BotAI:
    speed: float = 7.0
    turn_rate: float = 1.0
    fire_cooldown: float = 1.35

    def step(self, bot: Bot, player: Ship, all_bots: list[Bot], dt: float) -> tuple[np.ndarray, bool]:
        to_player = player.position - bot.position
        dist = np.linalg.norm(to_player)
        if dist < 1e-8:
            return vec3(0.0, 0.0, 0.0), False

        threat_dirs: list[np.ndarray] = [to_player]
        for other in all_bots:
            if other is bot or not other.alive:
                continue
            away = other.position - bot.position
            if np.linalg.norm(away) < 8.0:
                threat_dirs.append(away)

        evade_dir = null_space_direction(threat_dirs)
        chase_dir = normalize(to_player)
        desired_move = normalize(0.75 * chase_dir + 0.25 * evade_dir)

        yaw_target = np.arctan2(desired_move[0], desired_move[2])
        pitch_target = -np.arcsin(np.clip(desired_move[1], -1.0, 1.0))

        yaw_err = yaw_target - bot.rotation[1]
        pitch_err = pitch_target - bot.rotation[0]
        yaw_err = (yaw_err + np.pi) % (2 * np.pi) - np.pi
        pitch_err = (pitch_err + np.pi) % (2 * np.pi) - np.pi

        bot.rotation[1] += np.clip(yaw_err, -self.turn_rate * dt, self.turn_rate * dt)
        bot.rotation[0] += np.clip(pitch_err, -self.turn_rate * dt, self.turn_rate * dt)

        facing = euler_matrix(bot.rotation[0], bot.rotation[1], bot.rotation[2])[:3, 2]
        bot.velocity = normalize(facing) * self.speed
        bot.position = bot.position + bot.velocity * dt

        alignment = float(np.dot(normalize(facing), chase_dir))
        should_fire = bool(dist < 36.0 and alignment > 0.965)
        return desired_move, should_fire
