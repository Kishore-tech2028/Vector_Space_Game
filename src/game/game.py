from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pygame

from .ai import BotAI
from .camera import Camera
from .config import (
    BACKGROUND,
    BLACK_HOLE_VFX_POINTS,
    BLACK_HOLE_COLOR,
    BLACK_HOLE_POSITION,
    BLACK_HOLE_PULL,
    BLACK_HOLE_RADIUS,
    COMET_COUNT,
    DISPLAY_USE_DOUBLEBUF,
    DISPLAY_USE_HWSURFACE,
    DISPLAY_USE_SCALED,
    DISPLAY_VSYNC,
    DRAW_BOT_WIREFRAME,
    DRAW_ENV_WIREFRAME,
    EXTRA_PLANET_COUNT,
    FPS,
    HEIGHT,
    HUD,
    MAX_TRAIL_PARTICLES,
    MAX_BOT_PROJECTILES,
    MAX_BOTS,
    METEOROID_COLOR,
    METEOROID_COUNT,
    MILKY_WAY_POINT_STRIDE,
    MILKY_WAY_POINT_COUNT,
    NEBULA_POINT_STRIDE,
    NEBULA_COLOR,
    PLANET_COLOR,
    PLAYER_MAX_HP,
    RESPAWN_DELAY,
    SHIP_COLOR,
    SHOW_PERFORMANCE_OVERLAY,
    STAR_POINT_COUNT,
    STAR_COLOR,
    STARTING_BOTS,
    TITLE,
    WAVE_DELAY,
    WIDTH,
)
from .entities import BlackHole, Bot, Comet, Meteoroid, Planet, Projectile, Ship
from .leaderboard import PilotLeaderboard
from .physics import StabilityAnalyzer, SpringSystem
from .procedural import ChaosNebula, MilkyWayBand
from .renderer import Renderer


@dataclass
class Game:
    screen: pygame.Surface | None = field(init=False, default=None)
    clock: pygame.time.Clock | None = field(init=False, default=None)
    running: bool = field(init=False, default=False)
    ship: Ship = field(init=False)
    camera: Camera = field(init=False)
    planet: Planet = field(init=False)
    extra_planets: list[Planet] = field(init=False, default_factory=list)
    extra_planet_colors: list[tuple[int, int, int]] = field(init=False, default_factory=list)
    black_hole: BlackHole = field(init=False)
    comets: list[Comet] = field(init=False, default_factory=list)
    meteoroids: list[Meteoroid] = field(init=False, default_factory=list)
    nebula: ChaosNebula = field(init=False)
    milky_way_points: np.ndarray = field(init=False)
    milky_way_colors: np.ndarray = field(init=False)
    leaderboard: PilotLeaderboard = field(init=False)
    renderer: Renderer | None = field(init=False, default=None)
    font: pygame.font.Font | None = field(init=False, default=None)
    small_font: pygame.font.Font | None = field(init=False, default=None)
    t: float = field(init=False, default=0.0)
    bots: list[Bot] = field(init=False, default_factory=list)
    bot_ai: BotAI = field(init=False, default_factory=BotAI)
    projectiles: list[Projectile] = field(init=False, default_factory=list)
    player_fire_timer: float = field(init=False, default=0.0)
    bot_fire_timers: list[float] = field(init=False, default_factory=list)
    player_hp: int = field(init=False, default=PLAYER_MAX_HP)
    bot_kills: int = field(init=False, default=0)
    total_kills: int = field(init=False, default=0)
    best_kills: int = field(init=False, default=0)
    wave_index: int = field(init=False, default=1)
    respawn_timer: float = field(init=False, default=0.0)
    wave_timer: float = field(init=False, default=0.0)
    trail_particles: list[dict[str, np.ndarray | float]] = field(init=False, default_factory=list)
    star_phases: np.ndarray = field(init=False)
    shake_timer: float = field(init=False, default=0.0)
    shake_strength: float = field(init=False, default=0.0)
    meteor_hit_cooldown: float = field(init=False, default=0.0)
    env_rng: np.random.Generator = field(init=False)
    fx_rng: np.random.Generator = field(init=False)
    background_surface: pygame.Surface | None = field(init=False, default=None)
    star_points: np.ndarray = field(init=False)
    star_base_colors: np.ndarray = field(init=False)
    frame_ms_history: deque[float] = field(init=False)
    smoothed_fps: float = field(init=False, default=0.0)
    last_dt: float = field(init=False, default=1.0 / 60.0)

    def __post_init__(self) -> None:
        pygame.init()
        pygame.display.set_caption(TITLE)
        flags = 0
        if DISPLAY_USE_SCALED:
            flags |= pygame.SCALED
        if DISPLAY_USE_DOUBLEBUF:
            flags |= pygame.DOUBLEBUF
        if DISPLAY_USE_HWSURFACE:
            flags |= pygame.HWSURFACE

        try:
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT), flags=flags, vsync=1 if DISPLAY_VSYNC else 0)
        except TypeError:
            # Fallback for environments where vsync kwarg is unavailable.
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT), flags=flags)
        self.clock = pygame.time.Clock()
        self.renderer = Renderer(self.screen)
        self.font = pygame.font.SysFont("arial", 22)
        self.small_font = pygame.font.SysFont("arial", 18)
        self.running = True
        self.ship = Ship()
        self.camera = Camera()
        self.planet = Planet()
        self.nebula = ChaosNebula()
        self.black_hole = BlackHole(np.array(BLACK_HOLE_POSITION, dtype=np.float64), radius=BLACK_HOLE_RADIUS)
        self.env_rng = np.random.default_rng(101)
        self.fx_rng = np.random.default_rng(1337)
        self._init_environment()
        milky_way = MilkyWayBand(point_count=MILKY_WAY_POINT_COUNT)
        self.milky_way_points = milky_way.points
        self.milky_way_colors = milky_way.colors
        self.leaderboard = PilotLeaderboard()
        self._physics_demo = SpringSystem(
            stiffness=np.array([[6.0, -2.0], [-2.0, 5.0]], dtype=np.float64),
            forces=np.array([4.0, 3.0], dtype=np.float64),
        )
        self._stability_demo = StabilityAnalyzer(np.array([[-0.6, -1.0], [1.2, -0.4]], dtype=np.float64))
        self._ranking_cache = self.leaderboard.rankings()
        star_count = min(STAR_POINT_COUNT, self.nebula.points.shape[0])
        self.star_phases = np.random.default_rng(7).uniform(0.0, 2.0 * np.pi, size=star_count)
        self.star_points = self.nebula.points[:star_count] * 0.55 + np.array([0.0, 18.0, 42.0], dtype=np.float64)
        self.star_base_colors = np.full((star_count, 3), STAR_COLOR, dtype=np.float64)
        self.background_surface = self._build_background_surface()
        self.frame_ms_history = deque(maxlen=120)
        self.spawn_bots(STARTING_BOTS)

    def update_linear_algebra_metrics(self) -> None:
        speed = float(np.linalg.norm(self.ship.velocity))
        alive_bots = sum(1 for bot in self.bots if bot.alive)
        hp_ratio = self.player_hp / max(1, PLAYER_MAX_HP)
        wave_load = min(6.0, float(self.wave_index))

        # Keep stiffness symmetric positive-definite while still responding to gameplay.
        a = 5.4 + 0.09 * speed + 0.08 * alive_bots
        d = 4.4 + 0.12 * wave_load + 0.16 * (1.0 - hp_ratio)
        coupling = -1.1 + 0.35 * np.sin(self.t * 0.8 + speed * 0.04)
        self._physics_demo.stiffness = np.array([[a, coupling], [coupling, d]], dtype=np.float64)

        pressure = 0.4 * alive_bots + 0.16 * wave_load + 0.06 * speed
        assist = 0.8 * hp_ratio + 0.35 * np.cos(self.t * 0.6)
        self._physics_demo.forces = np.array([3.2 + pressure, 2.4 + assist], dtype=np.float64)

        damping_x = -0.34 - 0.014 * alive_bots - 0.004 * speed
        damping_y = -0.30 - 0.010 * wave_load - 0.02 * (1.0 - hp_ratio)
        cross_xy = -0.88 - 0.16 * np.sin(self.t * 1.1)
        cross_yx = 1.02 + 0.22 * np.cos(self.t * 0.9 + 0.2 * wave_load)
        self._stability_demo.matrix = np.array(
            [[damping_x, cross_xy], [cross_yx, damping_y]],
            dtype=np.float64,
        )

    def _is_entity_draw_candidate(self, position: np.ndarray, max_distance_sq: float = 85_000.0) -> bool:
        to_entity = position - self.camera.position
        depth = float(np.dot(to_entity, self.camera.forward))
        if depth < -8.0 or depth > 250.0:
            return False
        if float(np.dot(to_entity, to_entity)) > max_distance_sq:
            return False
        lateral = to_entity - self.camera.forward * depth
        lateral_sq = float(np.dot(lateral, lateral))
        lateral_limit = 34.0 + max(0.0, depth) * 1.45
        return lateral_sq <= lateral_limit * lateral_limit

    def _build_background_surface(self) -> pygame.Surface:
        assert self.screen is not None
        width, height = self.screen.get_size()
        surface = pygame.Surface((width, height)).convert()
        top = np.array(BACKGROUND, dtype=np.float64)
        bottom = np.array((2, 3, 10), dtype=np.float64)
        for y in range(height):
            t = y / max(1, height - 1)
            haze = 0.08 * (1.0 - math.cos(min(1.0, t) * math.pi))
            c = top * (1.0 - t) + bottom * t
            c = np.clip(c + np.array([18.0, 10.0, 24.0]) * haze, 0, 255)
            color = (int(c[0]), int(c[1]), int(c[2]))
            pygame.draw.line(surface, color, (0, y), (width, y))
        return surface

    def _init_environment(self) -> None:
        self.extra_planets = []
        self.extra_planet_colors = []
        planet_palette = [
            (125, 160, 255),
            (255, 185, 120),
            (140, 235, 175),
            (215, 155, 255),
        ]
        for i in range(EXTRA_PLANET_COUNT):
            radius = float(self.env_rng.uniform(2.4, 6.1))
            planet = Planet(radius=radius, rings=24, segments=36, roughness=0.08)
            planet.position = np.array(
                [
                    self.env_rng.uniform(-75.0, 75.0),
                    self.env_rng.uniform(-22.0, 20.0),
                    self.env_rng.uniform(34.0, 170.0),
                ],
                dtype=np.float64,
            )
            self.extra_planets.append(planet)
            self.extra_planet_colors.append(planet_palette[i % len(planet_palette)])

        self.comets = []
        for _ in range(COMET_COUNT):
            pos = np.array(
                [
                    self.env_rng.uniform(-90.0, 90.0),
                    self.env_rng.uniform(-24.0, 22.0),
                    self.env_rng.uniform(20.0, 155.0),
                ],
                dtype=np.float64,
            )
            vel = np.array(
                [
                    self.env_rng.uniform(-7.0, 7.0),
                    self.env_rng.uniform(-1.8, 1.8),
                    self.env_rng.uniform(-5.5, -1.2),
                ],
                dtype=np.float64,
            )
            self.comets.append(Comet(pos, vel))

        self.meteoroids = []
        for _ in range(METEOROID_COUNT):
            pos = np.array(
                [
                    self.env_rng.uniform(-95.0, 95.0),
                    self.env_rng.uniform(-34.0, 28.0),
                    self.env_rng.uniform(12.0, 190.0),
                ],
                dtype=np.float64,
            )
            vel = np.array(
                [
                    self.env_rng.uniform(-2.2, 2.2),
                    self.env_rng.uniform(-0.8, 0.8),
                    self.env_rng.uniform(-3.4, -0.4),
                ],
                dtype=np.float64,
            )
            scale = float(self.env_rng.uniform(0.45, 1.8))
            self.meteoroids.append(Meteoroid(pos, vel, scale_factor=scale))

    def apply_black_hole_gravity(self, dt: float) -> None:
        bh_pos = self.black_hole.position
        softening = 36.0

        delta_ship = bh_pos - self.ship.position
        dist_ship_sq = float(np.dot(delta_ship, delta_ship) + softening)
        self.ship.velocity += (delta_ship / max(1e-6, np.sqrt(dist_ship_sq))) * (BLACK_HOLE_PULL * dt / dist_ship_sq)

        for bot in self.bots:
            if not bot.alive:
                continue
            delta = bh_pos - bot.position
            dist_sq = float(np.dot(delta, delta) + softening)
            bot.velocity += (delta / max(1e-6, np.sqrt(dist_sq))) * ((BLACK_HOLE_PULL * 0.8) * dt / dist_sq)

        for comet in self.comets:
            delta = bh_pos - comet.position
            dist_sq = float(np.dot(delta, delta) + softening)
            comet.velocity += (delta / max(1e-6, np.sqrt(dist_sq))) * ((BLACK_HOLE_PULL * 0.52) * dt / dist_sq)

        for projectile in self.projectiles:
            delta = bh_pos - projectile.position
            dist_sq = float(np.dot(delta, delta) + softening)
            projectile.velocity += (delta / max(1e-6, np.sqrt(dist_sq))) * ((BLACK_HOLE_PULL * 0.45) * dt / dist_sq)

    def update_environment(self, dt: float) -> None:
        self.planet.rotation[1] += 0.08 * dt
        self.black_hole.rotation[1] += 0.2 * dt

        for i, planet in enumerate(self.extra_planets):
            planet.rotation[1] += (0.04 + 0.02 * (i + 1)) * dt
            phase = self.t * (0.16 + 0.04 * i)
            drift = np.array([np.cos(phase), np.sin(phase * 0.7), np.sin(phase)], dtype=np.float64)
            planet.position = planet.position + drift * dt * 0.26

        for comet in self.comets:
            comet.update(dt)
            comet.rotation[1] += 1.7 * dt
            if comet.position[2] < -35.0 or abs(comet.position[0]) > 140.0 or abs(comet.position[1]) > 55.0:
                comet.position = np.array(
                    [
                        self.env_rng.uniform(-90.0, 90.0),
                        self.env_rng.uniform(-24.0, 22.0),
                        self.env_rng.uniform(130.0, 220.0),
                    ],
                    dtype=np.float64,
                )
                comet.velocity = np.array(
                    [
                        self.env_rng.uniform(-6.0, 6.0),
                        self.env_rng.uniform(-1.4, 1.4),
                        self.env_rng.uniform(-6.5, -2.0),
                    ],
                    dtype=np.float64,
                )

        for rock in self.meteoroids:
            rock.update(dt)
            if rock.position[2] < -25.0:
                rock.position[2] = self.env_rng.uniform(150.0, 230.0)
                rock.position[0] = self.env_rng.uniform(-100.0, 100.0)
                rock.position[1] = self.env_rng.uniform(-30.0, 24.0)

        self.apply_black_hole_gravity(dt)

    def update_hazards(self, dt: float) -> None:
        self.meteor_hit_cooldown = max(0.0, self.meteor_hit_cooldown - dt)
        if self.player_hp <= 0:
            return

        for rock in self.meteoroids:
            ship_delta = self.ship.position - rock.position
            ship_limit = 1.02 + rock.radius
            if float(np.dot(ship_delta, ship_delta)) <= ship_limit * ship_limit and self.meteor_hit_cooldown <= 0.0:
                self.player_hp = max(0, self.player_hp - 1)
                self.meteor_hit_cooldown = 0.45
                self.shake_timer = max(self.shake_timer, 0.16)
                self.shake_strength = max(self.shake_strength, 0.14)
                rock.velocity = rock.velocity * -0.55 + self.ship.forward * 1.8
                if self.player_hp <= 0:
                    self.respawn_timer = RESPAWN_DELAY

            for bot in self.bots:
                if not bot.alive:
                    continue
                bot_delta = bot.position - rock.position
                bot_limit = bot.radius + rock.radius
                if float(np.dot(bot_delta, bot_delta)) <= bot_limit * bot_limit:
                    bot.alive = False
                    rock.velocity = rock.velocity * -0.45

    def draw_black_hole_vfx(self) -> None:
        if self.renderer is None:
            return

        center = self.black_hole.position
        phase = self.t * 1.2
        n = max(24, BLACK_HOLE_VFX_POINTS)
        idx = np.arange(n, dtype=np.float64)
        a = (idx / n) * 2.0 * np.pi + phase
        swirl = 0.45 * np.sin(self.t * 2.0 + idx * 0.18)
        radial_outer = BLACK_HOLE_RADIUS * (1.45 + 0.12 * np.sin(a * 3.0 + self.t))
        radial_inner = BLACK_HOLE_RADIUS * (1.05 + 0.08 * np.cos(a * 2.0 - self.t * 1.6))

        ring_outer = np.column_stack(
            [
                center[0] + np.cos(a) * radial_outer,
                center[1] + 0.35 * np.sin(a * 1.7 + self.t * 1.8),
                center[2] + np.sin(a) * radial_outer + swirl,
            ]
        )
        ring_inner = np.column_stack(
            [
                center[0] + np.cos(-a * 1.4) * radial_inner,
                center[1] + 0.16 * np.sin(a * 2.2 - self.t * 2.1),
                center[2] + np.sin(-a * 1.4) * radial_inner - swirl * 0.6,
            ]
        )

        self.renderer.draw_points(ring_outer, np.full((n, 3), (255, 128, 64), dtype=np.uint8), self.camera, size=4)
        self.renderer.draw_points(ring_inner, np.full((n, 3), (255, 212, 140), dtype=np.uint8), self.camera, size=3)

    def spawn_bots(self, count: int) -> None:
        self.bots = []
        rng = np.random.default_rng(22)
        for _ in range(count):
            p = np.array([
                rng.uniform(-28.0, 28.0),
                rng.uniform(-8.0, 12.0),
                rng.uniform(18.0, 62.0),
            ], dtype=np.float64)
            self.bots.append(Bot(position=p))
        self.bot_fire_timers = [rng.uniform(0.35, 1.15) for _ in self.bots]

    def restart_round(self) -> None:
        self.ship.reset()
        self.player_hp = PLAYER_MAX_HP
        self.bot_kills = 0
        self.wave_index = 1
        self.respawn_timer = 0.0
        self.wave_timer = 0.0
        self.projectiles = []
        self.trail_particles = []
        self.spawn_bots(STARTING_BOTS)

    def input_state(self) -> dict[str, bool]:
        keys = pygame.key.get_pressed()
        return {
            "thrust_forward": keys[pygame.K_w],
            "thrust_back": keys[pygame.K_s],
            "yaw_left": keys[pygame.K_a],
            "yaw_right": keys[pygame.K_d],
            "pitch_up": keys[pygame.K_UP],
            "pitch_down": keys[pygame.K_DOWN],
            "roll_left": keys[pygame.K_q],
            "roll_right": keys[pygame.K_e],
            "boost": keys[pygame.K_SPACE],
            "fire": keys[pygame.K_f],
        }

    def fire_player_projectile(self) -> None:
        muzzle = self.ship.position + self.ship.forward * 1.5
        velocity = self.ship.forward * 45.0 + self.ship.velocity
        self.projectiles.append(Projectile(position=muzzle.copy(), velocity=velocity.copy(), ttl=2.1, owner="player"))

    def fire_bot_projectile(self, bot: Bot) -> None:
        muzzle = bot.position + bot.forward * 1.0
        velocity = bot.forward * 32.0 + bot.velocity * 0.35
        self.projectiles.append(Projectile(position=muzzle.copy(), velocity=velocity.copy(), ttl=2.4, owner="bot"))

    def update_combat(self, dt: float, controls: dict[str, bool]) -> None:
        if self.player_hp <= 0:
            self.respawn_timer = max(0.0, self.respawn_timer - dt)
            if self.respawn_timer <= 0.0:
                self.restart_round()
            return

        self.player_fire_timer = max(0.0, self.player_fire_timer - dt)
        if controls.get("fire", False) and self.player_fire_timer <= 0.0:
            self.fire_player_projectile()
            self.player_fire_timer = 0.22

        alive_bots = [bot for bot in self.bots if bot.alive]
        active_bot_projectiles = sum(1 for p in self.projectiles if p.owner == "bot")
        for i, bot in enumerate(self.bots):
            if not bot.alive:
                continue
            _, should_fire = self.bot_ai.step(bot, self.ship, alive_bots, dt)
            self.bot_fire_timers[i] = max(0.0, self.bot_fire_timers[i] - dt)
            if should_fire and self.bot_fire_timers[i] <= 0.0 and active_bot_projectiles < MAX_BOT_PROJECTILES:
                self.fire_bot_projectile(bot)
                active_bot_projectiles += 1
                self.bot_fire_timers[i] = self.bot_ai.fire_cooldown + float(np.random.uniform(0.2, 0.7))

        next_projectiles: list[Projectile] = []
        for projectile in self.projectiles:
            projectile.update(dt)
            if not projectile.alive:
                continue

            struck_rock = False
            for rock in self.meteoroids:
                d = projectile.position - rock.position
                limit = projectile.radius + rock.radius
                if float(np.dot(d, d)) <= limit * limit:
                    rock.velocity = rock.velocity + projectile.velocity * 0.03
                    struck_rock = True
                    break
            if struck_rock:
                continue

            if projectile.owner == "player":
                hit = False
                for bot in self.bots:
                    if not bot.alive:
                        continue
                    d = projectile.position - bot.position
                    limit = bot.radius + projectile.radius
                    if float(np.dot(d, d)) <= limit * limit:
                        bot.alive = False
                        self.bot_kills += 1
                        self.total_kills += 1
                        self.best_kills = max(self.best_kills, self.bot_kills)
                        hit = True
                        break
                if hit:
                    continue
            else:
                d = projectile.position - self.ship.position
                limit = 1.05 + projectile.radius
                if float(np.dot(d, d)) <= limit * limit:
                    self.player_hp = max(0, self.player_hp - 1)
                    self.shake_timer = max(self.shake_timer, 0.14)
                    self.shake_strength = max(self.shake_strength, 0.12)
                    if self.player_hp <= 0:
                        self.respawn_timer = RESPAWN_DELAY
                        self.best_kills = max(self.best_kills, self.bot_kills)
                    continue

            next_projectiles.append(projectile)
        self.projectiles = next_projectiles

        if self.player_hp <= 0:
            self.projectiles = []
            return

        alive_after_combat = sum(1 for bot in self.bots if bot.alive)
        if alive_after_combat == 0:
            self.wave_timer = max(0.0, self.wave_timer - dt)
            if self.wave_timer <= 0.0:
                self.wave_index += 1
                next_count = min(MAX_BOTS, STARTING_BOTS + self.wave_index - 1)
                self.spawn_bots(next_count)
                self.wave_timer = WAVE_DELAY
        else:
            self.wave_timer = WAVE_DELAY

    def update(self, dt: float) -> None:
        self.t += dt
        controls = self.input_state()
        if self.player_hp > 0:
            self.ship.update(dt, controls)
            self.update_trails(dt, controls)
        self.update_environment(dt)
        self.update_hazards(dt)
        self.update_linear_algebra_metrics()
        self.camera.follow(self.ship.position, self.ship.forward, self.ship.up)
        speed = float(np.linalg.norm(self.ship.velocity))
        target_fov = 70.0 + min(13.0, speed * 0.42)
        self.camera.fov += (target_fov - self.camera.fov) * min(1.0, 5.0 * dt)
        self.update_shake(dt)
        self.update_combat(dt, controls)
        if np.linalg.norm(self.ship.position) > 180:
            self.ship.position *= 0.0
            self.ship.velocity *= 0.0

    def update_shake(self, dt: float) -> None:
        if self.shake_timer <= 0.0:
            return
        self.shake_timer = max(0.0, self.shake_timer - dt)
        self.shake_strength = max(0.0, self.shake_strength * (1.0 - 6.0 * dt))
        jitter = (self.fx_rng.random(2) * 2.0 - 1.0) * self.shake_strength
        self.camera.position = self.camera.position + self.camera.right * jitter[0] + self.camera.up * jitter[1]

    def update_trails(self, dt: float, controls: dict[str, bool]) -> None:
        spawn = 0
        if controls.get("thrust_forward", False):
            spawn += 4
        if controls.get("boost", False):
            spawn += 3
        if controls.get("thrust_back", False):
            spawn += 2

        if spawn > 0:
            rear = self.ship.position - self.ship.forward * 1.55
            for _ in range(spawn):
                side = (self.fx_rng.random() - 0.5) * 0.22
                vertical = (self.fx_rng.random() - 0.5) * 0.18
                origin = rear + self.ship.right * side + self.ship.up * vertical
                velocity = -self.ship.forward * (8.0 + self.fx_rng.random() * 6.0) + self.ship.velocity * 0.12
                life = 0.52 + self.fx_rng.random() * 0.18
                self.trail_particles.append({
                    "pos": origin.copy(),
                    "vel": velocity,
                    "ttl": life,
                    "life": life,
                })

        next_particles: list[dict[str, np.ndarray | float]] = []
        for particle in self.trail_particles:
            ttl = float(particle["ttl"]) - dt
            if ttl <= 0.0:
                continue
            particle["ttl"] = ttl
            velocity = particle["vel"]
            assert isinstance(velocity, np.ndarray)
            velocity = velocity * max(0.0, 1.0 - 1.8 * dt)
            particle["vel"] = velocity
            pos = particle["pos"]
            assert isinstance(pos, np.ndarray)
            particle["pos"] = pos + velocity * dt
            next_particles.append(particle)
        self.trail_particles = next_particles[-MAX_TRAIL_PARTICLES:]

    def draw_text_block(self, lines: list[str], x: int, y: int, color: tuple[int, int, int]) -> None:
        assert self.small_font is not None and self.screen is not None
        for i, line in enumerate(lines):
            surface = self.small_font.render(line, True, color)
            self.screen.blit(surface, (x, y + i * 20))

    def draw_hud(self) -> None:
        assert self.font is not None and self.small_font is not None and self.renderer is not None
        speed = np.linalg.norm(self.ship.velocity)
        lines = [
            f"Speed: {speed:5.2f}",
            f"Position: {self.ship.position.round(2)}",
            f"Rank leader: {self._ranking_cache[0][0]} ({self._ranking_cache[0][1]:.3f})",
            f"HP: {self.player_hp}/{PLAYER_MAX_HP}  Wave: {self.wave_index}  Bots left: {sum(1 for b in self.bots if b.alive)}",
            f"Life Kills: {self.bot_kills}  Total Kills: {self.total_kills}  Best Life: {self.best_kills}",
        ]

        spring_solution = self._physics_demo.equilibrium()
        eigenvalues = self._stability_demo.eigenvalues()
        stability_label = "stable" if self._stability_demo.is_stable() else "unstable"
        small_lines = [
            f"LU equilibrium: {spring_solution.round(3)}",
            f"Stability eigenvalues: {np.round(eigenvalues, 3)} ({stability_label})",
            "Bot evasion uses null-space from enemy navigation vectors (SVD).",
            "Press F to fire.",
        ]
        if self.player_hp <= 0:
            small_lines.append(f"Eliminated. Respawn in {self.respawn_timer:0.1f}s")
        self.renderer.draw_hud(self.font, self.small_font, lines, small_lines, HUD, (210, 220, 235))

    def draw(self) -> None:
        assert self.screen is not None and self.renderer is not None
        self.renderer.begin_frame(self.camera, BACKGROUND)
        if self.renderer.supports_overlay:
            self.draw_space_background()
        ship_edge = self.scale_color(SHIP_COLOR, 0.36)
        bot_edge = self.scale_color((255, 130, 90), 0.4)
        meteor_edge = self.scale_color(METEOROID_COLOR, 0.55)
        self.renderer.draw_points(self.nebula.points[::NEBULA_POINT_STRIDE], self.nebula.colors[::NEBULA_POINT_STRIDE], self.camera, size=1)
        self.renderer.draw_points(
            self.milky_way_points[::MILKY_WAY_POINT_STRIDE],
            self.milky_way_colors[::MILKY_WAY_POINT_STRIDE],
            self.camera,
            size=1,
        )
        twinkle = 0.68 + 0.32 * np.sin(self.t * 1.8 + self.star_phases)
        star_colors = np.clip(self.star_base_colors * twinkle[:, None], 0, 255).astype(np.uint8)
        self.renderer.draw_points(self.star_points, star_colors, self.camera, size=1)
        if self._is_entity_draw_candidate(self.planet.position, 120_000.0):
            self.renderer.draw_solid(self.planet, self.camera, PLANET_COLOR)
        if self._is_entity_draw_candidate(self.black_hole.position, 120_000.0):
            self.renderer.draw_solid(self.black_hole, self.camera, BLACK_HOLE_COLOR)
        for i, planet in enumerate(self.extra_planets):
            if self._is_entity_draw_candidate(planet.position, 130_000.0):
                self.renderer.draw_solid(planet, self.camera, self.extra_planet_colors[i])
        for comet in self.comets:
            if self._is_entity_draw_candidate(comet.position, 95_000.0):
                self.renderer.draw_solid(comet, self.camera, (235, 245, 255))
        for rock in self.meteoroids:
            if self._is_entity_draw_candidate(rock.position, 90_000.0):
                self.renderer.draw_solid(rock, self.camera, METEOROID_COLOR)
        self.draw_black_hole_vfx()
        self.renderer.draw_solid(self.ship, self.camera, SHIP_COLOR)
        for bot in self.bots:
            if bot.alive:
                self.renderer.draw_solid(bot, self.camera, (255, 130, 90))
        if DRAW_ENV_WIREFRAME:
            for comet in self.comets:
                if self._is_entity_draw_candidate(comet.position, 95_000.0):
                    self.renderer.draw_wireframe(comet, self.camera, (210, 230, 255))
            for rock in self.meteoroids:
                if self._is_entity_draw_candidate(rock.position, 90_000.0):
                    self.renderer.draw_wireframe(rock, self.camera, meteor_edge)
        self.renderer.draw_wireframe(self.ship, self.camera, ship_edge)
        if DRAW_BOT_WIREFRAME:
            for bot in self.bots:
                if bot.alive:
                    self.renderer.draw_wireframe(bot, self.camera, bot_edge)
        self.draw_trails()
        projectile_positions = [p.position for p in self.projectiles]
        self.renderer.draw_world_points(projectile_positions, self.camera, (255, 150, 70), size=6)
        self.renderer.draw_world_points(projectile_positions, self.camera, (255, 235, 80), size=3)
        self.draw_hud()
        self.draw_performance_overlay(self.last_dt)
        self.renderer.end_frame()

    def draw_trails(self) -> None:
        if self.renderer is None:
            return
        if not self.trail_particles:
            return

        positions: list[np.ndarray] = []
        hot: list[np.ndarray] = []
        cool: list[np.ndarray] = []
        for particle in self.trail_particles:
            pos = np.asarray(particle["pos"], dtype=np.float64)
            ttl = float(particle["ttl"])
            life = max(1e-6, float(particle["life"]))
            alpha = ttl / life
            positions.append(pos)
            hot_color = np.array([255, 170, 85], dtype=np.float64) * alpha
            cool_color = np.array([100, 180, 255], dtype=np.float64) * (alpha * 0.7)
            hot.append(np.clip(hot_color, 0, 255).astype(np.uint8))
            cool.append(np.clip(cool_color, 0, 255).astype(np.uint8))

        if positions:
            pos_arr = np.asarray(positions, dtype=np.float64)
            self.renderer.draw_points(pos_arr, np.asarray(cool, dtype=np.uint8), self.camera, size=2)
            self.renderer.draw_points(pos_arr, np.asarray(hot, dtype=np.uint8), self.camera, size=1)

    def draw_space_background(self) -> None:
        assert self.screen is not None
        if self.background_surface is None or self.background_surface.get_size() != self.screen.get_size():
            self.background_surface = self._build_background_surface()
        self.screen.blit(self.background_surface, (0, 0))

    def draw_performance_overlay(self, dt: float) -> None:
        if not SHOW_PERFORMANCE_OVERLAY:
            return
        assert self.screen is not None and self.small_font is not None

        frame_ms = max(0.001, dt * 1000.0)
        self.frame_ms_history.append(frame_ms)
        fps_now = 1000.0 / frame_ms
        if self.smoothed_fps <= 0.0:
            self.smoothed_fps = fps_now
        else:
            self.smoothed_fps += (fps_now - self.smoothed_fps) * 0.1

        graph_w = 180
        graph_h = 52
        x = self.screen.get_width() - graph_w - 16
        y = 14
        panel = pygame.Surface((graph_w, graph_h + 44), pygame.SRCALPHA)
        panel.fill((8, 12, 24, 170))
        self.screen.blit(panel, (x, y))

        info = f"FPS {self.smoothed_fps:5.1f} | {frame_ms:5.2f} ms"
        self.screen.blit(self.small_font.render(info, True, (220, 235, 250)), (x + 8, y + 7))

        if len(self.frame_ms_history) < 2:
            return

        max_ms = 33.3
        values = list(self.frame_ms_history)
        step = max(1, len(values) // graph_w)
        sampled = values[::step][-graph_w:]

        plot_points: list[tuple[int, int]] = []
        for i, ms in enumerate(sampled):
            norm = min(1.0, ms / max_ms)
            px = x + i
            py = y + 44 + int((1.0 - norm) * graph_h)
            plot_points.append((px, py))

        base_y = y + 44 + int((1.0 - min(1.0, 16.7 / max_ms)) * graph_h)
        pygame.draw.line(self.screen, (80, 120, 180), (x, base_y), (x + graph_w - 1, base_y), 1)
        pygame.draw.lines(self.screen, (90, 245, 170), False, plot_points, 2)

    @staticmethod
    def scale_color(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
        r = max(0, min(255, int(color[0] * factor)))
        g = max(0, min(255, int(color[1] * factor)))
        b = max(0, min(255, int(color[2] * factor)))
        return (r, g, b)

    def run(self) -> None:
        assert self.clock is not None
        while self.running:
            if FPS > 0:
                dt = self.clock.tick(FPS) / 1000.0
            else:
                dt = self.clock.tick() / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_r:
                        self.ship.reset()

            self.update(dt)
            self.last_dt = dt
            self.draw()

        pygame.quit()
