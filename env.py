"""
env.py - CarRacingEnv, Gymnasium interface for the curriculum racing simulator.

Bug fixes vs original main.py:
  - wall_mask[px, py]       -> wall_mask[py, px]       (step)
  - wall_mask[tx[i], ty[i]] -> wall_mask[ty[i], tx[i]] (sensors)
  NumPy is row-major: index is [row, col] = [y, x], NOT [x, y].
  The mask is transposed once at build time (shape: height x width).
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces


# ── Configuration ─────────────────────────────────────────────────────────────
@dataclass
class Config:
    width: int = 1200
    height: int = 720
    track_area_width: int = 980

    sensor_count: int = 5
    sensor_angles: tuple = (70, 35, 0, -35, -70)
    sensor_range: int = 220
    ray_step: int = 6

    # Safety override (disabled by default — the agent must learn)
    use_safety_override: bool = False
    safety_front_soft: float = 0.30
    safety_front_hard: float = 0.18
    safety_override_prob: float = 1.0

    # Curriculum — promotion
    promote_window: int = 25
    promote_target_ratio_mean: float = 0.88
    promote_target_ratio_p70: float = 0.82
    level_transition_epsilon_boost: float = 0.26

    # Curriculum — recovery (stuck on a level)
    stuck_window: int = 30
    stuck_episode_threshold: int = 100
    stuck_reward_margin: float = 0.35
    recovery_min_peak_ratio: float = 0.85
    recovery_cooldown_episodes: int = 25

    max_steps_per_episode: int = 1400
    render_fps: int = 60
    render_every_n_steps: int = 6


# ── Track routes ──────────────────────────────────────────────────────────────
BASE_ROUTES = [
    [
        (190, 360), (260, 230), (430, 140), (700, 140),
        (860, 230), (920, 360), (860, 490), (700, 580),
        (430, 580), (260, 490),
    ],
    [
        (170, 170), (460, 130), (780, 180), (900, 340),
        (840, 560), (520, 610), (220, 550), (100, 350),
    ],
    [
        (150, 360), (240, 220), (430, 120), (620, 190),
        (760, 120), (900, 240), (860, 430), (700, 600),
        (500, 540), (320, 620), (150, 500),
    ],
    [
        (110, 220), (310, 130), (520, 180), (700, 120),
        (900, 220), (920, 420), (760, 580), (560, 620),
        (330, 560), (140, 630), (80, 430),
    ],
    [
        (120, 350), (220, 170), (420, 120), (560, 250),
        (700, 120), (900, 180), (930, 360), (840, 510),
        (650, 610), (500, 500), (360, 620), (180, 560), (90, 460),
    ],
    [
        (90, 170), (280, 110), (470, 160), (620, 110),
        (820, 150), (930, 280), (900, 450), (760, 560),
        (620, 640), (460, 540), (320, 640), (160, 580),
        (80, 430), (140, 290),
    ],
]


def _clamp_point(x: float, y: float) -> tuple[int, int]:
    return (int(max(75, min(935, round(x)))), int(max(95, min(625, round(y)))))


def _morph_route(base_route, level_number: int, progress: float):
    cx, cy = 500.0, 360.0
    n = len(base_route)
    scale = 1.0 - 0.05 * progress + 0.02 * math.sin(level_number * 0.6)
    shift_x = 20.0 * math.sin(level_number * 0.85)
    shift_y = 16.0 * math.cos(level_number * 0.45)
    wobble = 4.0 + 10.0 * progress
    out = []
    for i, (x, y) in enumerate(base_route):
        theta = (2.0 * math.pi * i / max(1, n)) + level_number * 0.22
        nx = cx + (x - cx) * scale + shift_x + wobble * math.sin(theta * 1.6)
        ny = cy + (y - cy) * scale + shift_y + wobble * math.cos(theta * 1.3)
        out.append(_clamp_point(nx, ny))
    return out


def build_levels(count: int = 20) -> list[dict]:
    levels = []
    for i in range(count):
        progress = i / max(1, count - 1)
        base = BASE_ROUTES[i % len(BASE_ROUTES)]
        levels.append(
            {
                "name": f"L{i + 1} Curriculum",
                "road_width": int(round(220 - 90 * progress)),
                "turn_rate": 5.2 + 2.2 * progress,
                "friction": 1.0 - 0.035 * progress,
                "sensor_noise": 0.0 + 0.045 * progress,
                "pass_reward": int(900 + 150 * i),
                "route": _morph_route(base, i + 1, progress),
            }
        )
    return levels


LEVELS = build_levels(20)


# ── Geometry ──────────────────────────────────────────────────────────────────
def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def build_road_polygon(route_points, road_width: float):
    half = road_width / 2.0
    n = len(route_points)

    def norm(vx, vy):
        d = math.hypot(vx, vy)
        return (vx / d, vy / d) if d > 1e-9 else (0.0, 0.0)

    left_pts, right_pts = [], []
    for i in range(n):
        px, py = route_points[(i - 1) % n]
        cx, cy = route_points[i]
        nx, ny = route_points[(i + 1) % n]
        d1 = norm(cx - px, cy - py)
        d2 = norm(nx - cx, ny - cy)
        n1 = (-d1[1], d1[0])
        n2 = (-d2[1], d2[0])
        bx, by = n1[0] + n2[0], n1[1] + n2[1]
        bl = math.hypot(bx, by)
        bx, by = (bx / bl, by / bl) if bl > 1e-9 else n1
        dot = bx * n1[0] + by * n1[1]
        miter = min(half / max(abs(dot), 0.28), half * 2.3)
        left_pts.append((cx + bx * miter, cy + by * miter))
        right_pts.append((cx - bx * miter, cy - by * miter))

    return left_pts + list(reversed(right_pts)), left_pts, right_pts


def route_arrays(route_points):
    pts = np.array(route_points, dtype=np.float32)
    next_pts = np.roll(pts, -1, axis=0)
    seg = next_pts - pts
    seg_len = np.sqrt(np.sum(seg * seg, axis=1))
    cum = np.concatenate(([0.0], np.cumsum(seg_len[:-1]))).astype(np.float32)
    total = float(seg_len.sum())
    return pts, next_pts, seg, seg_len, cum, total


def closest_segment_projection(x, y, pts, next_pts, seg, seg_len_sq):
    px = x - pts[:, 0]
    py = y - pts[:, 1]
    t = np.where(
        seg_len_sq > 1e-9,
        np.clip(
            (px * seg[:, 0] + py * seg[:, 1]) / np.maximum(seg_len_sq, 1e-9),
            0.0, 1.0,
        ),
        0.0,
    )
    proj_x = pts[:, 0] + t * seg[:, 0]
    proj_y = pts[:, 1] + t * seg[:, 1]
    dist_sq = (x - proj_x) ** 2 + (y - proj_y) ** 2
    idx = int(np.argmin(dist_sq))
    return idx, float(t[idx]), float(math.sqrt(float(dist_sq[idx])))


def heading_alignment(angle_deg: float, seg_dx: float, seg_dy: float) -> float:
    seg_len = math.hypot(seg_dx, seg_dy)
    if seg_len < 1e-9:
        return 1.0
    rdx, rdy = seg_dx / seg_len, seg_dy / seg_len
    cdx = math.cos(math.radians(angle_deg))
    cdy = -math.sin(math.radians(angle_deg))
    return rdx * cdx + rdy * cdy


# ── Gymnasium Environment ─────────────────────────────────────────────────────
class CarRacingEnv(gym.Env):
    """
    Observation (7 float32):
        sensors[0..4]  - normalized wall distances [0, 1]
        alignment      - heading/tangent cosine [-1, 1]
        center_norm    - distance from road center / half-width [0, 2]

    Actions (Discrete 3):
        0 = left  |  1 = straight  |  2 = right
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(self, cfg: Optional[Config] = None, render_mode: Optional[str] = None) -> None:
        super().__init__()
        self.cfg = cfg or Config()
        self.render_mode = render_mode

        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, -1, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1, 1,  1, 2], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)

        # ── Curriculum state ──────────────────────────────────────────────────
        self.current_level: int = 0
        self._promote_rewards: deque = deque(maxlen=self.cfg.promote_window)
        self._level_rewards: deque = deque(maxlen=self.cfg.stuck_window)
        self._curriculum_complete: bool = False
        self._loop_counter: int = 0
        self._episodes_on_level: int = 0
        self._episodes_since_recovery: int = self.cfg.recovery_cooldown_episodes
        self.recovery_requested: bool = False  # read by training callback

        # ── Pygame ────────────────────────────────────────────────────────────
        self._screen: Optional[pygame.Surface] = None
        self._clock: Optional[pygame.time.Clock] = None

        # ── Episode variables ─────────────────────────────────────────────────
        self._episode: int = 0
        self._episode_reward: float = 0.0
        self._step_count: int = 0
        self.sensors: list = [1.0] * self.cfg.sensor_count

        # pygame must be initialized to create Surfaces
        if not pygame.get_init():
            pygame.init()

        self._build_track(0)

    # ── Track construction ────────────────────────────────────────────────────
    def _build_track(self, level_index: int) -> None:
        self.current_level = _clamp(level_index, 0, len(LEVELS) - 1)
        self.level = LEVELS[self.current_level]

        surf = pygame.Surface((self.cfg.track_area_width, self.cfg.height))
        surf.fill((78, 78, 78))

        route = self.level["route"]
        road_poly, self.left_border, self.right_border = build_road_polygon(
            route, self.level["road_width"]
        )
        pygame.draw.polygon(surf, (28, 28, 28), road_poly)
        pygame.draw.lines(surf, (255, 205, 0), True, self.left_border, 4)
        pygame.draw.lines(surf, (255, 205, 0), True, self.right_border, 4)

        # Dashed centerline
        centerline = [
            (
                (self.left_border[i][0] + self.right_border[i][0]) * 0.5,
                (self.left_border[i][1] + self.right_border[i][1]) * 0.5,
            )
            for i in range(len(self.left_border))
        ]
        for i in range(len(centerline)):
            c1 = centerline[i]
            c2 = centerline[(i + 1) % len(centerline)]
            dx, dy = c2[0] - c1[0], c2[1] - c1[1]
            d = math.hypot(dx, dy)
            steps = max(2, int(d / 14))
            for s in range(steps):
                t0 = s / steps
                t1 = (s + 0.55) / steps
                pygame.draw.line(
                    surf, (240, 240, 240),
                    (c1[0] + dx * t0, c1[1] + dy * t0),
                    (c1[0] + dx * t1, c1[1] + dy * t1),
                    2,
                )

        self.track_surface = surf

        # ── Wall mask (BUG FIX) ───────────────────────────────────────────────
        # surfarray.array3d() returns shape (width, height, 3).
        # Transpose -> (height, width, 3) to index correctly as [y, x].
        track_np = pygame.surfarray.array3d(surf).transpose(1, 0, 2)
        r, g, b = track_np[:, :, 0], track_np[:, :, 1], track_np[:, :, 2]
        gray_bg = (r >= 70) & (r <= 86) & (r == g) & (g == b)
        black_obstacle = (r == 0) & (g == 0) & (b == 0)
        self.wall_mask = gray_bg | black_obstacle  # shape (height, width)

        (
            self.route_pts, self.route_next, self.route_seg,
            self.route_seg_len, self.route_cum, self.route_total,
        ) = route_arrays(route)
        self.route_seg_len_sq = self.route_seg[:, 0] ** 2 + self.route_seg[:, 1] ** 2
        self.half_width = self.level["road_width"] * 0.5

    def set_level(self, level_index: int) -> None:
        """Allows an external callback to change the current level."""
        self._build_track(level_index)

    # ── Gymnasium API ─────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Curriculum update at end of each episode (except the first)
        if self._episode > 0:
            self._curriculum_update()

        self._episode += 1
        self._episode_reward = 0.0
        self._step_count = 0

        start = self.level["route"][0]
        after = self.level["route"][1]
        self.x = float(start[0])
        self.y = float(start[1])
        self.angle = float(
            math.degrees(math.atan2(-(after[1] - start[1]), after[0] - start[0]))
        )
        self.speed = 5.2
        self.alive = True
        self.last_progress = self._progress_along_route(self.x, self.y)
        self.sensors = [1.0] * self.cfg.sensor_count

        obs = self._get_obs()
        info = {"level": self.current_level, "level_name": self.level["name"]}
        return obs, info

    def step(self, action: int):
        if self.cfg.use_safety_override:
            obs_before = self._get_obs()
            action = self._safety_override(obs_before, int(action))

        # Physics
        turn_rate = self.level["turn_rate"]
        if action == 0:
            self.angle += turn_rate
        elif action == 2:
            self.angle -= turn_rate

        self.speed *= self.level["friction"]
        self.speed = _clamp(self.speed, 4.8, 5.8)

        self.angle %= 360.0
        self.x += math.cos(math.radians(self.angle)) * self.speed
        self.y -= math.sin(math.radians(self.angle)) * self.speed
        self._step_count += 1

        # ── Wall collision (BUG FIX: [py, px] not [px, py]) ──────────────────
        px, py = int(self.x), int(self.y)
        hit_wall = (
            px < 0 or px >= self.cfg.track_area_width
            or py < 0 or py >= self.cfg.height
            or self.wall_mask[py, px]  # <- fixed
        )
        if hit_wall:
            self.alive = False
            reward = -250.0
            self._episode_reward += reward
            if self.render_mode == "human":
                self.render()
            return self._get_obs(), reward, True, False, {"level": self.current_level}

        # Progress
        progress = self._progress_along_route(self.x, self.y)
        delta = progress - self.last_progress
        if delta < -0.5 * self.route_total:
            delta += self.route_total
        elif delta > 0.5 * self.route_total:
            delta -= self.route_total
        self.last_progress = progress

        center_dist = self._distance_to_route(self.x, self.y)
        align = self._alignment(self.x, self.y, self.angle)

        progress_reward = delta * 0.9
        if delta > 0:
            # Quality bonuses only when agent is moving forward (anti reward-hacking)
            center_reward = 1.0 - _clamp(center_dist / self.half_width, 0.0, 2.0)
            align_reward = max(0.0, align) * 0.6
        else:
            center_reward = 0.0
            align_reward = 0.0
        reward = progress_reward + center_reward + align_reward - 0.05
        self._episode_reward += reward

        # Inverted heading -> death
        if align < -0.70:
            self.alive = False
            reward = -180.0
            if self.render_mode == "human":
                self.render()
            return self._get_obs(), reward, True, False, {"level": self.current_level}

        truncated = self._step_count >= self.cfg.max_steps_per_episode
        if self.render_mode == "human" and self._step_count % self.cfg.render_every_n_steps == 0:
            self.render()

        return self._get_obs(), float(reward), False, truncated, {"level": self.current_level}

    def render(self):
        if self.render_mode != "human":
            return

        # Create window on first call
        if self._screen is None:
            self._screen = pygame.display.set_mode((self.cfg.width, self.cfg.height))
            pygame.display.set_caption("Car Racing - DQN Curriculum")
            self._clock = pygame.time.Clock()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                raise SystemExit

        self._screen.fill((24, 24, 24))
        self._screen.blit(self.track_surface, (0, 0))

        # Sensors
        for i, a in enumerate(self.cfg.sensor_angles):
            dist = self.sensors[i] * self.cfg.sensor_range
            tx = int(self.x + math.cos(math.radians(self.angle + a)) * dist)
            ty = int(self.y - math.sin(math.radians(self.angle + a)) * dist)
            color = (40, 220, 60) if dist >= 120 else (240, 210, 70) if dist >= 55 else (240, 70, 70)
            pygame.draw.line(self._screen, color, (self.x, self.y), (tx, ty), 1)
            pygame.draw.circle(self._screen, color, (tx, ty), 2)

        # Car
        car = pygame.Surface((58, 30), pygame.SRCALPHA)
        pygame.draw.polygon(car, (35, 125, 250),
            [(6, 8), (14, 4), (45, 4), (55, 10), (55, 20), (45, 26), (14, 26), (6, 22)])
        pygame.draw.polygon(car, (95, 180, 255),
            [(14, 8), (44, 8), (50, 12), (50, 18), (44, 22), (14, 22), (9, 18), (9, 12)])
        rotated = pygame.transform.rotate(car, self.angle)
        self._screen.blit(rotated, rotated.get_rect(center=(self.x, self.y)))

        # Info panel
        panel_x = self.cfg.track_area_width
        pygame.draw.rect(
            self._screen, (18, 18, 18),
            (panel_x, 0, self.cfg.width - panel_x, self.cfg.height),
        )
        font = pygame.font.SysFont("Consolas", 19, bold=True)
        small = pygame.font.SysFont("Consolas", 17)
        lines = [
            f"Episode : {self._episode}",
            f"Level   : {self.current_level + 1}/{len(LEVELS)}",
            f"Track   : {self.level['name']}",
            f"Reward  : {self._episode_reward:.1f}",
        ]
        y = 20
        for i, text in enumerate(lines):
            color = (0, 210, 255) if i < 3 else (230, 230, 230)
            self._screen.blit(font.render(text, True, color), (panel_x + 14, y))
            y += 34
        y += 12
        self._screen.blit(small.render("Curriculum:", True, (180, 180, 180)), (panel_x + 14, y))
        y += 24
        for idx, lvl in enumerate(LEVELS, 1):
            color = (0, 255, 128) if idx - 1 == self.current_level else (130, 130, 130)
            self._screen.blit(small.render(f"L{idx} {lvl['name']}", True, color), (panel_x + 14, y))
            y += 22

        pygame.display.flip()
        if self._clock:
            self._clock.tick(self.cfg.render_fps)

    def close(self):
        if self._screen is not None:
            pygame.quit()
            self._screen = None

    # ── Internal helpers ──────────────────────────────────────────────────────
    def _get_obs(self) -> np.ndarray:
        self.sensors = self._cast_sensors()
        alignment = self._alignment(self.x, self.y, self.angle)
        center_dist = self._distance_to_route(self.x, self.y)
        center_norm = _clamp(center_dist / max(self.half_width, 1.0), 0.0, 2.0)
        return np.array(self.sensors + [alignment, center_norm], dtype=np.float32)

    def _cast_sensors(self) -> list[float]:
        values = np.ones(self.cfg.sensor_count, dtype=np.float32)
        hit = np.zeros(self.cfg.sensor_count, dtype=bool)

        base = np.array(self.cfg.sensor_angles, dtype=np.float32) + self.angle
        rad = np.radians(base)
        cos_v = np.cos(rad)
        sin_v = np.sin(rad)

        for d in range(0, self.cfg.sensor_range + 1, self.cfg.ray_step):
            if hit.all():
                break

            tx = (self.x + cos_v * d).astype(np.int32)
            ty = (self.y - sin_v * d).astype(np.int32)

            oob = (tx < 0) | (tx >= self.cfg.track_area_width) | (ty < 0) | (ty >= self.cfg.height)
            newly_oob = ~hit & oob
            if newly_oob.any():
                values[newly_oob] = d / self.cfg.sensor_range
                hit[newly_oob] = True

            check = ~hit & ~oob
            if check.any():
                idx = np.where(check)[0]
                # BUG FIX: wall_mask[y, x] not wall_mask[x, y]
                wall = self.wall_mask[ty[idx], tx[idx]]
                wall_idx = idx[wall]
                if len(wall_idx) > 0:
                    values[wall_idx] = d / self.cfg.sensor_range
                    hit[wall_idx] = True

        noise = self.level["sensor_noise"]
        if noise > 0:
            values += np.random.uniform(-noise, noise, self.cfg.sensor_count).astype(np.float32)

        return np.clip(values, 0.0, 1.0).tolist()

    def _progress_along_route(self, x: float, y: float) -> float:
        idx, t, _ = closest_segment_projection(
            x, y, self.route_pts, self.route_next, self.route_seg, self.route_seg_len_sq
        )
        return float(self.route_cum[idx] + t * self.route_seg_len[idx])

    def _alignment(self, x: float, y: float, angle: float) -> float:
        idx, _, _ = closest_segment_projection(
            x, y, self.route_pts, self.route_next, self.route_seg, self.route_seg_len_sq
        )
        return heading_alignment(angle, float(self.route_seg[idx, 0]), float(self.route_seg[idx, 1]))

    def _distance_to_route(self, x: float, y: float) -> float:
        _, _, d = closest_segment_projection(
            x, y, self.route_pts, self.route_next, self.route_seg, self.route_seg_len_sq
        )
        return d

    def _safety_override(self, state: np.ndarray, action: int) -> int:
        """Force a turn toward the clear side when a wall is imminent ahead.

        Anti-oscillation momentum prevents left-right ping-pong in tight corners.
        """
        left_clear = max(float(state[0]), float(state[1]))
        front_clear = float(state[2])
        right_clear = max(float(state[3]), float(state[4]))

        if front_clear < self.cfg.safety_front_hard:
            # If momentum is active, continue it (anti-oscillation).
            # Only switch if the other side is clearly better (>0.15 gap).
            if self._override_dir is not None and self._override_streak < 12:
                current_clear = left_clear if self._override_dir == 0 else right_clear
                other_clear = right_clear if self._override_dir == 0 else left_clear
                if other_clear - current_clear < 0.15:
                    self._override_streak += 1
                    return self._override_dir
            # Fresh choice or forced switch
            safer = 0 if left_clear >= right_clear else 2
            self._override_dir = safer
            self._override_streak = 1
            return safer

        # No hard obstacle: reset momentum
        self._override_dir = None
        self._override_streak = 0

        if front_clear < self.cfg.safety_front_soft and action == 1:
            if random.random() < self.cfg.safety_override_prob:
                safer = 0 if left_clear >= right_clear else 2
                return safer
        if float(state[0]) < 0.08 and action == 0:
            return 2
        if float(state[4]) < 0.08 and action == 2:
            return 0
        return action

    # ── Curriculum (internal) ─────────────────────────────────────────────────
    def _curriculum_update(self) -> None:
        ep_reward = self._episode_reward
        self._promote_rewards.append(ep_reward)
        self._level_rewards.append(ep_reward)
        self._episodes_on_level += 1
        self._episodes_since_recovery += 1

        # Post-curriculum loop mode
        if self._curriculum_complete:
            self._build_track(self._loop_counter % len(LEVELS))
            self._loop_counter += 1
            return

        target = self.level["pass_reward"]

        # Promotion?
        if len(self._promote_rewards) >= self.cfg.promote_window:
            window = np.array(self._promote_rewards, dtype=np.float32)
            mean_ok = float(np.mean(window)) >= target * self.cfg.promote_target_ratio_mean
            p70_ok = float(np.percentile(window, 70)) >= target * self.cfg.promote_target_ratio_p70
            if mean_ok and p70_ok:
                if self.current_level >= len(LEVELS) - 1:
                    self._curriculum_complete = True
                    print("[CURRICULUM COMPLETE] Cycling through all levels.")
                else:
                    next_level = self.current_level + 1
                    print(
                        f"[PROMOTION] L{self.current_level + 1} -> L{next_level + 1} "
                        f"({LEVELS[next_level]['name']})"
                    )
                    self._build_track(next_level)
                    self._episodes_on_level = 0
                    self._level_rewards.clear()
                    self._promote_rewards.clear()
                    self._episodes_since_recovery = self.cfg.recovery_cooldown_episodes
                return

        # Stuck -> signal recovery to callback
        if (
            len(self._level_rewards) == self.cfg.stuck_window
            and self._episodes_on_level >= self.cfg.stuck_episode_threshold
            and self._episodes_since_recovery >= self.cfg.recovery_cooldown_episodes
        ):
            mean_r = float(np.mean(self._level_rewards))
            peak_r = float(np.max(self._level_rewards))
            if (
                mean_r < target * self.cfg.stuck_reward_margin
                and peak_r < target * self.cfg.recovery_min_peak_ratio
            ):
                self.recovery_requested = True
                self._episodes_on_level = 0
                self._episodes_since_recovery = 0
                print(
                    f"[RECOVERY] L{self.current_level + 1} stuck "
                    f"(mean={mean_r:.1f}, peak={peak_r:.1f}, target={target})"
                )
