"""
train.py - PPO on highway-env racetrack-v0, 20-level curriculum, 12 parallel envs.

Usage:
    python train.py                        # training without rendering
    python train.py --render               # visual rendering (1 env only)
    python train.py --timesteps 15000000
    python train.py --load best_car_model  # resume from checkpoint
    python train.py --eval-only --render   # evaluation only
    python train.py --n-envs 4             # adjust number of parallel envs

Why PPO instead of DQN?
    DQN = 1 env = CPU waits for GPU = RTX 4070 used at ~5%.
    PPO + 12 parallel envs = ~5000-8000 steps/sec instead of ~500.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import statistics
import time
from collections import deque

import gymnasium as gym
from gymnasium import spaces
from gymnasium.wrappers import FlattenObservation
import highway_env  # noqa: F401
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

# ── Observation constants (shared between env and encoder) ───────────────────
N_VEHICLES  = 6   # ego + 5 others (max other_vehicles=5 at levels 16-20)
N_RAW_FEAT  = 7   # presence, x, y, vx, vy, cos_h, sin_h
N_FEATURES  = 9   # + x_pred (x+vx), y_pred (y+vy) — predicted position t+1
N_STACK     = 3   # stacked frames — implicitly captures acceleration
OBS_DIM     = N_VEHICLES * N_FEATURES * N_STACK  # 6*9*3 = 162


# ── Per-vehicle structured encoder ───────────────────────────────────────────
class VehicleEncoder(BaseFeaturesExtractor):
    """
    obs (162,) = 6 vehicles x 9 features x 3 frames
      -> reshape (b, 3, 6, 9) -> permute (b, 6, 3, 9) -> (b, 6, 27)

    slot 0 (ego)   -> ego_encoder  [27->64->64]          (dedicated weights)
    slots 1-5      -> per_vehicle  [27->64->64] shared   (correct inductive bias)

    Importance weighting (Tesla-inspired):
      score = Linear(64->1) per vehicle -> softmax -> weighted average
      -> context (64,) = most relevant vehicle highlighted

    Fusion: cat(ego_emb, context) [128] -> [128->128] -> features_dim
    """
    N_VEH     = N_VEHICLES        # 6
    N_OTHERS  = N_VEHICLES - 1    # 5
    N_PER_V   = N_FEATURES * N_STACK  # 9 * 3 = 27

    def __init__(self, observation_space, features_dim: int = 128):
        super().__init__(observation_space, features_dim)

        self.ego_encoder = nn.Sequential(
            nn.Linear(self.N_PER_V, 64), nn.Tanh(),
            nn.Linear(64, 64),           nn.Tanh(),
        )
        # Shared weights on vehicles 1-5 — learns "what an obstacle is" once
        self.per_vehicle = nn.Sequential(
            nn.Linear(self.N_PER_V, 64), nn.Tanh(),
            nn.Linear(64, 64),           nn.Tanh(),
        )
        # Scalar score per vehicle -> softmax -> weighted average
        self.importance = nn.Linear(64, 1)

        self.fusion = nn.Sequential(
            nn.Linear(128, 128),          nn.Tanh(),
            nn.Linear(128, features_dim), nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        # (b, 162) -> (b, N_STACK, N_VEH, N_FEAT) -> (b, N_VEH, N_STACK, N_FEAT)
        x = obs.reshape(b, N_STACK, self.N_VEH, N_FEATURES)
        x = x.permute(0, 2, 1, 3).contiguous()          # (b, 6, 3, 9)
        x = x.reshape(b, self.N_VEH, self.N_PER_V)      # (b, 6, 27)

        ego   = x[:, 0, :]                               # (b, 27)
        other = x[:, 1:, :]                              # (b, 5, 27)

        ego_emb   = self.ego_encoder(ego)                # (b, 64)
        other_emb = self.per_vehicle(
            other.reshape(-1, self.N_PER_V)
        ).reshape(b, self.N_OTHERS, 64)                  # (b, 5, 64)

        scores  = self.importance(other_emb).squeeze(-1) # (b, 5)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)  # (b, 5, 1)
        context = (weights * other_emb).sum(dim=1)       # (b, 64)

        return self.fusion(
            torch.cat([ego_emb, context], dim=1)         # (b, 128)
        )


# ── 20-level curriculum ───────────────────────────────────────────────────────
LEVELS: list[dict] = [
    # === PHASE 1: Solo =======================================================
    # Thresholds recalibrated after adding progress reward (coeff 0.18/m).
    # Formula: new_thr = (max_observed + progress_ep) * original_ratio
    {"name": "L01 Discovery",
     "other_vehicles": 0, "duration":  80,
     "collision_reward":  -3, "lane_centering_cost": 2, "action_reward": -0.10,
     "promote_threshold": 340.0},

    {"name": "L02 Free Circuit",
     "other_vehicles": 0, "duration": 120,
     "collision_reward":  -4, "lane_centering_cost": 3, "action_reward": -0.15,
     "promote_threshold": 650.0},

    {"name": "L03 Solo Speed",
     "other_vehicles": 0, "duration": 160,
     "collision_reward":  -5, "lane_centering_cost": 3, "action_reward": -0.20,
     "promote_threshold": 850.0},

    {"name": "L04 Solo Precision",
     "other_vehicles": 0, "duration": 200,
     "collision_reward":  -6, "lane_centering_cost": 4, "action_reward": -0.20,
     "promote_threshold": 1100.0},

    {"name": "L05 Solo Endurance",
     "other_vehicles": 0, "duration": 250,
     "collision_reward":  -6, "lane_centering_cost": 5, "action_reward": -0.25,
     "promote_threshold": 1300.0},

    # === PHASE 2: 1 vehicle ==================================================
    {"name": "L06 First Contact",
     "other_vehicles": 1, "duration": 150,
     "collision_reward":  -6, "lane_centering_cost": 3, "action_reward": -0.20,
     "promote_threshold": 650.0},

    {"name": "L07 Overtaking",
     "other_vehicles": 1, "duration": 200,
     "collision_reward":  -7, "lane_centering_cost": 4, "action_reward": -0.25,
     "promote_threshold": 900.0},

    {"name": "L08 Path Following",
     "other_vehicles": 1, "duration": 250,
     "collision_reward":  -8, "lane_centering_cost": 4, "action_reward": -0.30,
     "promote_threshold": 1100.0},

    {"name": "L09 1v1 Pressure",
     "other_vehicles": 1, "duration": 300,
     "collision_reward":  -8, "lane_centering_cost": 5, "action_reward": -0.30,
     "promote_threshold": 1350.0},

    # === PHASE 3: 2-3 vehicles ===============================================
    {"name": "L10 Light Traffic",
     "other_vehicles": 2, "duration": 200,
     "collision_reward":  -8, "lane_centering_cost": 4, "action_reward": -0.30,
     "promote_threshold": 750.0},

    {"name": "L11 Slalom",
     "other_vehicles": 2, "duration": 250,
     "collision_reward":  -9, "lane_centering_cost": 5, "action_reward": -0.35,
     "promote_threshold": 950.0},

    {"name": "L12 Moderate Traffic",
     "other_vehicles": 3, "duration": 250,
     "collision_reward":  -9, "lane_centering_cost": 5, "action_reward": -0.35,
     "promote_threshold": 900.0},

    {"name": "L13 Evasion",
     "other_vehicles": 3, "duration": 300,
     "collision_reward": -10, "lane_centering_cost": 6, "action_reward": -0.40,
     "promote_threshold": 1050.0},

    # === PHASE 4: 4-5 vehicles ===============================================
    {"name": "L14 Close Racing",
     "other_vehicles": 4, "duration": 300,
     "collision_reward": -10, "lane_centering_cost": 6, "action_reward": -0.40,
     "promote_threshold": 950.0},

    {"name": "L15 Dense Traffic",
     "other_vehicles": 4, "duration": 350,
     "collision_reward": -10, "lane_centering_cost": 6, "action_reward": -0.45,
     "promote_threshold": 1150.0},

    {"name": "L16 Survival",
     "other_vehicles": 5, "duration": 300,
     "collision_reward": -11, "lane_centering_cost": 7, "action_reward": -0.45,
     "promote_threshold": 850.0},

    {"name": "L17 Dominance",
     "other_vehicles": 5, "duration": 350,
     "collision_reward": -11, "lane_centering_cost": 7, "action_reward": -0.50,
     "promote_threshold": 1000.0},

    # === PHASE 5: Elite ======================================================
    {"name": "L18 Elite",
     "other_vehicles": 5, "duration": 400,
     "collision_reward": -12, "lane_centering_cost": 8, "action_reward": -0.50,
     "promote_threshold": 1100.0},

    {"name": "L19 Master",
     "other_vehicles": 5, "duration": 450,
     "collision_reward": -12, "lane_centering_cost": 8, "action_reward": -0.55,
     "promote_threshold": 1150.0},

    {"name": "L20 Champion",
     "other_vehicles": 5, "duration": 500,
     "collision_reward": -12, "lane_centering_cost": 8, "action_reward": -0.60,
     "promote_threshold": float("inf")},
]

# Shared obs/action config — show_trajectories/render_agent disabled
# to avoid wasting CPU when rendering is OFF.
OBS_ACTION_CONFIG = {
    "observation": {
        "type": "Kinematics",
        "vehicles_count": N_VEHICLES,  # ego + 5 others
        # "presence" = 1 if slot is occupied, 0 if empty.
        # Without it, an empty slot (zeros) is indistinguishable from a real vehicle at distance 0.
        "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
        "absolute": False,
        "normalize": True,
        "order": "sorted",
    },
    # 9 actions: 3 lateral x 3 longitudinal (brake/neutral/accelerate)
    "action": {
        "type": "DiscreteAction",
        "longitudinal": True,
        "lateral": True,
        "actions_per_axis": 3,
    },
    "simulation_frequency": 15,
    "policy_frequency": 5,
    "controlled_vehicles": 1,
    # Target speed: max reward between 25 and 35 m/s
    "reward_speed_range": [20, 35],
    "high_speed_reward": 1.0,
    "on_road_reward": 1.0,        # bonus per step without crash = survival rewarded
    "show_trajectories": False,
    "render_agent": False,
    "screen_width": 800,
    "screen_height": 800,
    "centering_position": [0.5, 0.5],
    "scaling": 5.5,
}

EVAL_SCENARIOS: list[dict] = [
    {"name": "Eval Solo",          "other_vehicles": 0, "duration": 200},
    {"name": "Eval 1 Vehicle",     "other_vehicles": 1, "duration": 200},
    {"name": "Eval 2 Vehicles",    "other_vehicles": 2, "duration": 200},
    {"name": "Eval 3 Vehicles",    "other_vehicles": 3, "duration": 200},
    {"name": "Eval 4 Vehicles",    "other_vehicles": 4, "duration": 200},
    {"name": "Eval 5 Vehicles",    "other_vehicles": 5, "duration": 200},
    {"name": "Eval Dense Short",   "other_vehicles": 5, "duration": 100},
    {"name": "Eval Dense Long",    "other_vehicles": 5, "duration": 400},
    {"name": "Eval 3v Long",       "other_vehicles": 3, "duration": 400},
]

METRICS_FILE   = "training_metrics.csv"
METRICS_HEADER = ["timestamp", "step", "episode", "level", "level_name",
                  "reward", "best_reward", "epsilon", "recovery"]


# ── Curriculum wrapper ────────────────────────────────────────────────────────
class CurriculumRacetrackEnv(gym.Wrapper):
    """
    racetrack-v0 wrapper with 20-level curriculum.
    SubprocVecEnv-compatible (no shared global state).
    Each env progresses independently — diversity of experiences.

    Observation: OBS_DIM = 162 = 6 vehicles x 9 features x 3 frames
      - 9 features = 7 original + x_pred (x+vx) + y_pred (y+vy)
      - 3 stacked frames = implicit history to detect acceleration

    Promotion: sliding mean >= promote_threshold.
    """

    PROMOTE_WINDOW    = 150  # long-term consistency required
    STUCK_WINDOW      = 150
    STUCK_THRESHOLD   = 1500  # very patient before recovery
    STUCK_RATIO       = 0.18  # recovery only if truly catastrophic
    RECOVERY_COOLDOWN = 400   # long cooldown between two recoveries
    RANDOM_SPAWN      = True   # set False to disable (debug)

    def __init__(self, render_mode=None):
        lvl0 = LEVELS[0]
        init_config = {
            **OBS_ACTION_CONFIG,
            "other_vehicles":      lvl0["other_vehicles"],
            "duration":            lvl0["duration"],
            "collision_reward":    lvl0["collision_reward"],
            "lane_centering_cost": lvl0["lane_centering_cost"],
            "action_reward":       lvl0["action_reward"],
        }
        if render_mode:
            init_config["show_trajectories"] = True
            init_config["render_agent"] = True
        base = gym.make("racetrack-v0", render_mode=render_mode, config=init_config)
        super().__init__(base)

        # Override obs space: highway-env returns (N_VEHICLES, N_RAW_FEAT),
        # we produce (OBS_DIM,) after enhancement + frame stacking.
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )

        self.current_level: int = 0
        self._episode: int = 0
        self._episode_reward: float = 0.0
        self._promote_buf: deque = deque(maxlen=self.PROMOTE_WINDOW)
        self._stuck_buf:   deque = deque(maxlen=self.STUCK_WINDOW)
        self._episodes_on_level: int = 0
        self._episodes_since_recovery: int = self.RECOVERY_COOLDOWN
        self.recovery_requested: bool = False
        self._prev_long: float | None = None
        self._prev_lane = None

        # Frame buffer: deque of N_STACK flat vectors (N_VEHICLES*N_FEATURES,)
        zero = np.zeros(N_VEHICLES * N_FEATURES, dtype=np.float32)
        self._obs_buffer: deque = deque(
            [zero.copy() for _ in range(N_STACK)], maxlen=N_STACK
        )

    # ── Observation preprocessing ─────────────────────────────────────────────
    def _enhance(self, raw: np.ndarray) -> np.ndarray:
        """
        raw: (N_VEHICLES, N_RAW_FEAT) from highway-env
        Appends x_pred = x+vx and y_pred = y+vy -> (N_VEHICLES, N_FEATURES)
        Returns flat vector (N_VEHICLES * N_FEATURES,).
        Feature indices: presence=0, x=1, y=2, vx=3, vy=4, cos_h=5, sin_h=6
        """
        x_pred = (raw[:, 1] + raw[:, 3]).reshape(-1, 1)
        y_pred = (raw[:, 2] + raw[:, 4]).reshape(-1, 1)
        return np.concatenate([raw, x_pred, y_pred], axis=1).flatten().astype(np.float32)

    def _stack(self) -> np.ndarray:
        """Concatenates N_STACK frames -> (OBS_DIM,)."""
        return np.concatenate(list(self._obs_buffer), axis=0)

    # ── Gymnasium API ─────────────────────────────────────────────────────────
    def _apply_level(self, idx: int) -> None:
        lvl = LEVELS[idx]
        self.env.unwrapped.configure({
            "other_vehicles":      lvl["other_vehicles"],
            "duration":            lvl["duration"],
            "collision_reward":    lvl["collision_reward"],
            "lane_centering_cost": lvl["lane_centering_cost"],
            "action_reward":       lvl["action_reward"],
        })
        self.current_level = idx

    def reset(self, **kwargs):
        if self._episode > 0:
            self._on_episode_end()
        self._episode += 1
        self._episode_reward = 0.0

        raw, info = self.env.reset(**kwargs)

        # ── Random spawn across the full circuit (anti-memorization) ─────────
        # On a fixed circuit the model can learn a "lookup table"
        # track_position -> action instead of understanding local geometry.
        # By randomizing the start point, each episode begins at a different
        # location -> the model MUST react to what it sees, not what it expects.
        if self.RANDOM_SPAWN and self.current_level >= 3:
            try:
                unwrapped = self.env.unwrapped
                vehicle   = unwrapped.controlled_vehicles[0]
                network   = unwrapped.road.network

                all_lanes = [
                    (f, t, i)
                    for f, to_dict in network.graph.items()
                    for t, lane_dict in to_dict.items()
                    for i in lane_dict
                ]
                from_node, to_node, lane_id = random.choice(all_lanes)
                lane = network.get_lane((from_node, to_node, lane_id))

                lon = random.uniform(5.0, max(lane.length - 5.0, 6.0))
                vehicle.position   = np.array(lane.position(lon, 0))
                vehicle.heading    = lane.heading_at(lon)
                vehicle.speed      = random.uniform(15.0, 25.0)
                vehicle.lane_index = (from_node, to_node, lane_id)
                vehicle.lane       = lane

                raw = unwrapped.observation_type.observe()
            except Exception:
                pass   # Fallback: default highway-env reset position
        # ─────────────────────────────────────────────────────────────────────

        enhanced = self._enhance(raw)

        # First frame: fill the buffer with the same obs (no history yet)
        self._obs_buffer = deque(
            [enhanced.copy() for _ in range(N_STACK)], maxlen=N_STACK
        )

        info["level"] = self.current_level
        info["level_name"] = LEVELS[self.current_level]["name"]
        self._prev_long = None
        self._prev_lane = None
        return self._stack(), info

    def step(self, action):
        raw, reward, terminated, truncated, info = self.env.step(action)

        vehicle = self.env.unwrapped.vehicle

        # ── Progress reward along the circuit ─────────────────────────────────
        # The track is made of short segments (~50-80 m each).
        # We measure longitudinal distance traveled in the current segment.
        # When the vehicle changes segment (vehicle.lane_index changes), we
        # reset _prev_long to None to avoid an erroneous delta at the boundary.
        # We lose one step of bonus at each transition, which is negligible.
        #   - coefficient 0.18: ~1.0 bonus/step at 30 m/s (speed*0.2s*0.18=1.08)
        try:
            curr_lane = vehicle.lane_index
            long, _ = vehicle.lane.local_coordinates(vehicle.position)
            if self._prev_long is not None and self._prev_lane == curr_lane:
                delta = long - self._prev_long
                # Rewards forward progress AND penalizes backward movement on the same segment.
                # Symmetric: +1m = +0.18, -1m = -0.18.
                # Prevents oscillation (advance/retreat slowly = net reward = 0).
                reward += delta * 0.18
            self._prev_long = long
            self._prev_lane = curr_lane
        except Exception:
            pass

        # ── Penalize low speed and reverse driving ────────────────────────────
        # Without this, the agent can stop (speed==0) and keep collecting
        # on_road_reward=1.0/step indefinitely — degenerate "parking" policy.
        vehicle_speed = vehicle.speed
        if vehicle_speed < 0:
            reward -= 1.5 + abs(vehicle_speed) * 0.05
        elif vehicle_speed < 8:
            reward -= (8 - vehicle_speed) * 0.12

        enhanced = self._enhance(raw)
        self._obs_buffer.append(enhanced)

        self._episode_reward += float(reward)
        info["level"] = self.current_level
        info["level_name"] = LEVELS[self.current_level]["name"]
        return self._stack(), reward, terminated, truncated, info

    def _on_episode_end(self) -> None:
        r = self._episode_reward
        self._promote_buf.append(r)
        self._stuck_buf.append(r)
        self._episodes_on_level += 1
        self._episodes_since_recovery += 1

        lvl = LEVELS[self.current_level]

        if len(self._promote_buf) >= self.PROMOTE_WINDOW:
            arr   = np.array(self._promote_buf)
            mean_r = float(np.mean(arr))
            p10_r  = float(np.percentile(arr, 10))  # worst 10% of episodes
            p25_r  = float(np.percentile(arr, 25))  # first quartile
            thr    = lvl["promote_threshold"]
            # Triple promotion condition:
            #   1. mean >= threshold      (overall performance)
            #   2. p10 >= 30% of threshold  (even worst episodes are acceptable)
            #   3. p25 >= 50% of threshold  (solid first quartile)
            # Cannot promote with frequent crashes.
            if (mean_r >= thr
                    and p10_r >= thr * 0.30
                    and p25_r >= thr * 0.50
                    and self.current_level < len(LEVELS) - 1):
                next_idx = self.current_level + 1
                print(f"[PROMOTION] L{self.current_level + 1} -> L{next_idx + 1}"
                      f"  (mean={mean_r:.1f}  p10={p10_r:.1f}  p25={p25_r:.1f}"
                      f"  threshold={thr:.1f})")
                self._apply_level(next_idx)
                self._episodes_on_level = 0
                self._promote_buf.clear()
                self._stuck_buf.clear()
                self._episodes_since_recovery = self.RECOVERY_COOLDOWN
                return

        if (
            self.current_level >= 2          # no recovery on L01/L02
            and len(self._stuck_buf) >= self.STUCK_WINDOW
            and self._episodes_on_level >= self.STUCK_THRESHOLD
            and self._episodes_since_recovery >= self.RECOVERY_COOLDOWN
        ):
            mean_r = float(np.mean(self._stuck_buf))
            if mean_r < lvl["promote_threshold"] * self.STUCK_RATIO:
                self.recovery_requested = True
                self._episodes_on_level = 0
                self._episodes_since_recovery = 0
                print(f"[RECOVERY] L{self.current_level + 1} stuck (mean={mean_r:.1f})")


# ── Factory for SubprocVecEnv (must be picklable, no lambdas) ─────────────────
def _make_env_fn(render_mode=None):
    def _init():
        return CurriculumRacetrackEnv(render_mode=render_mode)
    return _init


# ── Callback: CSV logging + best model ───────────────────────────────────────
class CurriculumCallback(BaseCallback):
    def __init__(self, best_model_path: str = "best_car_model",
                 total_timesteps: int = 15_000_000,
                 initial_level: int = 0,
                 verbose: int = 1) -> None:
        super().__init__(verbose)
        self.best_model_path = best_model_path
        self.best_reward: float = -1e9
        self._total_episodes: int = 0
        self._total_timesteps = total_timesteps
        # Adaptive entropy — performance-ratio entropy (OpenAI Five / curriculum RL)
        # initial_level > 0 when reloading a checkpoint: avoids treating an
        # already-trained model as a beginner (ent_max too high -> crashes).
        self._max_level_seen: int = initial_level
        self._ent_step_start: int = 0
        # Two windows for PD signal (position + trend/velocity)
        self._rew_short: deque = deque(maxlen=10)   # reactive  — short EMA
        self._rew_long:  deque = deque(maxlen=60)   # big picture — long EMA

        write_header = not os.path.exists(METRICS_FILE)
        self._csv = open(METRICS_FILE, "a", newline="", encoding="utf-8")
        self._writer = csv.writer(self._csv)
        if write_header:
            self._writer.writerow(METRICS_HEADER)

    def _on_step(self) -> bool:
        # ── Warm restart on new level ─────────────────────────────────────────
        # When a new max level is reached, record the moment so that the
        # perf/threshold ratio resets to 0 (empty buffer -> ent_max).
        for info in self.locals.get("infos", []):
            lvl = info.get("level", 0)
            if lvl > self._max_level_seen:
                self._max_level_seen = lvl
                self._ent_step_start = self.n_calls
                self._rew_short.clear()
                self._rew_long.clear()
                break

        # ── Collect finished episodes ─────────────────────────────────────────
        for info in self.locals.get("infos", []):
            ep_info = info.get("episode")
            if ep_info is None:
                continue
            ep_r = float(ep_info["r"])
            self._rew_short.append(ep_r)
            self._rew_long.append(ep_r)

        # ── Performance-ratio entropy (OpenAI Five / curriculum RL) ──────────
        # ent_target = ent_min + (ent_max - ent_min) * (1 - perf_ratio)
        #   perf_ratio = clip(mean_reward / promote_threshold, 0, 1)
        #   -> score far from threshold: ent near ent_max  (exploration)
        #   -> score near threshold: ent near ent_min      (exploitation)
        # ent_max decreases with level (solid policy at high levels).
        # EMA smoothing alpha=0.005: reacts in ~200 steps, no oscillations.
        level_ratio = self._max_level_seen / max(1, len(LEVELS) - 1)  # [0, 1]
        ent_max     = 0.008 * (1.0 - level_ratio) + 0.003             # [0.011, 0.003]
        ent_min     = 0.001
        threshold   = LEVELS[self._max_level_seen]["promote_threshold"]

        if threshold == float("inf") or len(self._rew_short) == 0:
            ent_target = ent_min
        else:
            mean_r     = float(np.mean(self._rew_short))
            perf_ratio = float(np.clip(mean_r / threshold, 0.0, 1.0))

            # Trend signal (derivative): short_ema vs long_ema
            # trend > 0 => improving  => reduce entropy (exploit)
            # trend < 0 => regressing => increase entropy (explore)
            if len(self._rew_long) >= 10:
                short_mean = mean_r
                long_mean  = float(np.mean(self._rew_long))
                trend      = (short_mean - long_mean) / max(1.0, abs(threshold))
                trend_boost = float(np.clip(trend * 3.0, -0.3, 0.3))
            else:
                trend_boost = 0.0

            ent_target = ent_min + (ent_max - ent_min) * float(
                np.clip(1.0 - perf_ratio - trend_boost, 0.0, 1.0)
            )

        alpha = 0.005
        self.model.ent_coef = float(
            (1.0 - alpha) * float(self.model.ent_coef) + alpha * ent_target
        )

        # infos is a list (one per env)
        for info in self.locals.get("infos", []):
            ep_info = info.get("episode")
            if ep_info is None:
                continue

            self._total_episodes += 1
            ep_r  = float(ep_info["r"])
            level = info.get("level", 0)
            eps   = float(self.model.ent_coef)

            if self.verbose:
                print(f"  step {self.n_calls:>8,} | L{level + 1:02d} {LEVELS[level]['name']:<26s}"
                      f" | reward={ep_r:7.1f} | best={self.best_reward:7.1f}")

            if ep_r > self.best_reward:
                self.best_reward = ep_r
                self.model.save(self.best_model_path)
                # Save VecNormalize stats alongside the best model
                if hasattr(self.training_env, "save"):
                    self.training_env.save(self.best_model_path + "_vecnorm.pkl")
                if self.verbose:
                    print(f"  [BEST] {ep_r:.1f} -> {self.best_model_path}.zip")

            self._writer.writerow([
                time.time(), self.n_calls, self._total_episodes,
                level, LEVELS[level]["name"],
                round(ep_r, 3), round(self.best_reward, 3),
                round(eps, 4), 0,
            ])
            self._csv.flush()

        return True

    def _on_training_end(self) -> None:
        self._csv.close()


# ── Final evaluation ──────────────────────────────────────────────────────────
def run_evaluation(model_path: str, n_episodes: int = 10, render: bool = False) -> None:
    render_mode = "human" if render else None
    print("\n" + "="*65)
    print(f"FINAL EVALUATION  ({n_episodes} episodes per scenario)")
    print("="*65)

    from stable_baselines3.common.vec_env import DummyVecEnv

    for scenario in EVAL_SCENARIOS:
        # Use CurriculumRacetrackEnv for the same preprocessing as training
        def _make_eval(s=scenario, rm=render_mode):
            env = CurriculumRacetrackEnv(render_mode=rm)
            env.env.unwrapped.configure({
                "other_vehicles":      s["other_vehicles"],
                "duration":            s["duration"],
                "collision_reward":    -5,
                "lane_centering_cost": 4,
                "action_reward":       -0.2,
            })
            return env

        venv = DummyVecEnv([_make_eval])
        vec_norm_path = model_path + "_vecnorm.pkl"
        if os.path.exists(vec_norm_path):
            venv = VecNormalize.load(vec_norm_path, venv)
            venv.training = False   # do not update stats during eval
            venv.norm_reward = False
        model = PPO.load(model_path, env=venv)
        env = venv

        rewards, survived = [], 0
        for _ in range(n_episodes):
            obs = env.reset()
            total_r, crashed = 0.0, False
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, done, infos = env.step(action)
                total_r += float(r[0])
                if infos[0].get("terminal_observation") is not None:
                    crashed = "TimeLimit.truncated" not in infos[0]
                if done[0]:
                    break
            rewards.append(total_r)
            if not crashed:
                survived += 1

        env.close()
        print(f"  {scenario['name']:<24s} | mean={statistics.mean(rewards):7.1f}"
              f"  min={min(rewards):7.1f}  max={max(rewards):7.1f}"
              f"  survival={survived/n_episodes*100:5.1f}%")

    print("="*65)


# ── Entry point ───────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render",      action="store_true")
    parser.add_argument("--timesteps",   type=int, default=15_000_000)
    parser.add_argument("--load",        type=str, default="best_car_model")
    parser.add_argument("--eval-only",   action="store_true")
    parser.add_argument("--eval-eps",    type=int, default=10)
    parser.add_argument("--n-envs",      type=int, default=12,
                        help="Number of parallel envs (reduce if RAM is insufficient)")
    parser.add_argument("--checkpoint-freq", type=int, default=200_000)
    args = parser.parse_args()

    if args.eval_only:
        if not os.path.exists(args.load + ".zip"):
            print(f"[ERROR] Model not found: {args.load}.zip")
            return
        run_evaluation(args.load, n_episodes=args.eval_eps, render=args.render)
        return

    # ── Build environments ────────────────────────────────────────────────────
    if args.render:
        n_envs = 1
        env = VecMonitor(SubprocVecEnv([_make_env_fn(render_mode="human")]))
    else:
        n_envs = args.n_envs
        env = VecMonitor(SubprocVecEnv([_make_env_fn() for _ in range(n_envs)]))

    # VecNormalize: online normalization of obs and rewards (running mean/variance)
    # Critical for PPO: stabilizes gradients, 2-3x faster convergence
    vec_norm_path = args.load + "_vecnorm.pkl"
    if os.path.exists(vec_norm_path):
        env = VecNormalize.load(vec_norm_path, env)
        env.training = True
        env.norm_reward = True
        print(f"[INFO] VecNormalize loaded: {vec_norm_path}")
    else:
        env = VecNormalize(env, norm_obs=True, norm_reward=True,
                           clip_obs=10.0, clip_reward=10.0)

    print(f"[INFO] {n_envs} parallel envs")

    # ── PPO model ─────────────────────────────────────────────────────────────
    best_zip = args.load + ".zip"
    if os.path.exists(best_zip):
        model = PPO.load(args.load, env=env)
        # Exploration boost on resume: saved policy may be degenerate
        # (e.g. "parking") with residual ent_coef=0.001. Reset to 0.008
        # to force re-exploration of forward driving.
        model.ent_coef = 0.002
        print(f"[INFO] Checkpoint loaded: {best_zip}  |  ent_coef reset to 0.002")
    else:
        model = PPO(
            policy="MlpPolicy",
            env=env,

            # ── Collection ────────────────────────────────────────────────
            # 2048 * 12 envs = 24,576 transitions per update
            n_steps=2048,

            # ── Learning ──────────────────────────────────────────────────
            batch_size=1024,        # 24,576 transitions / 1024 = 24 minibatches per epoch
            n_epochs=10,
            learning_rate=lambda p: max(1e-5, 3e-4 * p),
            # gamma=0.99 is critical: at 0.95 with 500 steps, 0.95^500~=0, agent is myopic
            # at 0.99 the effective horizon is ~100 steps, agent can plan ahead
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            clip_range_vf=0.2,

            # ── Regularization ────────────────────────────────────────────
            # ent_coef managed dynamically by CurriculumCallback (0.011->0.001)
            ent_coef=0.011,
            vf_coef=0.5,
            max_grad_norm=0.5,

            # ── Network ───────────────────────────────────────────────────
            # VehicleEncoder: processes each vehicle with shared weights
            # -> better inductive bias than flat MLP on 35 features
            policy_kwargs={
                "features_extractor_class": VehicleEncoder,
                "features_extractor_kwargs": {"features_dim": 128},
                "net_arch": dict(pi=[256, 128], vf=[256, 128]),
                "ortho_init": True,
            },

            normalize_advantage=True,
            verbose=0,
            # MlpPolicy: inference on small batch (12 envs) is faster without GPU transfer overhead
            # SB3 explicitly recommends this for MLP policies (not CNN)
            device="cpu",
        )
        print("[INFO] New PPO model created.")

    # torch.compile requires Triton (Linux/WSL only, not supported on native Windows)
    # Disabled cleanly to avoid crash on first forward pass.
    import torch._dynamo
    torch._dynamo.config.suppress_errors = True

    device = next(model.policy.parameters()).device
    print(f"[INFO] Device: {device}  |  Steps: {args.timesteps:,}  |  Levels: {len(LEVELS)}")

    # If resuming from checkpoint, initialize _max_level_seen to 10:
    # ent_max = 0.008*(1-10/19)+0.003 = 0.0068 instead of 0.011 from cold.
    # Avoids random crashes caused by entropy too high on a model
    # that already knows the track.
    # initial_level=16 -> ent_max=0.0042, close to what the model had at L19.
    cb_initial_level = 16 if os.path.exists(best_zip) else 0
    curriculum_cb = CurriculumCallback(best_model_path=args.load,
                                       total_timesteps=args.timesteps,
                                       initial_level=cb_initial_level,
                                       verbose=1)
    checkpoint_cb = CheckpointCallback(
        save_freq=args.checkpoint_freq // n_envs,
        save_path="./checkpoints/",
        name_prefix="racetrack_ppo",
        verbose=0,
    )

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[curriculum_cb, checkpoint_cb],
            reset_num_timesteps=False,
        )
    except (KeyboardInterrupt, SystemExit):
        print("[INFO] Training interrupted.")

    model.save(args.load)
    # Save normalization stats (required for eval and resuming)
    env.save(args.load + "_vecnorm.pkl")
    print(f"[DONE] Final model saved -> {args.load}.zip + {args.load}_vecnorm.pkl")
    env.close()

    if os.path.exists(args.load + ".zip"):
        run_evaluation(args.load, n_episodes=args.eval_eps, render=False)


if __name__ == "__main__":
    main()
