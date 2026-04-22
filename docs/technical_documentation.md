# Technical Documentation - AI Racing Curriculum Project

## 1. Overview
This project trains an autonomous car agent in `racetrack-v0` (highway-env) using Proximal Policy Optimization (PPO). The agent learns progressively through a curriculum of 20 levels with increasing traffic density and episode duration. Training uses 12 parallel environments and a structured neural network inspired by Tesla FSD architecture principles.

The project also contains a standalone 2D custom environment (`env.py`) for experimentation with simpler DQN-style training.

## 2. Goals
- Learn robust driving behavior from kinematic observations
- Generalize across increasing traffic density (0 to 5 vehicles)
- Complete the full 20-level curriculum in a single long training run
- Evaluate on 9 unseen scenarios at the end of training

## 3. Stack
- Python 3.11
- `highway-env >= 1.8` — racetrack simulation environment
- `stable-baselines3 >= 2.3.2` — PPO implementation
- `torch >= 2.0` — neural network backend (CPU inference, see section 6)
- `numpy >= 1.24`

## 4. Architecture

### 4.1 VehicleEncoder (custom feature extractor)

**Observation pipeline:**
```
highway-env raw (6 veh x 7 feat)
  -> _enhance() : append x_pred (x+vx), y_pred (y+vy)  ->  (6 x 9)
  -> frame buffer : stack 3 frames                       ->  (162,)
```

**Encoder:**
```
obs (162,) = 6 vehicles x 9 features x 3 frames
  -> reshape (b, 3, 6, 9)
  -> permute  (b, 6, 3, 9)
  -> reshape  (b, 6, 27)     [per vehicle: 9 feat x 3 timesteps]

  slot 0 (ego)  -> ego_encoder  [27->64->64]   dedicated weights
  slots 1-5     -> per_vehicle  [27->64->64]   SHARED weights

  importance weighting:
    Linear(64->1) per vehicle -> softmax -> weighted average
    context (64,) = network focuses on the most relevant vehicle

  cat(ego_emb, context) [128] -> fusion [128->128] -> features (128,)
```

**Design rationale:**
- **Separate `ego_encoder`**: slot 0 always has `x=0, y=0` (position relative to itself) — treating it with the same weights as obstacles creates an incorrect inductive bias.
- **Shared weights on slots 1-5**: the network learns "what an obstacle is" once and applies it to all slots, generalizing better to unseen vehicle configurations.
- **`x_pred`, `y_pred`**: predicted position at t+1 (inspired by Tesla motion prediction) — the agent sees where each vehicle *will be*, not just where it *is*.
- **Frame stacking x3**: the agent observes a 3-step history, allowing implicit inference of other vehicles' acceleration without LSTM or RecurrentPPO.
- **Importance weighting**: lightweight version of Tesla-style attention — 1 linear layer, well-suited for 5 obstacles already sorted by distance.

### 4.2 Policy Network
After the feature extractor:
- Actor (pi): [256, 128] → 9 actions
- Critic (vf): [256, 128] → 1 value

Total parameters: ~180,000

### 4.3 Action Space
`DiscreteAction` with `longitudinal=True, lateral=True, actions_per_axis=3`:
9 actions = 3 lateral (left / straight / right) x 3 longitudinal (brake / neutral / accelerate)

### 4.4 Observation Space
`Kinematics` with **6 vehicles** x 9 features = **162 floats** after enhancement and stacking.

Raw features (7): `presence, x, y, vx, vy, cos_h, sin_h`
Added features (2): `x_pred = x+vx`, `y_pred = y+vy`
Stacked frames (x3): `162 = 6 x 9 x 3`

`vehicles_count=6` covers ego + 5 others at levels 16-20. With 5, one vehicle was always invisible.

`presence` distinguishes an empty slot (0) from a real vehicle (1), preventing the network from treating zeros as a vehicle at distance 0.

## 5. Training Setup

### 5.1 Parallel Environments
12 `SubprocVecEnv` environments run simultaneously. Each progresses through the curriculum independently, providing diverse experiences. Preprocessing (enhancement + frame stacking) happens inside `CurriculumRacetrackEnv`, not in a separate wrapper — fully compatible with SubprocVecEnv.

### 5.2 VecNormalize
Online normalization of observations and rewards (running mean/variance). Critical for PPO stability when reward scales vary significantly across curriculum levels.
- `clip_obs=10.0`, `clip_reward=10.0`
- Stats saved alongside the model (`best_car_model_vecnorm.pkl`)

### 5.3 PPO Hyperparameters
| Parameter | Value | Reason |
|---|---|---|
| `n_steps` | 2048 | 2048 x 12 = 24,576 transitions/update |
| `batch_size` | 1024 | 24 minibatches per epoch |
| `n_epochs` | 10 | Reuse each batch 10x |
| `learning_rate` | 3e-4 → 1e-5 (linear) | Decays but keeps a floor — model keeps learning at the end of training |
| `gamma` | 0.99 | Effective horizon ~100 steps (~20s at 5 decisions/s) |
| `gae_lambda` | 0.95 | Bias-variance tradeoff for advantage estimates |
| `clip_range` | 0.2 | Standard PPO clipping |
| `ent_coef` | curriculum-aware (see §7.4) | Exploration adapted to current level |
| `device` | cpu | MlpPolicy inference on small batches is faster without GPU transfer overhead |

## 6. Device Choice
PPO with MlpPolicy runs faster on CPU than GPU for this setup. At each step, 12 observations (12 x 162 floats) are sent for inference. GPU kernel launch overhead (~0.1ms) exceeds actual compute time (~0.01ms). Gradient updates (batch_size=1024) would benefit from GPU but are infrequent (every 24,576 steps). Net result: CPU is faster overall for this setup.

## 7. Curriculum Learning

### 7.1 20 Levels
| Phase | Levels | Vehicles | Duration |
|---|---|---|---|
| Solo | L01-L05 | 0 | 80-250 steps |
| 1 vehicle | L06-L09 | 1 | 150-300 steps |
| 2-3 vehicles | L10-L13 | 2-3 | 200-300 steps |
| 4-5 vehicles | L14-L17 | 4-5 | 300-350 steps |
| Elite | L18-L20 | 5 | 400-500 steps |

### 7.2 Promotion
Each environment maintains a sliding window of the last 30 episode rewards. When the mean exceeds the level's `promote_threshold`, the environment advances to the next level independently of the others.

### 7.3 Recovery
If an environment stays on the same level for **300+ episodes** and the mean reward over the last 100 episodes is below 35% of the promotion threshold, a recovery is triggered. Cooldown between two recoveries: **150 episodes**.

### 7.4 Curriculum Entropy Schedule
Entropy is not a simple global decay — it adapts to curriculum progression:

- At each new max level reached: **partial boost** (ent_coef × 2, capped)
- The boost ceiling decreases with level (level 0 → 0.011, level 19 → 0.003)
- Between boosts: linear decay toward 0.001

Rationale: at high levels, the base policy is solid — there is no need to re-explore aggressively. At level 5 (first other vehicle), more exploration is needed than at level 18 where only fine-tuning matters.

## 8. Reward Design
Per-step reward combines:
- `high_speed_reward=1.0` — reward for speed in range [20, 35] m/s
- `on_road_reward=1.0` — bonus for staying on track each step
- `lane_centering_cost` — penalty for deviation from lane center (increases with level)
- `collision_reward` — strong negative on crash (increases with level, -3 to -12)
- `action_reward` — small penalty for large actions (increases with level)
- **Reverse driving penalty**: `-1.5 - |speed| * 0.05` when `vehicle.speed < 0` — prevents the agent from exploiting `on_road_reward` by driving backwards

## 9. Checkpointing
- `best_car_model.zip` — saved whenever a new best episode reward is achieved
- `best_car_model_vecnorm.pkl` — VecNormalize stats saved alongside
- `checkpoints/racetrack_ppo_*` — periodic checkpoints every 200,000 steps
- `training_metrics.csv` — per-episode log (step, level, reward, best_reward, entropy)

## 10. Evaluation
After training, `run_evaluation()` tests the model on 9 fixed scenarios. The evaluation environment uses `CurriculumRacetrackEnv` to guarantee the same preprocessing as training (enhancement + stacking).

| Scenario | Vehicles | Duration |
|---|---|---|
| Solo | 0 | 200 |
| 1-5 vehicles | 1-5 | 200 |
| Dense short | 5 | 100 |
| Dense long | 5 | 400 |
| 3v long | 3 | 400 |

Metrics reported: mean reward, min, max, survival rate.

## 11. env.py — Custom 2D Environment
Standalone alternative environment for DQN experimentation, independent of highway-env.

**Observation (7D)**: `sensors[0..4]` (wall distances), `alignment` (heading/tangent cosine), `center_norm` (distance from road center)

**Actions**: Discrete(3) — left / straight / right. Speed is constant (~5 px/step, no longitudinal control).

**Bugs fixed:**
- `wall_mask[px, py]` → `wall_mask[py, px]` (NumPy is row-major: index is [y, x])
- Reward hacking: `center_reward` and `align_reward` bonuses only apply when `delta > 0` (agent is actually moving forward). Previously the agent could farm rewards by staying still.
- `safety_override` disabled by default (`use_safety_override=False`) — the agent must learn wall avoidance through RL, not hardcoded rules
- `self.angle %= 360.0` at each step — prevents floating point precision loss over long training runs

## 12. Run Instructions
```bash
# Full training (15M steps, 12 parallel envs)
python train.py --timesteps 15000000

# Resume from checkpoint
python train.py --timesteps 15000000 --load best_car_model

# Evaluation only
python train.py --eval-only --render

# Live dashboard (separate terminal)
python dashboard.py
```

## 13. Known Constraints
- `racetrack-v0` is a closed circuit, not a road network
- Other vehicles use simple rule-based behavior (IDM/MOBIL)
- `torch.compile` disabled on Windows (requires Triton/Linux)
- 15M steps reaches approximately L12-L15; L20 mastery requires ~50-100M steps
- Existing `.zip` checkpoints are incompatible with the new architecture (obs 162D vs previous) — training must restart from scratch
