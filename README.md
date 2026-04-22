<div align="center">

# 🏎️ PPO Racetrack — Curriculum Reinforcement Learning

**An autonomous racing agent that learns to drive from zero, one challenge at a time.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-2.3+-00C244?style=flat-square)](https://stable-baselines3.readthedocs.io)
[![highway-env](https://img.shields.io/badge/highway--env-1.8+-blue?style=flat-square)](https://highway-env.farama.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

<br/>

*Trained entirely on CPU · 12 parallel environments · 5,000–8,000 steps/sec*

</div>

---

## What is this?

This project trains a PPO agent to race autonomously on a closed circuit using **curriculum learning** — a training strategy borrowed from human pedagogy.

Instead of throwing the agent into chaotic traffic from day one, it starts alone on an empty track and earns its way up through **20 progressively harder levels**. Each promotion requires sustained, consistent performance — not just luck.

The result is an agent that genuinely learns to drive: it avoids walls, stays in its lane, overtakes opponents, and survives dense 5-car traffic.

```
Level 1 — Empty track, short episode     →  learn to stay on the road
Level 6 — First opponent appears         →  learn to yield and overtake
Level 12 — Three vehicles, longer run    →  learn to anticipate and plan
Level 20 — Five vehicles, 500 steps      →  master-level racing
```

---

## Key Features

| | |
|---|---|
| 🧠 **Custom VehicleEncoder** | Per-vehicle shared weights + soft attention, Tesla FSD-inspired |
| 📈 **Adaptive entropy** | Exploration automatically scales with curriculum difficulty |
| 🔄 **Auto promotion & recovery** | Triple-condition promotion · automatic fallback if stuck |
| ⚡ **12 parallel envs** | SubprocVecEnv · ~5,000–8,000 steps/sec on CPU |
| 📊 **Live dashboard** | Real-time reward curves, entropy, per-level stats |
| 🎯 **Motion-aware features** | Predicted t+1 positions `(x+vx, y+vy)` fed to the network |

---

## Live Dashboard

While training runs, launch the dashboard in a second terminal:

```bash
python dashboard.py
```

It reads `training_metrics.csv` live and refreshes every 4 seconds, showing:
- Reward curve with level transition markers
- Curriculum progress bar
- Per-level mean / max / episode count table
- Adaptive entropy (ent_coef) over time

---

## Architecture

The core neural network processes each vehicle individually rather than treating the observation as a flat vector.

```
Raw observation: 6 vehicles × 7 features  (highway-env Kinematics)
                      │
              _enhance()  — append x_pred = x+vx, y_pred = y+vy
                      │
              frame stack ×3  — implicit acceleration history
                      │
              obs = (162,)  =  6 × 9 × 3
                      │
            ┌─────────┴──────────────────────────┐
            │                                    │
     ego_encoder                        per_vehicle (shared)
     [27 → 64 → 64]                    [27 → 64 → 64]
    dedicated weights              same weights for all 5 slots
            │                                    │
            │               importance score → softmax → weighted sum
            │                           context (64,)
            │                                    │
            └──────────────┬─────────────────────┘
                      cat [128]
                           │
                    fusion [128 → 128]
                           │
            ┌──────────────┴──────────────┐
     actor π [256 → 128 → 9 actions]   critic V [256 → 128 → 1]
```

**Why this design?**

- **Separate ego encoder** — the ego vehicle always has `x=0, y=0` (relative coordinates). Sharing its weights with obstacle encoders would be a wrong inductive bias.
- **Shared weights on slots 1–5** — the network learns *what an obstacle is* once and applies it to all 5 slots. Generalizes to unseen traffic configurations.
- **Importance weighting** — a single linear layer scores each vehicle and softmax-aggregates them. The agent naturally focuses on the closest threat without explicit distance features.
- **Frame stacking ×3** — gives the agent a 3-step history, enabling acceleration inference without the overhead of LSTM/RecurrentPPO.

---

## Curriculum

### 20 Levels

| Phase | Levels | Traffic | Duration | Difficulty |
|---|---|---|---|---|
| Solo | L01–L05 | 0 vehicles | 80–250 steps | ⬜⬜⬜⬜⬜ |
| First contact | L06–L09 | 1 vehicle | 150–300 steps | 🟩⬜⬜⬜⬜ |
| Light traffic | L10–L13 | 2–3 vehicles | 200–300 steps | 🟩🟩⬜⬜⬜ |
| Dense traffic | L14–L17 | 4–5 vehicles | 300–350 steps | 🟩🟩🟩⬜⬜ |
| Elite | L18–L20 | 5 vehicles | 400–500 steps | 🟩🟩🟩🟩🟩 |

### Promotion Logic

An environment advances to the next level only when **all three** conditions hold over a 150-episode window:

```
mean_reward  ≥ threshold          (overall performance)
p10_reward   ≥ 30% of threshold   (worst episodes are acceptable)
p25_reward   ≥ 50% of threshold   (solid first quartile)
```

This prevents promotion on lucky streaks. The agent must be consistently good, not just occasionally.

### Recovery

If an environment stays stuck for **1,500+ episodes** and average reward falls below 18% of the promotion threshold, it drops back one level automatically. A long cooldown (400 episodes) prevents oscillation.

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/ppo-racetrack-curriculum.git
cd ppo-racetrack-curriculum
pip install -r requirements.txt
```

> Requires **Python 3.11+**. Training runs on CPU by default (faster than GPU for this architecture — see [Technical Notes](#technical-notes)).

---

## Quick Start

```bash
# Train from scratch — 15M steps, 12 parallel envs
python train.py

# Watch a single env while training (slower)
python train.py --render

# Monitor progress in a second terminal
python dashboard.py

# Resume from a saved checkpoint
python train.py --load best_car_model

# Evaluate on 9 test scenarios
python train.py --eval-only --render

# Scale up for L20 mastery (~50-100M steps)
python train.py --timesteps 80000000 --n-envs 12
```

---

## Results

Evaluation on 9 held-out scenarios after 15M steps (~L12–L15 mastery):

| Scenario | Mean Reward | Min | Max | Survival |
|---|---:|---:|---:|---:|
| Solo | ~1,100 | — | — | ~100% |
| 1 Vehicle | ~950 | — | — | ~95% |
| 3 Vehicles | ~900 | — | — | ~85% |
| 5 Vehicles (short) | ~750 | — | — | ~75% |
| 5 Vehicles (long) | ~850 | — | — | ~70% |

> L20 Champion mastery requires ~50–100M steps. The curriculum is designed so each additional ~10M steps unlocks 1–2 new levels.

---

## Project Structure

```
ppo-racetrack-curriculum/
│
├── train.py            ← PPO training loop, VehicleEncoder, curriculum wrapper
├── env.py              ← Standalone 2D Pygame environment for DQN experiments
├── dashboard.py        ← Live training monitor (matplotlib)
├── requirements.txt
│
├── docs/
│   └── technical_documentation.md   ← Full design rationale and hyperparameter notes
│
└── .devcontainer/      ← VS Code dev container (one-click setup)
```

> **Model weights** are not stored in the repository. Train from scratch or download from [Releases](../../releases).

---

## Technical Notes

<details>
<summary><strong>Why CPU and not GPU?</strong></summary>

At each step, 12 observations (12 × 162 floats) are batched and sent for inference. GPU kernel launch overhead (~0.1ms) exceeds the actual MLP compute time (~0.01ms). Gradient updates are infrequent (every 24,576 steps). Net result: **CPU is 20–30% faster** for this exact setup. This changes if you use CNN policies or very large batches.

</details>

<details>
<summary><strong>Why PPO and not DQN?</strong></summary>

DQN runs a single environment and typically achieves ~500 steps/sec. PPO with 12 parallel `SubprocVecEnv` environments achieves **5,000–8,000 steps/sec** — a 10–16× speedup on the same hardware. For curriculum learning where millions of steps are needed, this difference is decisive.

</details>

<details>
<summary><strong>VecNormalize — what to save</strong></summary>

`VecNormalize` tracks running mean and variance of observations and rewards. These statistics **must** be saved alongside the model weights and reloaded at eval time, otherwise the policy will receive inputs on a completely different scale than it was trained on.

Always use the paired files: `best_car_model.zip` + `best_car_model_vecnorm.pkl`.

</details>

<details>
<summary><strong>Random spawn — why it matters</strong></summary>

On a fixed circuit, an agent can memorize a lookup table: *position on track → action*. Random spawn (enabled from level 3) forces the agent to react to what it actually *sees* — wall distances, vehicle positions — rather than what it *expects* at a familiar spawn point.

</details>

---

## Stack

| Library | Role |
|---|---|
| [highway-env](https://highway-env.farama.org) | `racetrack-v0` simulation environment |
| [Stable-Baselines3](https://stable-baselines3.readthedocs.io) | PPO implementation |
| [PyTorch](https://pytorch.org) | Neural network backend |
| [Gymnasium](https://gymnasium.farama.org) | RL environment API |
| [Pygame](https://pygame.org) | 2D env rendering (`env.py`) |
| [Matplotlib](https://matplotlib.org) | Live training dashboard |

---

## License

MIT — see [LICENSE](LICENSE).
