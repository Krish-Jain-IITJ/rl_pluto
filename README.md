# Multiple Obstacle Avoidance and Trajectory Tracking via Residual Reinforcement Learning on Arbitrary Control

This repository contains the implementation accompanying the paper **"Multiple Obstacle Avoidance and Trajectory Tracking via Residual Reinforcement Learning on Arbitrary Control"** by Krish Jain, Suhaib Md., and Anoop Jain (IIT Jodhpur). Paper Link : https://drive.google.com/file/d/1mBWFTVW98iaGzXZGq-V61KAF_keLS_b2/view?usp=sharing

A hybrid control architecture for unicycle robots that combines a classical Barrier Lyapunov Function (BLF) controller with an online Soft Actor-Critic (SAC) reinforcement learning agent, enabling safe and efficient multi-obstacle avoidance while tracking a circular reference trajectory.

---
<img width="1918" height="1020" alt="Screenshot 2026-05-06 194231" src="https://github.com/user-attachments/assets/9ba5aff1-0576-436c-abde-e5b9875b3054" />
## Overview

Traditional safety controllers such as Control Barrier Functions (CBF) and Barrier Lyapunov Functions (BLF) guarantee safety but tend to be overly conservative in cluttered environments, often forcing large, energy-wasting detours. Pure end-to-end RL controllers, on the other hand, lack verifiable safety guarantees and can be computationally expensive.

This project bridges the two approaches with a **residual reinforcement learning framework**:

- A nominal BLF controller provides baseline trajectory tracking.
- A SAC agent produces a residual steering correction.
- The residual is scaled using the magnitude of the nominal angular velocity.
- The combined angular velocity is clipped to the configured actuator limit.

## Mobility safety guard

The rule-based adapter guards ground-robot drive actions for forward obstacles
and bumper contact. It can stop or request a low-speed side bypass when
clear-side evidence is available.

The adapter operates independently of the SAC policy. Physical deployment
requires validated stopping distances and sensor assumptions.

<img width="352" height="327" alt="image" src="https://github.com/user-attachments/assets/5ca3d881-d3fe-49d0-a4f8-75a67759367f" />

### Key Results

| Metric | Value |
|---|---|
| Path fidelity | > 98% |
| Collision-avoidance rate | 99.96% |
| Pre-training obstacle-avoidance success rate | 100% |
| Multi-obstacle training reward improvement | ~28% over 100 episodes |

---

## Architecture
<img width="402" height="472" alt="dg3png" src="https://github.com/user-attachments/assets/02431fac-e920-4473-9cfb-c3c978d7e8e5" />

### Total Control Law

The final angular velocity command applied to the unicycle agent is:

```
ω_total = clip(ω_blf + a · (k|ω_blf| + ε), -ω_max, ω_max)

- `ω_blf` — nominal BLF steering command
- `a` — SAC action in [-1, 1]
- `k = 1.0` — residual scaling gain
- `ε = 0.01` — minimum scaling term
- `ω_max` — angular velocity limit
```

- **ω_nom(t)** — nominal steering command from the BLF/guidance vector-field controller, guaranteeing convergence to the desired circular manifold M_d.
- **Δω_res(t)** — residual correction produced by the SAC actor network.
- **σ(d_min(t))** — soft-gating function (linear ramp) that activates the RL contribution only as the agent approaches an obstacle:
  - **Nominal Mode (σ = 0):** clearance ≥ `d_trigger` — RL is fully suppressed; the BLF controller alone governs motion.
  - **Reactive Mode (0 < σ ≤ 1):** clearance < `d_trigger` — the RL agent provides a smooth corrective nudge proportional to proximity.

### Safety Set Formulation

Obstacles are modeled as points surrounded by a circular **safety set** `S` of radius `r_safe`. Any encroachment of the agent within `r_safe` is treated as a collision during training, which lets the framework generalize to arbitrarily shaped real-world obstacles bounded by the safety envelope. The buffer between the safety boundary and the physical obstacle absorbs learning errors, model uncertainty, and unexpected disturbances.
<img width="528" height="878" alt="obs_avoid_end" src="https://github.com/user-attachments/assets/81c1f361-a4df-41c6-96d9-9bd38473df6d" />

### SAC Agent

| Component | Detail |
|---|---|
| Algorithm | Soft Actor-Critic (twin-critic, maximum-entropy) |
| Actor network | [64, 64] hidden layers |
| Critic networks | [128, 128] hidden layers (twin) |
| Control frequency | 1 ms (Δt) |
| Replay buffer | 500,000 transitions (off-policy) |
| Gradient updates per step | G = 2 |
| Gradient clipping | max norm 10.0 |
| Learning rate schedule | linear decay, 3×10⁻⁴ → 1×10⁻⁵ over first 80% of training |
| Target network update | Polyak averaging, τ = 0.005 |
| Hyperparameter tuning | Optuna, 100-trial multi-objective campaign |
<img width="411" height="365" alt="image" src="https://github.com/user-attachments/assets/8d3c85b8-6025-40da-9648-782b35a0f19b" />

#### State Space (8-D, continuous)

```
s_k = [e_k, ė_k, cos(α_k), Δx₁, Δy₁, Δx₂, Δy₂, ω_{k-1}]
```

- `e_k` — radial tracking error
- `ė_k` — derivative of tracking error
- `cos(α_k)` — heading alignment indicator
- `(Δx₁, Δy₁)` — vector to the nearest obstacle in world-frame coordinates
- `(Δx₂, Δy₂)` — vector to the second obstacle in world-frame coordinates
- `ω_{k-1}` — previous angular velocity
<img width="547" height="547" alt="2obstacles" src="https://github.com/user-attachments/assets/8c8bf1b0-24ab-48eb-927c-7672f5884c3e" />
#### Action Space

The actor outputs a bounded residual steering correction, shaped by:
The SAC actor produces a scalar action `a` in [-1, 1].

The residual correction is

Δω = a · (|ω_blf| + 0.01)

The combined angular velocity is clipped to ±ω_max.

### Reward Function

A multi-objective reward combines nine terms balancing tracking precision, control smoothness, obstacle avoidance, and recovery:

```
r_n = r_align + r_track + r_smooth + p_prox + p_head + r_conv + r_rec + p_crash + r_circle
```

| Term | Purpose |
|---|---|
| `r_align` | Rewards tangential heading alignment with the path |
| `r_track` | Penalizes squared radial tracking error |
| `r_smooth` | Penalizes jerky control (squared Δω) |
| `p_prox` | Exponential penalty for proximity to an obstacle (active only in reactive mode) |
| `p_head` | Penalizes heading directly toward an obstacle, scaled by inverse clearance |
| `r_conv` | Tiered bonus for tight steady-state tracking within the trigger region |
| `r_rec` | Rewards rapid error reduction after an evasion maneuver |
| `p_crash` | Severe non-terminal penalty (−500) for breaching the safety set |
| `r_circle` | Sparse completion bonus (+50) for surviving a full episode without divergence |

---

## Training Curriculum

Training follows a staged curriculum designed to prevent policy divergence in dense environments:

1. **Single-Obstacle Pre-training** (iterations 0–593) — establishes a stable coupling between the BLF controller and the residual policy in a simplified setting.
2. **Phase I — Dual-Obstacle Mastery** (episodes 0–99) — the agent learns to balance tracking with immediate avoidance.
3. **Phase II — Tri-Obstacle Adaptation** (episodes 100–199) — introduces overlapping trigger zones.
4. **Phase III — High-Density Navigation** (episodes 200–299) — four obstacles; agent shifts from wide detours to precise, surgical maneuvers.
5. **Phase IV — Generalized Autonomy** (episodes 300+) — evaluation on fully randomized obstacle configurations; crash count converges to zero.

---
Result ans Analysis
1 **Value Loss
<img width="605" height="505" alt="value_loss_obs1" src="https://github.com/user-attachments/assets/11e14efe-7e5d-403f-8dd1-6e9006343bb7" />

```
.
.
├── eval/
│   ├── adapter.py
│   
│       
├── tests/
│   └── test_safety.py
├── results/
│   ├── ours.json
│   └── scoped/
│       ├── cases.jsonl
│       ├── excluded.json
│       └── score.json
├── logs/
│   └── training_log_20260501_135311.csv
├── obstacle_dataset.py
├── rl_config.py
├── rl_environment.py
├── rl_evaluate.py
├── rl_training.py
├── sim.py
├── test_env.py
├── test_sac.py
├── requirements.txt
├── S_ICC_Manuscript_V4.pdf
├── image.png
├── TODO.md
├── LICENSE
└── README.md

```
2 **Avg reward single obstacle
<img width="590" height="507" alt="avg_reward_obs1" src="https://github.com/user-attachments/assets/6eb1f591-964c-4f12-8e83-188fb02ade52" />



## Repository Structure
<img width="1142" height="836" alt="image" src="https://github.com/user-attachments/assets/909388d3-5265-4708-b9ed-64b6b6cfe4e6" />
project architecture


> Update this section to match the actual repository layout.

```
.
├── envs/                 # Unicycle kinematics, obstacle/safety-set models, BLF controller
├── agents/                # SAC actor-critic implementation
├── training/              # Online training loop, curriculum scheduler, Optuna tuning scripts
├── configs/                # Hyperparameters and environment configuration files
├── results/                # Training curves, trajectory plots, logged metrics
└── README.md
```

---

<img width="408" height="631" alt="image" src="https://github.com/user-attachments/assets/80bbb379-b791-45ac-ab78-f1de8b86d045" />

## Citation

If you use this work, please cite:



```bibtex
@article{jain2026residual,
  title   = {Multiple Obstacle Avoidance and Trajectory Tracking via Residual Reinforcement Learning on Arbitrary Control},
  author  = {Jain, Krish and Md., Suhaib and Jain, Anoop},
  journal = {IEEE},
  year    = {2026}
}
```

---

## Authors

- **Krish Jain** — Department of Electrical Engineering, IIT Jodhpur (b24ee1097@iitj.ac.in)
---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
