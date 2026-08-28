# Stable But Conservative PPO Agent for MetaDrive Racing

> This repository builds on the original UCLA CS260R "MetaDrive Racing Tournament" mini project. In the original assignment, students train an RL agent for the MetaDrive multi-agent racing environment and evaluate it locally and on a shared leaderboard. The original assignment README is available in the [mini project page](https://github.com/ucla-rlcourse/cs260r-assignment-2026winter/tree/main/mini_project).

This is my PPO-based racing agent and training pipeline. The main outcome was not a top leaderboard finish. Instead, the project became a useful RL engineering case study: I pushed route completion and stability quite high, but I also over-weighted safety and conservative penalties, which limited race pace and top-end competitiveness.

## Result Summary

- The public checkpoint in this repo is `agents/agent_000000000_phaseF_circuit70_025551_from_phaseEbest_lr2e5_final`.
- This is the cleanest example of the project goal I actually achieved: high completion stability with much better speed than the earliest safe baseline.
- On single-agent circuit evaluation, this Phase F final agent reached `20/20` arrivals at about `65 km/h`.
- The clearest lesson is still a tradeoff: the reward shaping that reduced crashes also made the policy too cautious in turns and corner exits.

Other important checkpoints from the training process:

- The simplified five-term safety-oriented baseline reached `50/50` circuit arrivals at roughly `45 km/h`.
- The speed curriculum later pushed single-agent circuit performance to `20/20` arrivals at roughly `65 km/h` in Phase F.
- Later competitive fine-tuning existed, but it is not the centerpiece of this public branch because it does not represent the clearest version of the stability-first tradeoff.

## Method Overview

- A branch-based observation encoder separated side wall sensors, ego/navigation state, and forward lidar instead of flattening all `161` inputs into one MLP.
- Reward shaping was simplified from a large hand-tuned set of terms into a smaller safety-oriented core, then extended with a speed curriculum and competitive rewards.
- Training was staged: first reliability, then speed, then mixed-map and competitive fine-tuning.
- Much of the gain came from debugging reward logic and sensor usage rather than from making the model larger.

## What Went Wrong

- I prioritized safety and stability early, and that bias stayed in the policy even after later speed-pushing phases.
- Penalty blocking and conservative turn-speed shaping reduced obvious crashes, but they also taught the agent to give up too much speed.
- The agent became good at finishing routes and avoiding catastrophic mistakes, but not aggressive enough to maximize race pace.
- In hindsight, the approach needed a clearer late-stage transition from "finish safely" to "race decisively."

This repo is intentionally framed around that tradeoff. It is not a claim of leaderboard dominance; it is a record of how reward design, architecture choices, and debugging decisions shaped the final behavior.

## Repo Layout

```text
agents/
  agent_000000000_phaseF_circuit70_025551_from_phaseEbest_lr2e5_final/
  baseline_agent/
  example_agent/
configs/
docs/
scripts/
train.py
env.py
eval_local.py
custom_policies.py
agent_loader.py
racing_maps.py
```

Large training artifacts such as checkpoints, logs, videos, and raw analysis dumps are intentionally excluded from the public branch to keep the repository lightweight.

## Run Locally

```bash
conda env create -f environment.yml
conda activate cs260r_miniproject

python eval_local.py \
  --agent-dirs agents/agent_000000000_phaseF_circuit70_025551_from_phaseEbest_lr2e5_final still \
  --mode single \
  --map circuit \
  --num-episodes 20
```

To reproduce the public showcased training stage configuration:

```bash
python train.py --config configs/train_phaseF_circuit70_from_phaseE_best_lr2e5_const.yaml
```

## Read More

- Full technical report: [docs/report.md](docs/report.md)
- Short retrospective on why the agent became too conservative: [docs/retrospective.md](docs/retrospective.md)
- Reward notes: [docs/reward_logic.md](docs/reward_logic.md)
- Training plan snapshots: [docs/training_plan.md](docs/training_plan.md)
- Evaluation command history: [docs/eval_commands.md](docs/eval_commands.md)
