# 整体训练执行手册

这份手册只描述当前仓库已经落地的训练主线。重点不是“所有可能的实验方向”，而是你现在怎么按阶段训练、怎么选 checkpoint、怎么验收。

## 1. 当前主线

当前推荐训练节奏：

```text
Stage 1: circuit + baseline
Stage 2: circuit + hairpin + baseline
Stage 3: dual-map mix
Stage 4: light self-play
```

配套配置文件已经存在：

- [configs/train_default.yaml](../configs/train_default.yaml) 对应 Stage 1
- [configs/train_stage2_dual_map_baseline.yaml](../configs/train_stage2_dual_map_baseline.yaml)
- [configs/train_stage3_dual_map_mix.yaml](../configs/train_stage3_dual_map_mix.yaml)
- [configs/train_stage4_selfplay.yaml](../configs/train_stage4_selfplay.yaml)

当前主目标固定为：

- 双地图下对 `baseline_agent` 的 raw 本地对战表现

所以现在的 best checkpoint 优先看：

- `best_raw_eval`

而不是：

- `best/`
- `racing_ppo_final.zip`

## 2. 一条最重要的规则

从现在开始，续训默认只从：

```text
checkpoints/<run>/best_raw_eval/best_model.zip
```

继续。

不要再默认从：

```text
checkpoints/<run>/racing_ppo_final.zip
```

继续。

原因：

- `final` 经常只是训练末尾权重，不等于 raw 指标最好的 checkpoint
- 当前训练里已经有固定 raw anchor eval，可以直接用它来选主 best

## 3. 当前固定锚点评估集

训练中的主评估集现在固定为 4 项：

```text
single / circuit / still / 20 episodes
single / hairpin / still / 20 episodes
versus / circuit / baseline / 20 episodes
versus / hairpin / baseline / 20 episodes
```

这 4 项不会随着训练对手变化而替换。

主 best 判定顺序固定为：

1. `versus circuit baseline` 的 `win_count`
2. `versus hairpin baseline` 的 `win_count`
3. `single circuit still` 的 `arrive_count`
4. 四项平均 `avg_route_completion`

额外规则：

- Stage 3 / Stage 4 的 challenger eval 只做监控
- challenger 指标不参与 `best_raw_eval` 主 best 判定

## 4. Stage 1：Circuit + Baseline

当前默认训练入口就是 Stage 1：

```bash
python train.py --config configs/train_default.yaml
```

当前 [configs/train_default.yaml](../configs/train_default.yaml) 的关键点：

- `map: circuit`
- `opponent_agent_dir: agents/baseline_agent`
- `resume_from: checkpoints/20260313_002642/best/best_model.zip`
- `total_timesteps: 500000`
- `lr: 5e-5`
- `n_steps: 3072`
- `batch_size: 2048`
- `n_epochs: 6`
- `raw_eval_freq: 20000`
- `raw_eval_num_episodes: 20`

这一阶段只做三件事：

- 修 `circuit` 上的起步和前段加速
- 降低 `~82%` route completion 附近的 U 弯失败团块
- 提高 `versus circuit baseline` 的 raw 胜率和 arrive

### Stage 1 结束后的主验收

固定跑：

```bash
python scripts/run_eval_and_record.py --agent-dirs agents/<stage1_best_raw_eval_export> --mode single --opponent-policy still --num-agents 2 --num-episodes 50 --map circuit --csv-path output/eval/mlp_result.csv --log-dir output/eval/logs --label stage1_single_still_circuit

python scripts/run_eval_and_record.py --agent-dirs agents/<stage1_best_raw_eval_export> --mode single --opponent-policy still --num-agents 2 --num-episodes 50 --map hairpin --csv-path output/eval/mlp_result.csv --log-dir output/eval/logs --label stage1_single_still_hairpin

python scripts/run_eval_and_record.py --agent-dirs agents/<stage1_best_raw_eval_export> agents/baseline_agent --mode versus --num-episodes 50 --map circuit --csv-path output/eval/mlp_result.csv --log-dir output/eval/logs --label stage1_vs_baseline_circuit

python scripts/run_eval_and_record.py --agent-dirs agents/<stage1_best_raw_eval_export> agents/baseline_agent --mode versus --num-episodes 50 --map hairpin --csv-path output/eval/mlp_result.csv --log-dir output/eval/logs --label stage1_vs_baseline_hairpin
```

建议通过线：

- `versus circuit baseline win_count >= 28/50`
- `single circuit arrive_count >= 44/50`
- `single circuit` 中 `route_completion in [0.80, 0.84]` 的失败局 `<= 3/50`
- `step50` 平均速度差达到 `>= -3 km/h`
- `step100` 平均速度差达到 `>= -1 km/h`

## 5. Stage 2：Dual-map + Baseline

入口配置：

- [configs/train_stage2_dual_map_baseline.yaml](../configs/train_stage2_dual_map_baseline.yaml)

启动前要改的唯一关键项：

- 把 `resume_from` 填成 Stage 1 的 `best_raw_eval/best_model.zip`

示例：

```bash
python train.py --config configs/train_stage2_dual_map_baseline.yaml \
  --resume-from checkpoints/<stage1_run>/best_raw_eval/best_model.zip
```

这一阶段的目标：

- 保住 Stage 1 的 `circuit` 修复
- 把 `hairpin` 对 baseline 的表现拉齐
- 让双地图 baseline 对战稳定下来

建议通过线：

- `versus circuit baseline win_count >= 32/50`
- `versus hairpin baseline win_count >= 28/50`
- 两张图 `single` 到终点率都 `>= 44/50`

## 6. Stage 3：Dual-map Mix

入口配置：

- [configs/train_stage3_dual_map_mix.yaml](../configs/train_stage3_dual_map_mix.yaml)

启动前要改的关键项：

- 把 `resume_from` 填成 Stage 2 的 `best_raw_eval/best_model.zip`

当前默认 mix：

- `baseline_agent`: `0.60`
- `agent_000000000_20260313_002642_final`: `0.25`
- `agent_000000000_20260312_230839_final`: `0.15`

这一阶段不是为了替换 baseline 主指标，而是：

- 减少只会打 baseline 的过拟合
- 在不丢 baseline 优势的前提下，开始接触更强对手

这一阶段开始，训练内会额外跑 challenger eval，但主锚点仍然还是 still + baseline 这 4 项。

建议通过线：

- `versus circuit baseline win_count >= 34/50`
- `versus hairpin baseline win_count >= 30/50`
- challenger eval 不出现系统性崩盘
- 不出现“均速更高但 arrive_count 更低”的回归

## 7. Stage 4：Light Self-play

入口配置：

- [configs/train_stage4_selfplay.yaml](../configs/train_stage4_selfplay.yaml)

启动前要改的两处：

1. 把 `resume_from` 填成 Stage 3 的 `best_raw_eval/best_model.zip`
2. 如果你要把 Stage 3 最新 best export 加进训练对手 mix，把配置里注释掉的 `stage3_best_export` 那项改成真实路径

当前 raw challenger eval 已支持：

- `current_best_raw_eval`
- `current_selfplay_snapshot`

目前 `current_selfplay_snapshot` 还没有单独刷新逻辑；如果目录不存在，会回退到当前 run 的 `best_raw_eval` 导出目录。这保证配置先能跑通，后续你要加专门的 self-play snapshot 时不用再改接口。

这一阶段的目标：

- 在不损失 baseline 主锚点成绩的前提下，提升对更强代理的 raw 表现

建议通过线：

- baseline 主锚点评估至少维持 Stage 3 水平
- challenger eval 持续改善
- 如果 challenger 提升但 baseline 回退，则该阶段不通过

## 8. 当前 reward 方向

当前 reward 已改成极简版。wrapper 非零项只剩：

- `progress_rate_bonus = 150.0`
- `win_race_bonus = 2.0`
- `lead_gap_progress_bonus_scale = 4.0`

其余额外惩罚 / 奖励都已经关掉，包括：

- 额外 crash / out_of_road 惩罚
- arrival extra bonus
- straight speed bonus
- high speed turn penalty
- recovery bonus
- early accel / early lead / overtake / close defense
- wrapper early terminate

如果你后面想继续做 ablation，建议一次只动一类东西：

- reward
- 训练对手 mix
- raw eval 判据

不要三件事一起改。

## 9. 当前评测输出应该怎么用

[eval_local.py](../eval_local.py) 和 [scripts/run_eval_and_record.py](../scripts/run_eval_and_record.py) 现在会额外记录：

- `speed_step50`
- `speed_step100`
- `speed_step150`
- `route_step50`
- `route_step100`
- `route_step150`
- `first_arrive_step_mean`

这些字段主要用来看：

- 起步是不是慢在前 50 步
- 直道 pace 是不是慢在前 100 步
- 更快是靠更稳地推进得到的，还是靠更激进地冲然后更常翻车得到的

如果后面某个模型：

- `avg_speed` 更高
- 但 `arrive_count` / `route_completion` 更差

那默认判定这个模型不是更好。

## 10. 当前最常用命令

### 10.1 训练

```bash
python train.py --config configs/train_default.yaml
```

### 10.2 单个 agent 批量评测

```bash
python scripts/run_eval_batch.py \
  --config configs/eval_default.yaml \
  --agent agents/<agent_dir>
```

### 10.3 单条评测记录

```bash
python scripts/run_eval_and_record.py \
  --agent-dirs agents/<agent_dir> agents/baseline_agent \
  --mode versus \
  --num-episodes 50 \
  --map circuit \
  --csv-path output/eval/mlp_result.csv \
  --log-dir output/eval/logs \
  --label my_agent_vs_baseline_circuit
```

## 11. 当前阶段记录建议

每个阶段至少手动记这几项：

| run_name | stage | resume_from | train_opponents | raw anchor best score | circuit vs baseline | hairpin vs baseline | notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 例如 `20260313_xxxxxx` | stage1 | `002642/best` | baseline | `[win_circuit, win_hairpin, arrive_circuit, avg_route]` | `wins/50` | `wins/50` | 起步/U 弯现象 |

如果你后面写 report，这张表会比只记 `mean_reward` 更有用。
