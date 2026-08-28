# Reward Logic

这份文档描述当前仓库里实际生效的 reward / eval 逻辑。重点不是 MetaDrive 理论默认值，而是这份 repo 现在训练时、训练内评估时、本地评测时各自到底看什么。

## 0. 当前主线奖罚总表

以下表格按当前默认配置 [train_tanh_from_scratch.yaml](../configs/train_tanh_from_scratch.yaml) 汇总。

### 0.1 Raw env

| 来源 | 项目 | 当前值 | 方向 | 触发 |
| --- | --- | ---: | --- | --- |
| raw env | `driving_reward` | `1.0 * longitudinal_progress` | 奖励 | 每步沿赛道前进 |
| raw env | `speed_reward` | `0.1 * normalized_speed` | 奖励 | 每步按速度 |
| raw env | `success_reward` | `+20` | 奖励 | 到终点 |
| raw env | `out_of_road_penalty` | `-5` | 惩罚 | 出界 |
| raw env | `crash_vehicle_penalty` | `0` | 惩罚 | 撞车 |
| raw env | `crash_sidewalk_penalty` | `0` | 惩罚 | 训练 wrapper 已接管为首帧事件惩罚 |
| raw env | `idle_penalty` | `-2` | 惩罚 | 长时间低推进 |

### 0.2 Wrapper shaping

| 来源 | 项目 | 当前值 | 方向 | 触发 |
| --- | --- | ---: | --- | --- |
| wrapper | `early_accel_speed_bonus` | `0.04 * min(speed / 75, 1)` | 奖励 | 前 `80` 步 |
| wrapper | `straight_speed_bonus` | `0.15 * scaled_speed_excess` | 奖励 | `turn < 0.20` 且 `speed > 55 km/h` 且有正向 `route_delta` |
| wrapper | `crash_sidewalk_event_penalty` | `-25` | 惩罚 | `crash_sidewalk` 从 `False -> True` 的首帧 |
| wrapper | `broken_yellow_edge_penalty` | `-25` | 惩罚 | 首次触碰 `ROAD_LINE_BROKEN_SINGLE_YELLOW`，且本步未 `crash_sidewalk/out_of_road` |
| wrapper | `high_turn_high_throttle_penalty` | `max -4` | 惩罚 | `turn > 0.60` 且 `throttle > 0.65` 且 `speed > 50 km/h` |
| wrapper | `turn_target_speed_penalty` | `max -4` | 惩罚 | `turn > 0.70` 且当前速度高于该转向对应的目标速度 |
| wrapper | `near_wall_penalty` | `max -4` | 惩罚 | `speed > 35 km/h` 且 `side_detector` 显示前向扇区距墙 `< 2.5m` |

补充规则：

- 当前默认配置已关闭：`progress_rate_bonus`、`win_race_bonus`、`lead_gap_progress_bonus`。
- 如果一帧触发 `broken_yellow_edge`、`crash_sidewalk`、`out_of_road`、`high_turn_high_throttle_penalty`、`turn_target_speed_penalty` 或 `near_wall_penalty`，该帧不再发放任何正向 wrapper shaping（例如 `progress_rate`、`early_accel`、`straight_speed`、`win_race_bonus`、`lead_gap_bonus`）。
- `crash_sidewalk` 和 `broken_yellow_edge` 现在按连续事件首帧重罚，不会在连续卡住/连续擦线的每一帧重复叠加。
- `turn_target_speed_penalty` 会随着 `turn_mag` 增大，把目标速度从约 `50 km/h` 线性压到约 `28 km/h`，用于逼出弯前 lift / brake。
- `near_wall_penalty` 不改 observation 维度；它直接复用现有 `161` 维观测里的前 `72` 维 `side_detector`，只看前向扇区，用于在真正碰黄线 / 撞墙前几步就开始惩罚贴墙轨迹。

### 0.3 当前固定为零或关闭的项

| 项目 | 当前值 |
| --- | ---: |
| `route_regression_penalty` | `0` |
| `stall_step_penalty` | `0` |
| `high_speed_low_progress_penalty` | `0` |
| `crash_sidewalk_extra_penalty` | `0` |
| `out_of_road_extra_penalty` | `0` |
| `arrival_extra_bonus` | `0` |
| `high_speed_turn_penalty` | `0` |
| `recovery_progress_bonus` | `0` |
| `early_lead_bonus` | `0` |
| `overtake_bonus` | `0` |
| `close_range_defense_bonus` | `0` |
| `wrapper_early_terminate` | `False` |

## 1. 先看结论

当前代码已经明确分成三条线：

- `train.py` 训练环境：使用 [env.py](../env.py) 的 `RacingEnv` wrapper
- `train.py` 内部 shaped eval：仍然使用 wrapper env，由 SB3 `EvalCallback` 负责，保存到 `checkpoints/<run>/best/`
- `train.py` 内部 raw anchor eval：直接使用原始 `MultiAgentRacingEnv`，由 `RawEvalCallback` 负责，保存到 `checkpoints/<run>/best_raw_eval/`

所以现在训练里已经同时保留两套 best：

- `best/`：按 wrapper reward 选出来的 shaped best
- `best_raw_eval/`：按固定 raw 本地评测矩阵选出来的主 best

当前主线应该优先看 `best_raw_eval`，而不是 `best/` 或 `racing_ppo_final.zip`。

## 2. 当前 reward 组成

训练时实际给 PPO 的 reward 仍然是：

```text
final_reward = base_reward + shaping_reward
```

其中：

- `base_reward` 来自 MetaDrive / `MultiAgentRacingEnv`
- `shaping_reward` 来自 [env.py](../env.py) 的 `RacingEnv.step()`

当前这份 repo 的策略已经改成极简 shaping：只保留 4 项非零 wrapper reward。

## 3. 当前非零 shaping 项

### 3.1 Progress rate bonus

定义：

```text
route_delta = current_route_completion - prev_route_completion
```

当：

```text
route_delta > 0
```

时：

```text
shaping_reward += PROGRESS_RATE_BONUS_SCALE * route_delta
```

当前默认值：

```text
PROGRESS_RATE_BONUS_SCALE = 0.0
```

作用：

- 当前主线已关闭，不再额外放大前进奖励
- 历史旧配置里这一项曾用过 `150.0`

### 3.2 Win race bonus

当：

```text
ego arrive_dest == True
and no opponent has arrived yet
and enable_win_race_bonus == True
```

时：

```text
shaping_reward += win_race_bonus
```

当前默认值：`off`

作用：

- 只奖励“先到终点”
- 不额外惩罚输掉比赛
- 数值已经明显低于旧版本，避免把训练目标推成纯对战抢跑

### 3.3 Lead gap positive-only bonus

定义：

```text
lead_gap = ego_route_completion - best_opponent_route_completion
lead_gap_delta = lead_gap - prev_lead_gap
```

当：

```text
lead_gap_delta > 0
and enable_lead_gap_bonus == True
```

时：

```text
shaping_reward += lead_gap_progress_bonus_scale * lead_gap_delta
```

当前默认值：`off`

作用：

- 只奖励相对对手领先扩大
- 不惩罚领先缩小
- 仍保留一点 versus 节奏感，但已经比旧版本小很多

### 3.4 Early accel bonus

当：

```text
episode_step < EARLY_ACCEL_HORIZON
and speed > 0
```

时：

```text
shaping_reward += EARLY_ACCEL_SPEED_SCALE * min(speed / EARLY_ACCEL_SPEED_NORM, 1.0)
```

当前默认值：

```text
EARLY_ACCEL_SPEED_SCALE = 0.12
```

作用：

- 只在起步和前段加速阶段生效
- 用来补“起步慢、第一段简单弯前被拉开”的问题
- 不把整圈的全局速度奖励重新堆高

## 4. 当前已关闭的 shaping 项

下面这些逻辑还在代码里，但当前默认值已经置零或关闭，不再实际影响 reward：

- `ROUTE_REGRESSION_PENALTY_SCALE = 0.0`
- `STALL_STEP_PENALTY = 0.0`
- `HIGH_SPEED_LOW_PROGRESS_PENALTY_SCALE = 0.0`
- `CRASH_SIDEWALK_EXTRA_PENALTY = 0.0`
- `OUT_OF_ROAD_EXTRA_PENALTY = 0.0`
- `ARRIVAL_EXTRA_BONUS = 0.0`
- `STRAIGHT_SPEED_BONUS_SCALE = 0.0`
- `HIGH_SPEED_TURN_PENALTY_SCALE = 0.0`
- `RECOVERY_PROGRESS_BONUS = 0.0`
- `EARLY_LEAD_BONUS_SCALE = 0.0`
- `OVERTAKE_BONUS = 0.0`
- `CLOSE_RANGE_DEFENSE_BONUS = 0.0`
- `ENABLE_WRAPPER_EARLY_TERMINATE = False`

这意味着当前策略已经不再依赖这些手工 heuristic：

- 额外出界 / 骑边惩罚
- 额外到终点奖励
- 直线高速奖励
- 高速大转向惩罚
- 恢复奖励
- 起步冲刺奖励
- 抢领先 / 超车 / 贴身防守奖励
- wrapper 提前终止

## 5. 为什么要这样简化

这次改动的核心目的不是“让 reward 更丰富”，而是相反：

- 尽量把翻车、出界、完赛失败的后果交还给 MetaDrive 原始 reward / done
- 去掉重复鼓励“起步冲刺、直线加速、抢领先”的额外 bonus
- 降低训练目标和 raw 本地评测目标之间的偏移

换句话说，当前策略不再依赖一堆局部规则去修 U 弯，而是优先先把目标函数收干净。

## 6. 当前 train / raw eval / local eval 的关系

### 6.1 训练

[train.py](../train.py) 的 PPO 训练环境来自：

- [env.py](../env.py) 的 `RacingEnv`

所以训练梯度看到的是：

- MetaDrive 原始 reward
- 上面这 3 项非零 shaping

### 6.2 训练内 shaped eval

SB3 `EvalCallback` 也仍然跑 wrapper env，所以：

- `checkpoints/<run>/best/best_model.zip`
- `eval/mean_reward`

这条线仍然是 shaped reward 视角。

它现在主要用途是：

- 看训练有没有收敛
- 留一份按 shaped reward 选出来的对照 best

### 6.3 训练内 raw anchor eval

[train.py](../train.py) 现在新增了 `RawEvalCallback`。

它固定跑 4 项 raw-env 评测：

- `single / circuit / still`
- `single / hairpin / still`
- `versus / circuit / baseline`
- `versus / hairpin / baseline`

默认每项：

```text
20 episodes
```

它保存：

- `checkpoints/<run>/best_raw_eval/best_model.zip`
- `agents/agent_<UID>_<run_name>_best_raw_eval/`
- `logs/<run>/raw_eval_history.jsonl`
- `logs/<run>/best_raw_eval_summary.yaml`

当前主 best 判定顺序是：

1. `versus circuit baseline` 的 `win_count`
2. `versus hairpin baseline` 的 `win_count`
3. `single circuit still` 的 `arrive_count`
4. 四项平均 `avg_route_completion`

### 6.4 local eval

[eval_local.py](../eval_local.py) 直接使用原始 `MultiAgentRacingEnv`，不经过 wrapper。

所以 `local eval`：

- 不吃 wrapper reward
- 更接近 leaderboard / 最终提交环境

这也是为什么当前应该优先相信 `best_raw_eval` 和手动 batch eval，而不是只看 shaped reward。

## 7. 当前 raw 锚点评估集

训练中固定锚点主评估集不随训练对手变化：

```text
single / circuit / still / 20 episodes
single / hairpin / still / 20 episodes
versus / circuit / baseline / 20 episodes
versus / hairpin / baseline / 20 episodes
```

即使后面训练对手切到 mix 或 self-play，这 4 项也不替换。

原因：

- 保持跨阶段 checkpoint 可横向比较
- 避免“训练对手变了，best 判据也一起漂移”
- 保证“压 baseline”始终是主目标

## 8. Challenger eval

从 mix / self-play 阶段开始，可以在配置里额外传：

- `raw_eval_challenger_agent_dirs`

当前支持的特殊 token：

- `current_best_raw_eval`
- `current_selfplay_snapshot`

这些 challenger 指标只做监控：

- 会写入 TensorBoard
- 会写入 `raw_eval_history.jsonl`

但不会替代 `best_raw_eval` 的主 best 判定。

## 9. Eval 现在会额外输出什么

[eval_local.py](../eval_local.py) 和 [scripts/run_eval_and_record.py](../scripts/run_eval_and_record.py) 现在都会记录这些阶段指标：

- `speed_step50`
- `speed_step100`
- `speed_step150`
- `route_step50`
- `route_step100`
- `route_step150`
- `first_arrive_step_mean`

single 模式下会记录 `agent_a_*`。

versus 模式下会同时记录：

- `agent_a_*`
- `agent_b_*`

这些字段的主要用途是：

- 判断“起步慢”是不是发生在前 50 / 100 步
- 区分“直线不够快”还是“整体已经够快但不稳定”
- 分析“速度更高但 arrive 更差”的回归

## 10. 当前 debug 字段

wrapper 仍然会在 `info` 中写这些调试字段：

- `base_reward`
- `shaping_reward`
- `route_completion`
- `route_delta`
- `best_opponent_route_completion`
- `lead_gap`
- `lead_gap_delta`
- `lead_gap_bonus_applied`
- `win_race_bonus_applied`
- `turn_mag`
- `stall_steps`
- `reverse_steps`
- `recovery_armed`
- `recovery_ready`
- `recovery_bonus_applied`
- `raw_action`
- `applied_action`
- `early_terminated_by_wrapper`
- `map_name`
- `opponent_label`

虽然多数旧 shaping 已经关闭，这些字段仍然适合拿来：

- 对失败局做行为诊断
- 判断问题更像路线选择、对手压制还是局部控制失稳

## 11. 当前应如何解读训练日志

现在更合理的解读方式是：

- shaped reward：看趋势，不直接拿来选最终模型
- `best/`：保留作对照
- `best_raw_eval/`：作为主 best
- 阶段速度 / route 指标：用来判断起步、直道和弯道问题到底发生在哪一段

如果出现下面这种情况：

- 内部 shaped reward 更高
- 但 `versus baseline` 胜率更低
- 或 `route_completion` / `arrive_count` 变差

那应该优先相信 raw eval，而不是继续追 shaped reward。

## 12. 当前实际生效的正负奖励极简表

先记一个总规则：

- 训练时：`final_reward = raw_env_reward + wrapper_shaping_reward`
- `eval_local.py` / `run_eval_and_record.py`：只看 `raw_env_reward`

### 12.1 Raw env reward（训练和 local eval 都有）

| 来源 | 项 | 方向 | 当前量级 | 说明 |
| --- | --- | --- | --- | --- |
| raw env | driving reward | 正 | `1.0 * longitudinal_progress` | 每步按沿赛道前进距离给分 |
| raw env | speed reward | 正 | `0.1 * normalized_speed` | 每步小额速度奖励 |
| raw env | success reward | 正 | `+20` | 到终点时给 |
| raw env | out_of_road penalty | 负 | `-5` | 出界 / 脱离车道 |
| raw env | crash_vehicle penalty | 负 | `0` | 撞到其他车；当前 repo 已覆盖为 `0.0` |
| raw env | crash_sidewalk penalty | 负 | `-25` | 撞边线 / guardrail / sidewalk |
| raw env | idle penalty | 负 | `-2` | 长时间低推进 |

### 12.2 Wrapper shaping（只有训练时有）

| 来源 | 项 | 方向 | 当前量级 | 说明 |
| --- | --- | --- | --- | --- |
| wrapper | early_accel_speed_bonus | 正 | `0.04 * min(speed / 75, 1.0)` | 仅前 `80` 步生效，用于补起步和前段加速 |
| wrapper | straight_speed_bonus | 正 | `0.15 * scaled_speed_excess` | 仅低转向直线段生效，用于鼓励直道速度 |
| wrapper | crash_sidewalk_event_penalty | 负 | `-25.0` | `crash_sidewalk` 连续事件首帧重罚一次 |
| wrapper | broken_yellow_edge_penalty | 负 | `-25.0` | 精确针对 `ROAD_LINE_BROKEN_SINGLE_YELLOW`，用于提前惩罚贴墙边黄虚线进弯；若同一步已经 `crash_sidewalk/out_of_road`，则不再重复叠这项 |
| wrapper | high_turn_high_throttle_penalty | 负 | `max -4.0` | 高转向高油门高速时按帧轻罚 |
| wrapper | turn_target_speed_penalty | 负 | `max -4.0` | 急弯速度超目标时按帧轻罚 |
| wrapper | near_wall_penalty | 负 | `max -4.0` | 复用现有 `side_detector`，贴墙前向扇区过近时按帧轻罚 |

### 12.3 当前已关闭的 wrapper 项

下面这些当前都已经是 `0` 或关闭状态，不会实际改 reward：

- `progress_rate_bonus`
- `win_race_bonus`
- `lead_gap_progress_bonus`
- `route_regression_penalty`
- `stall_step_penalty`
- `high_speed_low_progress_penalty`
- `crash_sidewalk_extra_penalty`
- `out_of_road_extra_penalty`
- `arrival_extra_bonus`
- `high_speed_turn_penalty`
- `recovery_progress_bonus`
- `early_lead_bonus`
- `overtake_bonus`
- `close_range_defense_bonus`
- `wrapper_early_terminate`

### 12.4 一句话理解当前量级

- 最大的终局正奖励：`success_reward = +20`
- 当前默认训练里没有额外的“赢比赛”奖励
- 当前 raw env 里最重的负项：`out_of_road = -5`
- `crash_vehicle` 现在已降到 `0`，目的是减少对战中的过度避让和轻微剐蹭噪音
- 当前硬事件负项里，`crash_sidewalk_event_penalty` 和 `broken_yellow_edge_penalty` 都是 `-25`，`idle` 仍是 `-2`
