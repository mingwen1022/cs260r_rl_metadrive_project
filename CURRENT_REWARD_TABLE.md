# Current Reward Table — Phase 1 (5-Item Simplified Design)

## Design Rationale

Reduced from 23 reward branches to 5 active items. All inactive branches remain in code
(scale set to 0 in config) for future reuse. The goal is a clearer reward gradient that
incentivizes **high speed on straights + staying centered** rather than the previous
local optimum of coasting at 60 km/h near the inner line.

## Raw Env (MetaDrive built-in)

| Item | Value | Type | Trigger |
| --- | ---: | --- | --- |
| `driving_reward` | `1.0 * longitudinal_progress` | reward | every step of forward progress |
| `speed_reward` | `0.2 * normalized_speed` | reward | every normal step |
| `success_reward` | `+15` | reward | arrival |
| `out_of_road_penalty` | `-5` | penalty | out of road |
| `idle_penalty` | `-2` | penalty | idle termination |
| `crash_vehicle_penalty` | `0` | penalty | crash with vehicle |
| `crash_sidewalk_penalty` | `0` | penalty | wrapper handles sidewalk crash event |

## Active Wrapper Shaping (5 Items)

### Positive Rewards (3 items)

| # | Item | Formula | Trigger | Example |
| --- | --- | --- | --- | --- |
| 1 | `global_speed_bonus` | `0.5 * min(speed_kmh / 80, 1)` | every step with `route_delta > 0` | 80 km/h → +0.50/step; 60 km/h → +0.375/step |
| 2 | `finish_pace_bonus` | `20.0 * max((1200 - step) / 1200, 0)` | on arrival (one-time) | 900 steps → +5.0; 600 steps → +10.0 |
| 3 | `early_accel_bonus` | `0.06 * min(speed_kmh / 75, 1)` | first 60 steps only | prevents startup stalling |

### Negative Penalties (2 items + hard crash floor)

| # | Item | Formula | Trigger | Example |
| --- | --- | --- | --- | --- |
| 4 | `near_wall_penalty` | `-4.0 * speed_excess * distance_excess` | `speed > 25 km/h`, wall distance `< 3.0m`, angle `0°–55°`, **cooldown: 0** (every step) | 60 km/h @ 2.5m → -0.67/step; 60 km/h @ 2.0m → -1.33/step; 70 km/h @ 1.5m → -2.0/step |
| 5 | `turn_target_speed_penalty` | `-3.5 * turn_excess * min(excess / 18, 1)` | `turn > 0.50` and speed exceeds turn-dependent target (`52 → 28 km/h`) | caps overspeed in corners; Baseline crashes at steer 0.9, so we keep this firm |
| — | `crash_sidewalk_event_penalty` | `-30` | first frame of sidewalk crash | hard floor for actual collision |
| — | `broken_yellow_edge_penalty` | `-30` | first frame of yellow-line contact | hard floor for boundary violation |

### Expected Reward Landscape

| Scenario | global_speed | near_wall | Net |
| --- | --- | --- | --- |
| 60 km/h, straight, near wall (2.5m) | +0.375 | -0.67 | **-0.29** |
| 60 km/h, straight, close wall (2.0m) | +0.375 | -1.33 | **-0.96** |
| 70 km/h, center (3.5m+) | +0.4375 | 0 | **+0.44** |
| 80 km/h, center (3.5m+) | +0.50 | 0 | **+0.50** |
| 70 km/h, near wall (1.5m) | +0.4375 | -2.00 | **-1.56** |

Agent learns: **drive fast + stay centered** is strictly dominant. Road center (3.5m to wall) has zero penalty.
Baseline-style wall-hugging (median 2.18m) would get constant -0.7~-1.5/step penalty — too risky, as confirmed by Baseline's frequent crashes.

## Disabled Items (scale = 0 in config)

| Item | Reason |
| --- | --- |
| `progress_rate_bonus` | replaced by `global_speed_bonus` |
| `straight_speed_bonus` | replaced by `global_speed_bonus`; 5 gate conditions were too restrictive |
| `recenter_bonus` | conditions rarely triggered; `near_wall_penalty` already discourages wall proximity |
| `recovery_straight_bonus` | `global_speed_bonus` rewards post-corner acceleration directly |
| `side_clear_penalty` | merged into `near_wall_penalty` |
| `high_turn_throttle_penalty` | overlaps with `turn_target_speed_penalty` |
| `stuck_behind_penalty` | not needed for solo training (Phase 2 re-enables) |
| `win_race_bonus` / `lead_gap` / `hold_lead` / `fall_behind` | Phase 2 re-enables for competitive training |
| `wrapper_early_terminate` | disabled |

## Block Rule

On any frame with a penalty event, positive wrapper rewards are blocked:

- `broken_yellow_edge`
- `crash_sidewalk`
- `out_of_road`
- `near_wall_penalty_applied > 0`
- `turn_target_speed_penalty_applied > 0`

Blocked items: `early_accel_bonus`, `global_speed_bonus`, `finish_pace_bonus`

## Phase 2 Additions (competitive training)

When Phase 1 graduates (avg speed ≥ 70 km/h, arrive ≥ 48/50, crashes ≤ 2/50),
the following items are enabled on top of the 5-item core:

| Item | Value |
| --- | --- |
| `win_race_bonus` | `+10.0` |
| `lead_gap_progress_bonus_scale` | `4.0` |
| `stuck_behind_penalty` | `-3.0` |
