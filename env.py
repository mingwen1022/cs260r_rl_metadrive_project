"""
Racing environment wrapper for single-agent training.

Wraps MetaDrive's MultiAgentRacingEnv into a standard gymnasium.Env interface.
Supports training with configurable opponent policies including self-play.
"""

import copy
import os
from collections import deque

import gymnasium
import numpy as np
from metadrive.envs.marl_envs.marl_racing_env import MultiAgentRacingEnv
from metadrive.type import MetaDriveType

from agent_loader import load_policy_class
from racing_maps import RACING_MAPS, set_racing_map


# route_delta = current_route_completion - prev_route_completion
# If route_delta < -5e-4 (i.e. route completion drops by more than 0.0005),
# treat it as meaningful backward progress and apply:
#   shaping_reward -= ROUTE_REGRESSION_PENALTY_SCALE * abs(route_delta)
ROUTE_REGRESSION_THRESHOLD = -5e-4
ROUTE_REGRESSION_PENALTY_SCALE = 0.0

# If route_delta < STALL_PROGRESS_THRESHOLD, count this step as "little progress".
# Once stall_steps >= STALL_PENALTY_START, apply a per-step penalty:
#   shaping_reward -= STALL_STEP_PENALTY
STALL_PROGRESS_THRESHOLD = 2e-4
STALL_PENALTY_START = 8
STALL_STEP_PENALTY = 0.0

# If speed is high but route_delta is still small, penalize "fast but not moving
# forward effectively":
#   if speed_km_h > HIGH_SPEED_THRESHOLD_KMH
#      and route_delta < HIGH_SPEED_LOW_PROGRESS_THRESHOLD:
#       shaping_reward -= HIGH_SPEED_LOW_PROGRESS_PENALTY_SCALE
#                         * (speed_km_h - HIGH_SPEED_THRESHOLD_KMH)
HIGH_SPEED_THRESHOLD_KMH = 65.0
HIGH_SPEED_LOW_PROGRESS_THRESHOLD = 8e-4
HIGH_SPEED_LOW_PROGRESS_PENALTY_SCALE = 0.0

# Extra penalties on top of MetaDrive's built-in event penalties:
#   if crash_sidewalk: shaping_reward -= CRASH_SIDEWALK_EXTRA_PENALTY
#   if out_of_road:    shaping_reward -= OUT_OF_ROAD_EXTRA_PENALTY
CRASH_SIDEWALK_EXTRA_PENALTY = 0.0
OUT_OF_ROAD_EXTRA_PENALTY = 0.0

# Extra success bonus on top of MetaDrive's built-in success_reward:
#   if arrive_dest: shaping_reward += ARRIVAL_EXTRA_BONUS
ARRIVAL_EXTRA_BONUS = 0.0

# Reward fast motion on open road segments:
#   if speed_km_h > STRAIGHT_SPEED_BONUS_THRESHOLD_KMH
#      and turn_mag < STRAIGHT_SPEED_STEER_THRESHOLD
#      and front lidar / narrow front-wall clearance / lateral clearance are all large:
#       shaping_reward += STRAIGHT_SPEED_BONUS_SCALE
#                         * min((speed_km_h - STRAIGHT_SPEED_BONUS_THRESHOLD_KMH)
#                               / (STRAIGHT_SPEED_BONUS_FULL_KMH
#                                  - STRAIGHT_SPEED_BONUS_THRESHOLD_KMH), 1.0)
STRAIGHT_SPEED_BONUS_THRESHOLD_KMH = 50.0
STRAIGHT_SPEED_STEER_THRESHOLD = 0.30
STRAIGHT_SPEED_BONUS_SCALE = 0.0
STRAIGHT_SPEED_BONUS_FULL_KMH = 80.0
STRAIGHT_SPEED_BONUS_POWER = 1.0
STRAIGHT_SPEED_FRONT_WALL_ANGLE_MAX_DEG = 25.0
GLOBAL_SPEED_BONUS_SCALE = 0.0
GLOBAL_SPEED_BONUS_NORM = 75.0
FINISH_PACE_BONUS_SCALE = 0.0
FINISH_PACE_TARGET_STEPS = 1000

RECENTER_BONUS_SCALE = 0.0
RECENTER_DELTA_NORM_M = 0.3
RECENTER_TURN_HISTORY_STEPS = 8
RECENTER_TURN_HISTORY_THRESHOLD = 0.55
RECENTER_CURRENT_TURN_MAX = 0.30
RECENTER_SPEED_THRESHOLD_KMH = 35.0
RECENTER_SIDE_CLEAR_MAX_M = 2.5

# Reward accelerating back out of a corner before the main straight-speed
# reward kicks in. This bridges the "post-turn recovery" zone where the agent
# is no longer in the corner, but is still below the main straight threshold.
RECOVERY_STRAIGHT_BONUS_SCALE = 0.0
RECOVERY_STRAIGHT_MIN_KMH = 35.0
RECOVERY_STRAIGHT_MAX_KMH = 50.0
RECOVERY_STRAIGHT_ACCEL_NORM_KMH = 4.0
RECOVERY_STRAIGHT_TURN_HISTORY_STEPS = 12
RECOVERY_STRAIGHT_TURN_HISTORY_THRESHOLD = 0.50
RECOVERY_STRAIGHT_CURRENT_TURN_MAX = 0.45

# Penalize running too close to the side boundaries at speed. Distances are
# measured from the vehicle center because side_detector rays originate there.
SIDE_CLEAR_PENALTY_SCALE = 0.0
SIDE_CLEAR_SPEED_THRESHOLD_KMH = 40.0
SIDE_CLEAR_WARN_CENTER_M = 1.4
SIDE_CLEAR_HARD_CENTER_M = 1.2
SIDE_CLEAR_ANGLE_MIN_DEG = 80.0
SIDE_CLEAR_ANGLE_MAX_DEG = 100.0

# Penalize getting stuck directly behind an opponent without improving relative
# position. This targets the "tailgating the slower car all race" local optimum.
STUCK_BEHIND_PENALTY = 0.0
STUCK_BEHIND_STEPS = 12
STUCK_BEHIND_DISTANCE_THRESHOLD_M = 10.0
STUCK_BEHIND_ANGLE_MAX_DEG = 12.0
STUCK_BEHIND_COOLDOWN_STEPS = 8
STUCK_BEHIND_LEAD_DELTA_THRESHOLD = 2e-4

# Penalize carrying too much speed while also steering hard:
#   if speed_km_h > HIGH_SPEED_TURN_THRESHOLD_KMH
#      and turn_mag > HIGH_SPEED_TURN_STEER_THRESHOLD:
#       speed_term = min((speed_km_h - HIGH_SPEED_TURN_THRESHOLD_KMH) / 20.0, 1.0)
#       turn_term = min((turn_mag - HIGH_SPEED_TURN_STEER_THRESHOLD)
#                       / (1.0 - HIGH_SPEED_TURN_STEER_THRESHOLD), 1.0)
#       shaping_reward -= HIGH_SPEED_TURN_PENALTY_SCALE * speed_term * turn_term
HIGH_SPEED_TURN_THRESHOLD_KMH = 60.0
HIGH_SPEED_TURN_STEER_THRESHOLD = 0.55
HIGH_SPEED_TURN_PENALTY_SCALE = 0.0

# Penalize carrying high speed toward a wall detected ahead by the front lidar.
# Encourages the agent to lift throttle / brake BEFORE entering a corner, not
# just after the steer input has already started.
#   if speed_km_h > FRONT_WALL_SPEED_THRESHOLD_KMH
#      and front_lidar_min_distance_m < FRONT_WALL_DISTANCE_THRESHOLD_M:
#       proximity = 1 - dist / threshold          (0 at edge → 1 at wall)
#       speed_excess = min((spd - spd_thresh) / norm, 1.0)
#       shaping_reward -= FRONT_WALL_PENALTY_SCALE * proximity * speed_excess
# Uses the forward lidar cone (angle ≤ FRONT_WALL_ANGLE_MAX_DEG from vehicle nose).
FRONT_WALL_PENALTY_SCALE = 0.0
FRONT_WALL_DISTANCE_THRESHOLD_M = 12.0
FRONT_WALL_SPEED_THRESHOLD_KMH = 55.0
FRONT_WALL_SPEED_NORM_KMH = 25.0
FRONT_WALL_ANGLE_MAX_DEG = 30.0

# Penalize unnecessary braking on clear straights. This targets the
# "post-corner one-shot full brake" failure mode.
STRAIGHT_BRAKE_PENALTY_SCALE = 0.0
STRAIGHT_BRAKE_TURN_MAX = 0.20
STRAIGHT_BRAKE_SPEED_THRESHOLD_KMH = 45.0
STRAIGHT_BRAKE_CMD_THRESHOLD = -0.30
STRAIGHT_BRAKE_FRONT_CLEAR_DISTANCE_M = 20.0
STRAIGHT_BRAKE_SIDE_CLEAR_DISTANCE_M = 1.2

# Penalize prolonged low-throttle coasting on clear straights in the medium
# speed range where we expect active acceleration out of corners.
STRAIGHT_COAST_PENALTY_SCALE = 0.0
STRAIGHT_COAST_TURN_MAX = 0.18
STRAIGHT_COAST_THROTTLE_ABS_MAX = 0.10
STRAIGHT_COAST_SPEED_MIN_KMH = 25.0
STRAIGHT_COAST_SPEED_MAX_KMH = 65.0
STRAIGHT_COAST_FRONT_CLEAR_DISTANCE_M = 20.0
STRAIGHT_COAST_SIDE_CLEAR_DISTANCE_M = 1.2

# Penalize "straight-line speed drop with low throttle" right after corner
# exit. Compared with pure coast penalties, this directly targets frames where
# speed is not building back up on clear straights.
STRAIGHT_DECEL_PENALTY_SCALE = 0.0
STRAIGHT_DECEL_TURN_MAX = 0.20
STRAIGHT_DECEL_THROTTLE_ABS_MAX = 0.20
STRAIGHT_DECEL_SPEED_MIN_KMH = 28.0
STRAIGHT_DECEL_SPEED_MAX_KMH = 70.0
STRAIGHT_DECEL_FRONT_CLEAR_DISTANCE_M = 20.0
STRAIGHT_DECEL_SIDE_CLEAR_DISTANCE_M = 1.2
STRAIGHT_DECEL_MIN_ACCEL_KMH_PER_STEP = 0.05
STRAIGHT_DECEL_ACCEL_NORM_KMH_PER_STEP = 0.8

# Optional wrapper-side early termination.
# When enabled, if the episode is not already terminated/truncated, the agent has
# not arrived, and either stall_steps or reverse_steps crosses the thresholds:
#   ego_terminated = True
#   shaping_reward -= EARLY_TERMINATE_PENALTY
ENABLE_WRAPPER_EARLY_TERMINATE = False
EARLY_TERMINATE_STALL_STEPS = 50
EARLY_TERMINATE_REVERSE_STEPS = 15
EARLY_TERMINATE_PENALTY = 3.0

# Recovery shaping after the agent gets stuck. We only reward a successful
# recovery sequence that resumes useful forward progress.
RECOVERY_ARM_STALL_STEPS = 10
RECOVERY_ARM_REVERSE_STEPS = 6
RECOVERY_THROTTLE_THRESHOLD = -0.15
RECOVERY_LOW_SPEED_THRESHOLD_KMH = 8.0
RECOVERY_TURN_THRESHOLD = 0.35
RECOVERY_PROGRESS_THRESHOLD = 1.0e-3
RECOVERY_PROGRESS_SPEED_THRESHOLD_KMH = 10.0
RECOVERY_PROGRESS_BONUS = 0.0
RECOVERY_COOLDOWN_STEPS = 20

# Competitive shaping for versus-style racing:
# - If ego reaches the finish and no opponent has reached it yet, reward a
#   one-time "win the race" bonus.
# - Reward only positive changes in lead gap against the best opponent; do not
#   penalize losing lead.
WIN_RACE_BONUS = 2.0
LEAD_GAP_PROGRESS_BONUS_SCALE = 4.0

# Progress rate bonus: reward actual forward progress (route_delta) directly.
# This is the primary speed signal -- it naturally rewards high speed on
# straights AND efficient cornering (reduced throttle but staying on track).
#   if route_delta > 0:
#       shaping_reward += PROGRESS_RATE_BONUS_SCALE * route_delta
PROGRESS_RATE_BONUS_SCALE = 150.0

# Early acceleration bonus: in the first N steps of each episode, give a
# speed-proportional bonus to encourage fast starts.
#   if step_count <= EARLY_ACCEL_HORIZON:
#       shaping_reward += EARLY_ACCEL_SPEED_SCALE
#                         * min(speed_km_h / EARLY_ACCEL_SPEED_NORM, 1.0)
EARLY_ACCEL_HORIZON = 100
EARLY_ACCEL_SPEED_SCALE = 0.08
EARLY_ACCEL_SPEED_NORM = 75.0

# Early lead bonus: in the first N steps, reward being ahead of the opponent.
#   if step_count <= EARLY_LEAD_HORIZON and lead_gap > 0:
#       shaping_reward += EARLY_LEAD_BONUS_SCALE * min(lead_gap * 50, 1.0)
EARLY_LEAD_HORIZON = 150
EARLY_LEAD_BONUS_SCALE = 0.0

# Overtake bonus: one-time reward when ego passes the opponent (lead_gap
# transitions from <= 0 to > 0).
OVERTAKE_BONUS = 0.0

# Close-range defense bonus: per-step reward for holding a narrow lead,
# encouraging the agent to maintain position when the opponent is close behind.
#   if 0 < lead_gap < CLOSE_RANGE_THRESHOLD:
#       shaping_reward += CLOSE_RANGE_DEFENSE_BONUS
CLOSE_RANGE_THRESHOLD = 0.05
CLOSE_RANGE_DEFENSE_BONUS = 0.0

# Continuous relative-position shaping for versus racing:
# - Signed gap term provides a smooth lagging->leading gradient.
# - Delta term rewards expanding lead and penalizes shrinking lead.
# Keep defaults off to preserve backward compatibility.
RELATIVE_GAP_MARGIN_REWARD_SCALE = 0.0
RELATIVE_GAP_MARGIN_REF_GAP = 0.08
RELATIVE_GAP_DELTA_REWARD_SCALE = 0.0
RELATIVE_GAP_DELTA_LOSS_SCALE = 1.3
RELATIVE_GAP_CATCHUP_DELTA_BONUS_SCALE = 0.0
RELATIVE_GAP_DELTA_REWARD_CLIP = 1.0
STRAIGHT_SPEED_CLEAR_DISTANCE_M = 15.0
STRAIGHT_SPEED_WALL_CLEAR_DISTANCE_M = 4.5
STRAIGHT_SPEED_SIDE_CLEAR_DISTANCE_M = 1.4

# Versus combat-context gating:
# - Detect nearby opponents using geometric distance and a forward cone.
# - Keep a short cooldown to avoid reward/penalty scale flicker.
# - During combat, relax selected soft penalties and line-contact penalties.
COMBAT_OPPONENT_DISTANCE_THRESHOLD_M = 8.0
COMBAT_FRONT_DISTANCE_THRESHOLD_M = 14.0
COMBAT_FRONT_ANGLE_MAX_DEG = 35.0
COMBAT_COOLDOWN_STEPS = 25
COMBAT_SOFT_PENALTY_SCALE = 0.25
COMBAT_STRAIGHT_BRAKE_PENALTY_SCALE = 0.55
COMBAT_EVENT_PENALTY_SCALE = 0.35
COMBAT_HOLD_PENALTY_SCALE = 0.20
COMBAT_POSITIVE_SCALE = 0.35
OPPONENT_DISTANCE_SENTINEL_M = 1.0e6

# Penalize touching the inner yellow broken edge line before the car fully
# hits the wall/sidewalk. This targets the "scrape the inside edge, then
# crash" failure mode in tight bends without punishing ordinary center broken
# white lane markings.
BROKEN_YELLOW_EDGE_PENALTY = 25.0

# Continuous straight-line speed shaping under clear-space conditions.
SPEED_SHAPING_SCALE = 0.0
SPEED_SHAPING_TURN_MAX = 0.22
SPEED_SHAPING_MIN_KMH = 45.0
SPEED_SHAPING_FULL_KMH = 85.0
SPEED_SHAPING_POWER = 1.2
SPEED_SHAPING_THROTTLE_MIN = -1.0
SPEED_SHAPING_FRONT_CLEAR_DISTANCE_M = 18.0
SPEED_SHAPING_SIDE_CLEAR_DISTANCE_M = 1.2
SPEED_SHAPING_FRONT_WALL_CLEAR_DISTANCE_M = 4.5

# Continuous proximity penalties. The farther distance acts as a soft start,
# the nearer distance is where the penalty saturates.
RISK_FRONT_PENALTY_SCALE = 0.0
RISK_FRONT_SPEED_THRESHOLD_KMH = 35.0
RISK_FRONT_SPEED_NORM_KMH = 35.0
RISK_FRONT_DISTANCE_FAR_M = 8.0
RISK_FRONT_DISTANCE_NEAR_M = 2.0
RISK_FRONT_ANGLE_MAX_DEG = 25.0
RISK_FRONT_TURN_MIN = 0.0
RISK_FRONT_STEER_GATE_MAX = 1.0

RISK_SIDE_PENALTY_SCALE = 0.0
RISK_SIDE_SPEED_THRESHOLD_KMH = 35.0
RISK_SIDE_SPEED_NORM_KMH = 35.0
RISK_SIDE_DISTANCE_FAR_M = 2.0
RISK_SIDE_DISTANCE_NEAR_M = 1.1

# Hold penalties after hard events to keep consequences temporally stable.
CRASH_SIDEWALK_HOLD_STEPS = 0
CRASH_SIDEWALK_HOLD_PENALTY = 0.0
OUT_OF_ROAD_HOLD_STEPS = 0
OUT_OF_ROAD_HOLD_PENALTY = 0.0
BROKEN_YELLOW_HOLD_STEPS = 0
BROKEN_YELLOW_HOLD_PENALTY = 0.0

# Apply the main sidewalk/wall crash penalty only when the contact first
# starts. This avoids repeatedly blasting the reward while the car is already
# stuck against the wall.
CRASH_SIDEWALK_EVENT_PENALTY = 25.0

# Penalize entering sharp turns with both high speed and high throttle. This
# is aimed at reducing the "full throttle into the U-turn wall" failure mode.
HIGH_TURN_THROTTLE_PENALTY_SCALE = 4.0
HIGH_TURN_THROTTLE_STEER_THRESHOLD = 0.60
HIGH_TURN_THROTTLE_CMD_THRESHOLD = 0.65
HIGH_TURN_THROTTLE_SPEED_THRESHOLD_KMH = 50.0

# Penalize carrying excessive speed into sharp turns even if the agent has
# already lifted off the throttle. This is intended to create a direct
# incentive for lift/brake behavior before wall contact.
TURN_TARGET_SPEED_PENALTY_SCALE = 4.0
TURN_TARGET_SPEED_STEER_THRESHOLD = 0.70
TURN_TARGET_SPEED_BASE_KMH = 50.0
TURN_TARGET_SPEED_MIN_KMH = 28.0
TURN_TARGET_SPEED_EXCESS_NORM_KMH = 20.0

# Penalize carrying the car too close to the wall before actual line/wall
# contact. This uses the existing 72-dim side_detector signal already present in
# the 161-dim observation, so it stays online-compatible.
NEAR_WALL_PENALTY_SCALE = 4.0
NEAR_WALL_TURN_STEER_THRESHOLD = 0.35
NEAR_WALL_SPEED_THRESHOLD_KMH = 35.0
NEAR_WALL_DISTANCE_THRESHOLD_M = 2.0
NEAR_WALL_ANGLE_MIN_DEG = 0.0
NEAR_WALL_ANGLE_MAX_DEG = 25.0
NEAR_WALL_COOLDOWN_STEPS = 8

DEFAULT_REWARD_CONFIG = {
    "progress_rate_bonus_scale": PROGRESS_RATE_BONUS_SCALE,
    "early_accel_horizon": EARLY_ACCEL_HORIZON,
    "early_accel_speed_scale": EARLY_ACCEL_SPEED_SCALE,
    "early_accel_speed_norm": EARLY_ACCEL_SPEED_NORM,
    "straight_speed_bonus_scale": STRAIGHT_SPEED_BONUS_SCALE,
    "straight_speed_bonus_threshold_kmh": STRAIGHT_SPEED_BONUS_THRESHOLD_KMH,
    "straight_speed_steer_threshold": STRAIGHT_SPEED_STEER_THRESHOLD,
    "straight_speed_bonus_full_kmh": STRAIGHT_SPEED_BONUS_FULL_KMH,
    "straight_speed_bonus_power": STRAIGHT_SPEED_BONUS_POWER,
    "straight_speed_front_wall_angle_max_deg": STRAIGHT_SPEED_FRONT_WALL_ANGLE_MAX_DEG,
    "straight_speed_wall_clear_distance_m": STRAIGHT_SPEED_WALL_CLEAR_DISTANCE_M,
    "straight_speed_side_clear_distance_m": STRAIGHT_SPEED_SIDE_CLEAR_DISTANCE_M,
    "global_speed_bonus_scale": GLOBAL_SPEED_BONUS_SCALE,
    "global_speed_bonus_norm": GLOBAL_SPEED_BONUS_NORM,
    "finish_pace_bonus_scale": FINISH_PACE_BONUS_SCALE,
    "finish_pace_target_steps": FINISH_PACE_TARGET_STEPS,
    "recenter_bonus_scale": RECENTER_BONUS_SCALE,
    "recenter_delta_norm_m": RECENTER_DELTA_NORM_M,
    "recenter_turn_history_steps": RECENTER_TURN_HISTORY_STEPS,
    "recenter_turn_history_threshold": RECENTER_TURN_HISTORY_THRESHOLD,
    "recenter_current_turn_max": RECENTER_CURRENT_TURN_MAX,
    "recenter_speed_threshold_kmh": RECENTER_SPEED_THRESHOLD_KMH,
    "recenter_side_clear_max_m": RECENTER_SIDE_CLEAR_MAX_M,
    "recovery_straight_bonus_scale": RECOVERY_STRAIGHT_BONUS_SCALE,
    "recovery_straight_min_kmh": RECOVERY_STRAIGHT_MIN_KMH,
    "recovery_straight_max_kmh": RECOVERY_STRAIGHT_MAX_KMH,
    "recovery_straight_accel_norm_kmh": RECOVERY_STRAIGHT_ACCEL_NORM_KMH,
    "recovery_straight_turn_history_steps": RECOVERY_STRAIGHT_TURN_HISTORY_STEPS,
    "recovery_straight_turn_history_threshold": RECOVERY_STRAIGHT_TURN_HISTORY_THRESHOLD,
    "recovery_straight_current_turn_max": RECOVERY_STRAIGHT_CURRENT_TURN_MAX,
    "side_clear_penalty_scale": SIDE_CLEAR_PENALTY_SCALE,
    "side_clear_speed_threshold_kmh": SIDE_CLEAR_SPEED_THRESHOLD_KMH,
    "side_clear_warn_center_m": SIDE_CLEAR_WARN_CENTER_M,
    "side_clear_hard_center_m": SIDE_CLEAR_HARD_CENTER_M,
    "side_clear_angle_min_deg": SIDE_CLEAR_ANGLE_MIN_DEG,
    "side_clear_angle_max_deg": SIDE_CLEAR_ANGLE_MAX_DEG,
    "stuck_behind_penalty": STUCK_BEHIND_PENALTY,
    "stuck_behind_steps": STUCK_BEHIND_STEPS,
    "stuck_behind_distance_threshold_m": STUCK_BEHIND_DISTANCE_THRESHOLD_M,
    "stuck_behind_angle_max_deg": STUCK_BEHIND_ANGLE_MAX_DEG,
    "stuck_behind_cooldown_steps": STUCK_BEHIND_COOLDOWN_STEPS,
    "crash_sidewalk_event_penalty": CRASH_SIDEWALK_EVENT_PENALTY,
    "broken_yellow_edge_penalty": BROKEN_YELLOW_EDGE_PENALTY,
    "high_turn_throttle_penalty_scale": HIGH_TURN_THROTTLE_PENALTY_SCALE,
    "high_turn_throttle_steer_threshold": HIGH_TURN_THROTTLE_STEER_THRESHOLD,
    "high_turn_throttle_cmd_threshold": HIGH_TURN_THROTTLE_CMD_THRESHOLD,
    "high_turn_throttle_speed_threshold_kmh": HIGH_TURN_THROTTLE_SPEED_THRESHOLD_KMH,
    "turn_target_speed_penalty_scale": TURN_TARGET_SPEED_PENALTY_SCALE,
    "turn_target_speed_steer_threshold": TURN_TARGET_SPEED_STEER_THRESHOLD,
    "turn_target_speed_base_kmh": TURN_TARGET_SPEED_BASE_KMH,
    "turn_target_speed_min_kmh": TURN_TARGET_SPEED_MIN_KMH,
    "turn_target_speed_excess_norm_kmh": TURN_TARGET_SPEED_EXCESS_NORM_KMH,
    "near_wall_penalty_scale": NEAR_WALL_PENALTY_SCALE,
    "near_wall_turn_steer_threshold": NEAR_WALL_TURN_STEER_THRESHOLD,
    "near_wall_speed_threshold_kmh": NEAR_WALL_SPEED_THRESHOLD_KMH,
    "near_wall_distance_threshold_m": NEAR_WALL_DISTANCE_THRESHOLD_M,
    "near_wall_angle_min_deg": NEAR_WALL_ANGLE_MIN_DEG,
    "near_wall_angle_max_deg": NEAR_WALL_ANGLE_MAX_DEG,
    "near_wall_cooldown_steps": NEAR_WALL_COOLDOWN_STEPS,
    "front_wall_penalty_scale": FRONT_WALL_PENALTY_SCALE,
    "front_wall_distance_threshold_m": FRONT_WALL_DISTANCE_THRESHOLD_M,
    "front_wall_speed_threshold_kmh": FRONT_WALL_SPEED_THRESHOLD_KMH,
    "front_wall_speed_norm_kmh": FRONT_WALL_SPEED_NORM_KMH,
    "front_wall_angle_max_deg": FRONT_WALL_ANGLE_MAX_DEG,
    "front_wall_steer_gate_max": 1.0,
    "speed_shaping_scale": SPEED_SHAPING_SCALE,
    "speed_shaping_turn_max": SPEED_SHAPING_TURN_MAX,
    "speed_shaping_min_kmh": SPEED_SHAPING_MIN_KMH,
    "speed_shaping_full_kmh": SPEED_SHAPING_FULL_KMH,
    "speed_shaping_power": SPEED_SHAPING_POWER,
    "speed_shaping_throttle_min": SPEED_SHAPING_THROTTLE_MIN,
    "speed_shaping_front_clear_distance_m": SPEED_SHAPING_FRONT_CLEAR_DISTANCE_M,
    "speed_shaping_side_clear_distance_m": SPEED_SHAPING_SIDE_CLEAR_DISTANCE_M,
    "speed_shaping_front_wall_clear_distance_m": SPEED_SHAPING_FRONT_WALL_CLEAR_DISTANCE_M,
    "risk_front_penalty_scale": RISK_FRONT_PENALTY_SCALE,
    "risk_front_speed_threshold_kmh": RISK_FRONT_SPEED_THRESHOLD_KMH,
    "risk_front_speed_norm_kmh": RISK_FRONT_SPEED_NORM_KMH,
    "risk_front_distance_far_m": RISK_FRONT_DISTANCE_FAR_M,
    "risk_front_distance_near_m": RISK_FRONT_DISTANCE_NEAR_M,
    "risk_front_angle_max_deg": RISK_FRONT_ANGLE_MAX_DEG,
    "risk_front_turn_min": RISK_FRONT_TURN_MIN,
    "risk_front_steer_gate_max": RISK_FRONT_STEER_GATE_MAX,
    "risk_side_penalty_scale": RISK_SIDE_PENALTY_SCALE,
    "risk_side_speed_threshold_kmh": RISK_SIDE_SPEED_THRESHOLD_KMH,
    "risk_side_speed_norm_kmh": RISK_SIDE_SPEED_NORM_KMH,
    "risk_side_distance_far_m": RISK_SIDE_DISTANCE_FAR_M,
    "risk_side_distance_near_m": RISK_SIDE_DISTANCE_NEAR_M,
    "straight_brake_penalty_scale": STRAIGHT_BRAKE_PENALTY_SCALE,
    "straight_brake_turn_max": STRAIGHT_BRAKE_TURN_MAX,
    "straight_brake_speed_threshold_kmh": STRAIGHT_BRAKE_SPEED_THRESHOLD_KMH,
    "straight_brake_cmd_threshold": STRAIGHT_BRAKE_CMD_THRESHOLD,
    "straight_brake_front_clear_distance_m": STRAIGHT_BRAKE_FRONT_CLEAR_DISTANCE_M,
    "straight_brake_side_clear_distance_m": STRAIGHT_BRAKE_SIDE_CLEAR_DISTANCE_M,
    "straight_coast_penalty_scale": STRAIGHT_COAST_PENALTY_SCALE,
    "straight_coast_turn_max": STRAIGHT_COAST_TURN_MAX,
    "straight_coast_throttle_abs_max": STRAIGHT_COAST_THROTTLE_ABS_MAX,
    "straight_coast_speed_min_kmh": STRAIGHT_COAST_SPEED_MIN_KMH,
    "straight_coast_speed_max_kmh": STRAIGHT_COAST_SPEED_MAX_KMH,
    "straight_coast_front_clear_distance_m": STRAIGHT_COAST_FRONT_CLEAR_DISTANCE_M,
    "straight_coast_side_clear_distance_m": STRAIGHT_COAST_SIDE_CLEAR_DISTANCE_M,
    "straight_decel_penalty_scale": STRAIGHT_DECEL_PENALTY_SCALE,
    "straight_decel_turn_max": STRAIGHT_DECEL_TURN_MAX,
    "straight_decel_throttle_abs_max": STRAIGHT_DECEL_THROTTLE_ABS_MAX,
    "straight_decel_speed_min_kmh": STRAIGHT_DECEL_SPEED_MIN_KMH,
    "straight_decel_speed_max_kmh": STRAIGHT_DECEL_SPEED_MAX_KMH,
    "straight_decel_front_clear_distance_m": STRAIGHT_DECEL_FRONT_CLEAR_DISTANCE_M,
    "straight_decel_side_clear_distance_m": STRAIGHT_DECEL_SIDE_CLEAR_DISTANCE_M,
    "straight_decel_min_accel_kmh_per_step": STRAIGHT_DECEL_MIN_ACCEL_KMH_PER_STEP,
    "straight_decel_accel_norm_kmh_per_step": STRAIGHT_DECEL_ACCEL_NORM_KMH_PER_STEP,
    "hold_lead_bonus_scale": 0.0,
    "hold_lead_ref_gap": 0.02,
    "fall_behind_event_penalty": 0.0,
    "relative_gap_margin_reward_scale": RELATIVE_GAP_MARGIN_REWARD_SCALE,
    "relative_gap_margin_ref_gap": RELATIVE_GAP_MARGIN_REF_GAP,
    "relative_gap_delta_reward_scale": RELATIVE_GAP_DELTA_REWARD_SCALE,
    "relative_gap_delta_loss_scale": RELATIVE_GAP_DELTA_LOSS_SCALE,
    "relative_gap_catchup_delta_bonus_scale": RELATIVE_GAP_CATCHUP_DELTA_BONUS_SCALE,
    "relative_gap_delta_reward_clip": RELATIVE_GAP_DELTA_REWARD_CLIP,
    "combat_opponent_distance_threshold_m": COMBAT_OPPONENT_DISTANCE_THRESHOLD_M,
    "combat_front_distance_threshold_m": COMBAT_FRONT_DISTANCE_THRESHOLD_M,
    "combat_front_angle_max_deg": COMBAT_FRONT_ANGLE_MAX_DEG,
    "combat_cooldown_steps": COMBAT_COOLDOWN_STEPS,
    "combat_soft_penalty_scale": COMBAT_SOFT_PENALTY_SCALE,
    "combat_straight_brake_penalty_scale": COMBAT_STRAIGHT_BRAKE_PENALTY_SCALE,
    "combat_event_penalty_scale": COMBAT_EVENT_PENALTY_SCALE,
    "combat_hold_penalty_scale": COMBAT_HOLD_PENALTY_SCALE,
    "combat_positive_scale": COMBAT_POSITIVE_SCALE,
    "enable_wrapper_early_terminate": ENABLE_WRAPPER_EARLY_TERMINATE,
    "early_terminate_stall_steps": EARLY_TERMINATE_STALL_STEPS,
    "early_terminate_reverse_steps": EARLY_TERMINATE_REVERSE_STEPS,
    "early_terminate_penalty": EARLY_TERMINATE_PENALTY,
    "crash_sidewalk_hold_steps": CRASH_SIDEWALK_HOLD_STEPS,
    "crash_sidewalk_hold_penalty": CRASH_SIDEWALK_HOLD_PENALTY,
    "out_of_road_hold_steps": OUT_OF_ROAD_HOLD_STEPS,
    "out_of_road_hold_penalty": OUT_OF_ROAD_HOLD_PENALTY,
    "broken_yellow_hold_steps": BROKEN_YELLOW_HOLD_STEPS,
    "broken_yellow_hold_penalty": BROKEN_YELLOW_HOLD_PENALTY,
}


def build_reward_config(extra_reward_config=None, reward_config=None):
    resolved = copy.deepcopy(DEFAULT_REWARD_CONFIG)
    for config_name, raw_config in (
        ("extra_config.reward_config", extra_reward_config),
        ("reward_config", reward_config),
    ):
        if raw_config is None:
            continue
        if not isinstance(raw_config, dict):
            raise ValueError(f"{config_name} must be a mapping or null.")
        unknown_keys = sorted(set(raw_config) - set(DEFAULT_REWARD_CONFIG))
        if unknown_keys:
            raise ValueError(
                f"Unknown {config_name} keys: {', '.join(unknown_keys)}"
            )
        resolved.update(raw_config)
    return resolved


def random_opponent(obs, agent_id):
    return np.random.uniform(-1, 1, size=(2,)).astype(np.float32)


def aggressive_opponent(obs, agent_id):
    return np.array([0.0, 1.0], dtype=np.float32)


def still_opponent(obs, agent_id):
    return np.array([0.0, 0.0], dtype=np.float32)


OPPONENT_POLICIES = {
    "random": random_opponent,
    "aggressive": aggressive_opponent,
    "still": still_opponent,
}


class SelfPlayOpponent:
    """Fixed external agent opponent loaded from an exported agent directory."""

    def __init__(self, agent_dir=None):
        self._policy_cls = None
        self._policies = {}
        if agent_dir:
            self.load(agent_dir)

    def load(self, agent_dir):
        self._policy_cls = load_policy_class(agent_dir)
        self._policies = {}

    def reset(self):
        for policy in self._policies.values():
            policy.reset()

    def __call__(self, obs, agent_id):
        if self._policy_cls is None:
            return aggressive_opponent(obs, agent_id)

        if agent_id not in self._policies:
            self._policies[agent_id] = self._policy_cls()

        action = self._policies[agent_id](obs)
        return np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)


class MixedOpponentPool:
    """Episode-level sampler over built-in and exported opponents."""

    def __init__(self, opponent_mix, random_seed=None):
        self._rng = np.random.default_rng(random_seed)
        self._entries = []
        weights = []
        for entry in opponent_mix:
            if entry["type"] == "policy":
                source = OPPONENT_POLICIES[entry["name"]]
            else:
                source = SelfPlayOpponent(entry["path"])
            self._entries.append(
                {
                    "label": entry["label"],
                    "source": source,
                }
            )
            weights.append(float(entry["weight"]))

        self._weights = np.asarray(weights, dtype=np.float64)
        self._current_entry = None
        self.current_label = None

    def reseed(self, seed=None):
        self._rng = np.random.default_rng(seed)

    def sample(self):
        index = int(self._rng.choice(len(self._entries), p=self._weights))
        self._current_entry = self._entries[index]
        self.current_label = self._current_entry["label"]
        source = self._current_entry["source"]
        if hasattr(source, "reset"):
            source.reset()
        return self.current_label

    def reset(self):
        if self._current_entry is None:
            return
        source = self._current_entry["source"]
        if hasattr(source, "reset"):
            source.reset()

    def __call__(self, obs, agent_id):
        if self._current_entry is None:
            self.sample()
        return self._current_entry["source"](obs, agent_id)


class RacingEnv(gymnasium.Env):
    """
    Single-agent wrapper around MultiAgentRacingEnv.

    Supports curriculum learning by adjusting opponent count and policies.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        num_agents=2,
        opponent_policy="aggressive",
        opponent_agent_dir=None,
        opponent_mix=None,
        map_name=None,
        map_names=None,
        extra_config=None,
        reward_config=None,
        render_mode=None,
        random_seed=None,
        enable_win_race_bonus=True,
        enable_lead_gap_bonus=True,
        win_race_bonus=WIN_RACE_BONUS,
        lead_gap_progress_bonus_scale=LEAD_GAP_PROGRESS_BONUS_SCALE,
    ):
        super().__init__()

        if opponent_mix is not None and (
            opponent_agent_dir is not None or opponent_policy is not None
        ):
            raise ValueError(
                "opponent_mix is mutually exclusive with opponent_policy and opponent_agent_dir."
            )

        if opponent_agent_dir and opponent_policy is not None:
            raise ValueError(
                "opponent_policy and opponent_agent_dir are mutually exclusive."
            )

        if map_name and map_names:
            raise ValueError("map_name and map_names are mutually exclusive.")

        self._fixed_map_name = map_name
        self._map_names = list(map_names or [])
        self._rng = np.random.default_rng(random_seed)
        self._map_restore = None
        self._current_map_name = None
        self._current_map_name = self._choose_map_name()
        self._enable_win_race_bonus = bool(enable_win_race_bonus)
        self._enable_lead_gap_bonus = bool(enable_lead_gap_bonus)
        self._win_race_bonus = float(win_race_bonus)
        self._lead_gap_progress_bonus_scale = float(lead_gap_progress_bonus_scale)
        extra_config = copy.deepcopy(extra_config) if extra_config else {}
        extra_reward_config = extra_config.pop("reward_config", None)
        self._reward_config = build_reward_config(
            extra_reward_config=extra_reward_config,
            reward_config=reward_config,
        )
        self._progress_rate_bonus_scale = float(
            self._reward_config["progress_rate_bonus_scale"]
        )
        self._early_accel_horizon = int(self._reward_config["early_accel_horizon"])
        self._early_accel_speed_scale = float(
            self._reward_config["early_accel_speed_scale"]
        )
        self._early_accel_speed_norm = float(
            self._reward_config["early_accel_speed_norm"]
        )
        self._straight_speed_bonus_scale = float(
            self._reward_config["straight_speed_bonus_scale"]
        )
        self._straight_speed_bonus_threshold_kmh = float(
            self._reward_config["straight_speed_bonus_threshold_kmh"]
        )
        self._straight_speed_steer_threshold = float(
            self._reward_config["straight_speed_steer_threshold"]
        )
        self._straight_speed_bonus_full_kmh = float(
            self._reward_config["straight_speed_bonus_full_kmh"]
        )
        self._straight_speed_bonus_power = float(
            self._reward_config["straight_speed_bonus_power"]
        )
        self._straight_speed_front_wall_angle_max_deg = float(
            self._reward_config["straight_speed_front_wall_angle_max_deg"]
        )
        self._straight_speed_wall_clear_distance_m = float(
            self._reward_config["straight_speed_wall_clear_distance_m"]
        )
        self._straight_speed_side_clear_distance_m = float(
            self._reward_config["straight_speed_side_clear_distance_m"]
        )
        self._global_speed_bonus_scale = float(
            self._reward_config["global_speed_bonus_scale"]
        )
        self._global_speed_bonus_norm = float(
            self._reward_config["global_speed_bonus_norm"]
        )
        self._finish_pace_bonus_scale = float(
            self._reward_config["finish_pace_bonus_scale"]
        )
        self._finish_pace_target_steps = int(
            self._reward_config["finish_pace_target_steps"]
        )
        self._recenter_bonus_scale = float(
            self._reward_config["recenter_bonus_scale"]
        )
        self._recenter_delta_norm_m = float(
            self._reward_config["recenter_delta_norm_m"]
        )
        self._recenter_turn_history_steps = int(
            self._reward_config["recenter_turn_history_steps"]
        )
        self._recenter_turn_history_threshold = float(
            self._reward_config["recenter_turn_history_threshold"]
        )
        self._recenter_current_turn_max = float(
            self._reward_config["recenter_current_turn_max"]
        )
        self._recenter_speed_threshold_kmh = float(
            self._reward_config["recenter_speed_threshold_kmh"]
        )
        self._recenter_side_clear_max_m = float(
            self._reward_config["recenter_side_clear_max_m"]
        )
        self._recovery_straight_bonus_scale = float(
            self._reward_config["recovery_straight_bonus_scale"]
        )
        self._recovery_straight_min_kmh = float(
            self._reward_config["recovery_straight_min_kmh"]
        )
        self._recovery_straight_max_kmh = float(
            self._reward_config["recovery_straight_max_kmh"]
        )
        self._recovery_straight_accel_norm_kmh = float(
            self._reward_config["recovery_straight_accel_norm_kmh"]
        )
        self._recovery_straight_turn_history_steps = int(
            self._reward_config["recovery_straight_turn_history_steps"]
        )
        self._recovery_straight_turn_history_threshold = float(
            self._reward_config["recovery_straight_turn_history_threshold"]
        )
        self._recovery_straight_current_turn_max = float(
            self._reward_config["recovery_straight_current_turn_max"]
        )
        self._side_clear_penalty_scale = float(
            self._reward_config["side_clear_penalty_scale"]
        )
        self._side_clear_speed_threshold_kmh = float(
            self._reward_config["side_clear_speed_threshold_kmh"]
        )
        self._side_clear_warn_center_m = float(
            self._reward_config["side_clear_warn_center_m"]
        )
        self._side_clear_hard_center_m = float(
            self._reward_config["side_clear_hard_center_m"]
        )
        self._side_clear_angle_min_deg = float(
            self._reward_config["side_clear_angle_min_deg"]
        )
        self._side_clear_angle_max_deg = float(
            self._reward_config["side_clear_angle_max_deg"]
        )
        self._stuck_behind_penalty = float(self._reward_config["stuck_behind_penalty"])
        self._stuck_behind_steps_required = int(
            self._reward_config["stuck_behind_steps"]
        )
        self._stuck_behind_distance_threshold_m = float(
            self._reward_config["stuck_behind_distance_threshold_m"]
        )
        self._stuck_behind_angle_max_deg = float(
            self._reward_config["stuck_behind_angle_max_deg"]
        )
        self._stuck_behind_cooldown_steps = int(
            self._reward_config["stuck_behind_cooldown_steps"]
        )
        self._crash_sidewalk_event_penalty = float(
            self._reward_config["crash_sidewalk_event_penalty"]
        )
        self._broken_yellow_edge_penalty = float(
            self._reward_config["broken_yellow_edge_penalty"]
        )
        self._high_turn_throttle_penalty_scale = float(
            self._reward_config["high_turn_throttle_penalty_scale"]
        )
        self._high_turn_throttle_steer_threshold = float(
            self._reward_config["high_turn_throttle_steer_threshold"]
        )
        self._high_turn_throttle_cmd_threshold = float(
            self._reward_config["high_turn_throttle_cmd_threshold"]
        )
        self._high_turn_throttle_speed_threshold_kmh = float(
            self._reward_config["high_turn_throttle_speed_threshold_kmh"]
        )
        self._turn_target_speed_penalty_scale = float(
            self._reward_config["turn_target_speed_penalty_scale"]
        )
        self._turn_target_speed_steer_threshold = float(
            self._reward_config["turn_target_speed_steer_threshold"]
        )
        self._turn_target_speed_base_kmh = float(
            self._reward_config["turn_target_speed_base_kmh"]
        )
        self._turn_target_speed_min_kmh = float(
            self._reward_config["turn_target_speed_min_kmh"]
        )
        self._turn_target_speed_excess_norm_kmh = float(
            self._reward_config["turn_target_speed_excess_norm_kmh"]
        )
        self._near_wall_penalty_scale = float(
            self._reward_config["near_wall_penalty_scale"]
        )
        self._near_wall_turn_steer_threshold = float(
            self._reward_config["near_wall_turn_steer_threshold"]
        )
        self._near_wall_speed_threshold_kmh = float(
            self._reward_config["near_wall_speed_threshold_kmh"]
        )
        self._near_wall_distance_threshold_m = float(
            self._reward_config["near_wall_distance_threshold_m"]
        )
        self._near_wall_angle_min_deg = float(
            self._reward_config["near_wall_angle_min_deg"]
        )
        self._near_wall_angle_max_deg = float(
            self._reward_config["near_wall_angle_max_deg"]
        )
        self._near_wall_cooldown_steps = int(
            self._reward_config["near_wall_cooldown_steps"]
        )
        self._front_wall_penalty_scale = float(
            self._reward_config["front_wall_penalty_scale"]
        )
        self._front_wall_distance_threshold_m = float(
            self._reward_config["front_wall_distance_threshold_m"]
        )
        self._front_wall_speed_threshold_kmh = float(
            self._reward_config["front_wall_speed_threshold_kmh"]
        )
        self._front_wall_speed_norm_kmh = float(
            self._reward_config["front_wall_speed_norm_kmh"]
        )
        self._front_wall_angle_max_deg = float(
            self._reward_config["front_wall_angle_max_deg"]
        )
        self._front_wall_steer_gate_max = float(
            self._reward_config["front_wall_steer_gate_max"]
        )
        self._speed_shaping_scale = float(self._reward_config["speed_shaping_scale"])
        self._speed_shaping_turn_max = float(
            self._reward_config["speed_shaping_turn_max"]
        )
        self._speed_shaping_min_kmh = float(
            self._reward_config["speed_shaping_min_kmh"]
        )
        self._speed_shaping_full_kmh = float(
            self._reward_config["speed_shaping_full_kmh"]
        )
        self._speed_shaping_power = float(self._reward_config["speed_shaping_power"])
        self._speed_shaping_throttle_min = float(
            self._reward_config["speed_shaping_throttle_min"]
        )
        self._speed_shaping_front_clear_distance_m = float(
            self._reward_config["speed_shaping_front_clear_distance_m"]
        )
        self._speed_shaping_side_clear_distance_m = float(
            self._reward_config["speed_shaping_side_clear_distance_m"]
        )
        self._speed_shaping_front_wall_clear_distance_m = float(
            self._reward_config["speed_shaping_front_wall_clear_distance_m"]
        )
        self._risk_front_penalty_scale = float(
            self._reward_config["risk_front_penalty_scale"]
        )
        self._risk_front_speed_threshold_kmh = float(
            self._reward_config["risk_front_speed_threshold_kmh"]
        )
        self._risk_front_speed_norm_kmh = float(
            self._reward_config["risk_front_speed_norm_kmh"]
        )
        self._risk_front_distance_far_m = float(
            self._reward_config["risk_front_distance_far_m"]
        )
        self._risk_front_distance_near_m = float(
            self._reward_config["risk_front_distance_near_m"]
        )
        self._risk_front_angle_max_deg = float(
            self._reward_config["risk_front_angle_max_deg"]
        )
        self._risk_front_turn_min = float(self._reward_config["risk_front_turn_min"])
        self._risk_front_steer_gate_max = float(
            self._reward_config["risk_front_steer_gate_max"]
        )
        self._risk_side_penalty_scale = float(
            self._reward_config["risk_side_penalty_scale"]
        )
        self._risk_side_speed_threshold_kmh = float(
            self._reward_config["risk_side_speed_threshold_kmh"]
        )
        self._risk_side_speed_norm_kmh = float(
            self._reward_config["risk_side_speed_norm_kmh"]
        )
        self._risk_side_distance_far_m = float(
            self._reward_config["risk_side_distance_far_m"]
        )
        self._risk_side_distance_near_m = float(
            self._reward_config["risk_side_distance_near_m"]
        )
        self._straight_brake_penalty_scale = float(
            self._reward_config["straight_brake_penalty_scale"]
        )
        self._straight_brake_turn_max = float(
            self._reward_config["straight_brake_turn_max"]
        )
        self._straight_brake_speed_threshold_kmh = float(
            self._reward_config["straight_brake_speed_threshold_kmh"]
        )
        self._straight_brake_cmd_threshold = float(
            self._reward_config["straight_brake_cmd_threshold"]
        )
        self._straight_brake_front_clear_distance_m = float(
            self._reward_config["straight_brake_front_clear_distance_m"]
        )
        self._straight_brake_side_clear_distance_m = float(
            self._reward_config["straight_brake_side_clear_distance_m"]
        )
        self._straight_coast_penalty_scale = float(
            self._reward_config["straight_coast_penalty_scale"]
        )
        self._straight_coast_turn_max = float(
            self._reward_config["straight_coast_turn_max"]
        )
        self._straight_coast_throttle_abs_max = float(
            self._reward_config["straight_coast_throttle_abs_max"]
        )
        self._straight_coast_speed_min_kmh = float(
            self._reward_config["straight_coast_speed_min_kmh"]
        )
        self._straight_coast_speed_max_kmh = float(
            self._reward_config["straight_coast_speed_max_kmh"]
        )
        self._straight_coast_front_clear_distance_m = float(
            self._reward_config["straight_coast_front_clear_distance_m"]
        )
        self._straight_coast_side_clear_distance_m = float(
            self._reward_config["straight_coast_side_clear_distance_m"]
        )
        self._straight_decel_penalty_scale = float(
            self._reward_config["straight_decel_penalty_scale"]
        )
        self._straight_decel_turn_max = float(
            self._reward_config["straight_decel_turn_max"]
        )
        self._straight_decel_throttle_abs_max = float(
            self._reward_config["straight_decel_throttle_abs_max"]
        )
        self._straight_decel_speed_min_kmh = float(
            self._reward_config["straight_decel_speed_min_kmh"]
        )
        self._straight_decel_speed_max_kmh = float(
            self._reward_config["straight_decel_speed_max_kmh"]
        )
        self._straight_decel_front_clear_distance_m = float(
            self._reward_config["straight_decel_front_clear_distance_m"]
        )
        self._straight_decel_side_clear_distance_m = float(
            self._reward_config["straight_decel_side_clear_distance_m"]
        )
        self._straight_decel_min_accel_kmh_per_step = float(
            self._reward_config["straight_decel_min_accel_kmh_per_step"]
        )
        self._straight_decel_accel_norm_kmh_per_step = float(
            self._reward_config["straight_decel_accel_norm_kmh_per_step"]
        )
        self._hold_lead_bonus_scale = float(
            self._reward_config["hold_lead_bonus_scale"]
        )
        self._hold_lead_ref_gap = float(self._reward_config["hold_lead_ref_gap"])
        self._fall_behind_event_penalty = float(
            self._reward_config["fall_behind_event_penalty"]
        )
        self._relative_gap_margin_reward_scale = float(
            self._reward_config["relative_gap_margin_reward_scale"]
        )
        self._relative_gap_margin_ref_gap = float(
            self._reward_config["relative_gap_margin_ref_gap"]
        )
        self._relative_gap_delta_reward_scale = float(
            self._reward_config["relative_gap_delta_reward_scale"]
        )
        self._relative_gap_delta_loss_scale = float(
            self._reward_config["relative_gap_delta_loss_scale"]
        )
        self._relative_gap_catchup_delta_bonus_scale = float(
            self._reward_config["relative_gap_catchup_delta_bonus_scale"]
        )
        self._relative_gap_delta_reward_clip = float(
            self._reward_config["relative_gap_delta_reward_clip"]
        )
        self._combat_opponent_distance_threshold_m = float(
            self._reward_config["combat_opponent_distance_threshold_m"]
        )
        self._combat_front_distance_threshold_m = float(
            self._reward_config["combat_front_distance_threshold_m"]
        )
        self._combat_front_angle_max_deg = float(
            self._reward_config["combat_front_angle_max_deg"]
        )
        self._combat_cooldown_steps = int(self._reward_config["combat_cooldown_steps"])
        self._combat_soft_penalty_scale = float(
            self._reward_config["combat_soft_penalty_scale"]
        )
        self._combat_straight_brake_penalty_scale = float(
            self._reward_config["combat_straight_brake_penalty_scale"]
        )
        self._combat_event_penalty_scale = float(
            self._reward_config["combat_event_penalty_scale"]
        )
        self._combat_hold_penalty_scale = float(
            self._reward_config["combat_hold_penalty_scale"]
        )
        self._combat_positive_scale = float(
            self._reward_config["combat_positive_scale"]
        )
        self._enable_wrapper_early_terminate = bool(
            self._reward_config["enable_wrapper_early_terminate"]
        )
        self._early_terminate_stall_steps = int(
            self._reward_config["early_terminate_stall_steps"]
        )
        self._early_terminate_reverse_steps = int(
            self._reward_config["early_terminate_reverse_steps"]
        )
        self._early_terminate_penalty = float(
            self._reward_config["early_terminate_penalty"]
        )
        self._crash_sidewalk_hold_steps = int(
            self._reward_config["crash_sidewalk_hold_steps"]
        )
        self._crash_sidewalk_hold_penalty = float(
            self._reward_config["crash_sidewalk_hold_penalty"]
        )
        self._out_of_road_hold_steps = int(
            self._reward_config["out_of_road_hold_steps"]
        )
        self._out_of_road_hold_penalty = float(
            self._reward_config["out_of_road_hold_penalty"]
        )
        self._broken_yellow_hold_steps = int(
            self._reward_config["broken_yellow_hold_steps"]
        )
        self._broken_yellow_hold_penalty = float(
            self._reward_config["broken_yellow_hold_penalty"]
        )

        self._base_config = {
            "num_agents": num_agents,
            "use_render": render_mode == "human",
            "crash_done": False,
            "crash_vehicle_done": False,
            "crash_vehicle_penalty": 0.0,
            "crash_sidewalk_penalty": 0.0,
            "success_reward": 15.0,
            "speed_reward": 0.2,
            "idle_penalty": 2.0,
            "out_of_road_done": True,
            "allow_respawn": False,
            "horizon": 3000,
            "map_config": {
                "lane_num": max(2, num_agents),
                "exit_length": 20,
                "bottle_lane_num": max(4, num_agents),
                "neck_lane_num": 1,
                "neck_length": 20,
            },
        }
        if extra_config:
            self._base_config.update(extra_config)

        self.env = None
        self.num_agents = num_agents
        self.ego_id = "agent0"

        self._opponent_agent_dir = opponent_agent_dir
        self._opponent_mix = copy.deepcopy(opponent_mix) if opponent_mix else None
        if self._opponent_mix:
            self._opponent_fn = MixedOpponentPool(
                self._opponent_mix, random_seed=random_seed
            )
            self._opponent_label = None
        elif opponent_agent_dir:
            self._opponent_fn = SelfPlayOpponent(opponent_agent_dir)
            self._opponent_label = os.path.basename(
                os.path.normpath(opponent_agent_dir)
            )
        elif isinstance(opponent_policy, str):
            self._opponent_fn = OPPONENT_POLICIES[opponent_policy]
            self._opponent_label = opponent_policy
        else:
            self._opponent_fn = opponent_policy
            self._opponent_label = getattr(opponent_policy, "__name__", "custom")

        self._build_env(self._current_map_name)
        self._initialize_side_detector_geometry()

        # Get spaces
        temp_obs, _ = self.env.reset()
        sample_id = list(temp_obs.keys())[0]
        self.observation_space = self.env.observation_space[sample_id]
        self.action_space = self.env.action_space[sample_id]
        self._last_ego_obs = temp_obs.get(
            self.ego_id, np.zeros(self.observation_space.shape)
        )
        self._opponent_obs = {k: v for k, v in temp_obs.items() if k != self.ego_id}
        self._opponent_route_completions = {
            k: 0.0 for k in temp_obs.keys() if k != self.ego_id
        }
        self._opponents_arrived = set()
        self._prev_route_completion = 0.0
        self._prev_lead_gap = 0.0
        self._stall_steps = 0
        self._reverse_steps = 0
        self._near_wall_cooldown = 0
        self._combat_cooldown_remaining = 0
        self._recovery_armed = False
        self._recovery_ready = False
        self._recovery_cooldown = 0
        self._recent_turn_history = deque(
            maxlen=max(
                self._recenter_turn_history_steps,
                self._recovery_straight_turn_history_steps,
                1,
            )
        )
        self._prev_speed_km_h = 0.0
        self._step_count = 0
        self._win_race_bonus_applied = False
        self._prev_crash_sidewalk = False
        self._prev_out_of_road = False
        self._prev_broken_yellow_edge = False
        self._crash_sidewalk_hold_remaining = 0
        self._out_of_road_hold_remaining = 0
        self._broken_yellow_hold_remaining = 0
        self.env.close()
        self._build_env(self._current_map_name)
        self._initialize_side_detector_geometry()

    def _choose_map_name(self):
        if self._map_names:
            return str(self._rng.choice(self._map_names))
        if self._fixed_map_name:
            return self._fixed_map_name
        return "circuit"

    def _set_map_patch(self, map_name):
        if map_name not in RACING_MAPS:
            raise ValueError(
                f"Unknown training map '{map_name}'. Available: {sorted(RACING_MAPS)}"
            )

        if self._map_restore is not None:
            self._map_restore()
        self._map_restore = set_racing_map(map_name)
        self._current_map_name = map_name

    def _build_env(self, map_name):
        self._set_map_patch(map_name)
        self.env = MultiAgentRacingEnv(copy.deepcopy(self._base_config))

    def _initialize_side_detector_geometry(self):
        vehicle_config = getattr(self.env, "config", {}).get("vehicle_config", {})
        side_detector_config = vehicle_config.get("side_detector", {})
        self._side_detector_num_lasers = int(side_detector_config.get("num_lasers", 72))
        self._side_detector_distance = float(side_detector_config.get("distance", 50.0))
        self._side_detector_start_phase_offset_deg = 90.0
        self._side_detector_relative_angles_deg = self._compute_relative_angles_deg(
            self._side_detector_num_lasers,
            self._side_detector_start_phase_offset_deg,
        )
        lidar_config = vehicle_config.get("lidar", {})
        self._lidar_num_lasers = int(lidar_config.get("num_lasers", 72))
        self._lidar_distance = float(lidar_config.get("distance", 50.0))
        self._lidar_relative_angles_deg = self._compute_relative_angles_deg(
            self._lidar_num_lasers,
            0.0,
        )

    @staticmethod
    def _compute_relative_angles_deg(num_lasers, start_phase_offset_deg):
        if num_lasers <= 0:
            return np.asarray([], dtype=np.float32)
        angles_deg = (
            np.arange(num_lasers, dtype=np.float32) * (360.0 / float(num_lasers))
            + float(start_phase_offset_deg)
        )
        return ((angles_deg + 180.0) % 360.0) - 180.0

    @staticmethod
    def _safe_ramp(value, start, full, power=1.0):
        span = max(full - start, 1e-6)
        frac = np.clip((value - start) / span, 0.0, 1.0)
        return float(frac ** max(power, 1e-6))

    @staticmethod
    def _proximity_penalty(distance_m, far_m, near_m):
        if far_m <= near_m:
            far_m = near_m + 1e-6
        frac = np.clip((far_m - distance_m) / (far_m - near_m), 0.0, 1.0)
        # Quadratic slope keeps far-range penalty gentle and makes near-range
        # growth sharper without hard discontinuities.
        return float(frac * frac)

    def _get_near_wall_min_distance_m(self, ego_obs):
        if self._side_detector_num_lasers <= 0:
            return float("inf")
        detector_values = np.asarray(
            ego_obs[: self._side_detector_num_lasers], dtype=np.float32
        )
        if detector_values.size != self._side_detector_num_lasers:
            return float("inf")

        relative_angles = self._side_detector_relative_angles_deg
        sector_mask = (
            (np.abs(relative_angles) >= self._near_wall_angle_min_deg)
            & (np.abs(relative_angles) <= self._near_wall_angle_max_deg)
        )

        if not np.any(sector_mask):
            return self._side_detector_distance

        min_fraction = float(np.min(np.clip(detector_values[sector_mask], 0.0, 1.0)))
        return self._side_detector_distance * min_fraction

    def _get_side_clear_min_distance_m(self, ego_obs):
        if self._side_detector_num_lasers <= 0:
            return float("inf")
        detector_values = np.asarray(
            ego_obs[: self._side_detector_num_lasers], dtype=np.float32
        )
        if detector_values.size != self._side_detector_num_lasers:
            return float("inf")

        relative_angles = self._side_detector_relative_angles_deg
        sector_mask = (
            (np.abs(relative_angles) >= self._side_clear_angle_min_deg)
            & (np.abs(relative_angles) <= self._side_clear_angle_max_deg)
        )
        if not np.any(sector_mask):
            return self._side_detector_distance

        min_fraction = float(np.min(np.clip(detector_values[sector_mask], 0.0, 1.0)))
        return self._side_detector_distance * min_fraction

    def _get_straight_front_wall_min_distance_m(self, ego_obs, angle_max_deg=None):
        if self._side_detector_num_lasers <= 0:
            return float("inf")
        detector_values = np.asarray(
            ego_obs[: self._side_detector_num_lasers], dtype=np.float32
        )
        if detector_values.size != self._side_detector_num_lasers:
            return float("inf")

        cone = (
            self._straight_speed_front_wall_angle_max_deg
            if angle_max_deg is None
            else angle_max_deg
        )
        relative_angles = self._side_detector_relative_angles_deg
        sector_mask = np.abs(relative_angles) <= cone
        if not np.any(sector_mask):
            return self._side_detector_distance

        min_fraction = float(np.min(np.clip(detector_values[sector_mask], 0.0, 1.0)))
        return self._side_detector_distance * min_fraction

    def _get_front_lidar_min_distance_m(self, ego_obs, angle_max_deg=None):
        if self._lidar_num_lasers <= 0:
            return float("inf")
        detector_values = np.asarray(ego_obs[-self._lidar_num_lasers :], dtype=np.float32)
        if detector_values.size != self._lidar_num_lasers:
            return float("inf")

        cone = self._stuck_behind_angle_max_deg if angle_max_deg is None else angle_max_deg
        relative_angles = self._lidar_relative_angles_deg
        sector_mask = np.abs(relative_angles) <= cone
        if not np.any(sector_mask):
            return self._lidar_distance

        min_fraction = float(np.min(np.clip(detector_values[sector_mask], 0.0, 1.0)))
        return self._lidar_distance * min_fraction

    @staticmethod
    def _wrap_angle_rad(value):
        return float((value + np.pi) % (2.0 * np.pi) - np.pi)

    def _get_opponent_distance_stats(self):
        if self.ego_id not in self.env.agents:
            return OPPONENT_DISTANCE_SENTINEL_M, OPPONENT_DISTANCE_SENTINEL_M
        ego_vehicle = self.env.agents[self.ego_id]
        try:
            ego_position = np.asarray(ego_vehicle.position, dtype=np.float64)
            ego_heading = float(ego_vehicle.heading_theta)
        except Exception:
            return OPPONENT_DISTANCE_SENTINEL_M, OPPONENT_DISTANCE_SENTINEL_M

        min_distance_m = OPPONENT_DISTANCE_SENTINEL_M
        min_front_distance_m = OPPONENT_DISTANCE_SENTINEL_M
        front_angle_limit_rad = np.deg2rad(self._combat_front_angle_max_deg)

        for agent_id, vehicle in self.env.agents.items():
            if agent_id == self.ego_id:
                continue
            try:
                opp_position = np.asarray(vehicle.position, dtype=np.float64)
            except Exception:
                continue
            delta = opp_position - ego_position
            distance_m = float(np.linalg.norm(delta))
            if not np.isfinite(distance_m):
                continue
            min_distance_m = min(min_distance_m, distance_m)

            rel_heading = float(np.arctan2(delta[1], delta[0]))
            heading_delta = abs(self._wrap_angle_rad(rel_heading - ego_heading))
            if heading_delta <= front_angle_limit_rad:
                min_front_distance_m = min(min_front_distance_m, distance_m)

        return float(min_distance_m), float(min_front_distance_m)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            if isinstance(self._opponent_fn, MixedOpponentPool):
                self._opponent_fn.reseed(seed)

        next_map_name = self._choose_map_name()
        if next_map_name != self._current_map_name:
            self.env.close()
            self._build_env(next_map_name)
            self._initialize_side_detector_geometry()

        if seed is not None:
            self.env.config["start_seed"] = seed
        obs_dict, info_dict = self.env.reset()
        self._last_ego_obs = obs_dict.get(
            self.ego_id, np.zeros(self.observation_space.shape)
        )
        self._opponent_obs = {k: v for k, v in obs_dict.items() if k != self.ego_id}
        self._opponent_route_completions = {
            k: 0.0 for k in obs_dict.keys() if k != self.ego_id
        }
        self._opponents_arrived = set()
        self._prev_route_completion = self._get_route_completion()
        self._prev_lead_gap = self._prev_route_completion
        self._stall_steps = 0
        self._reverse_steps = 0
        self._near_wall_cooldown = 0
        self._stuck_behind_steps = 0
        self._stuck_behind_cooldown = 0
        self._combat_cooldown_remaining = 0
        self._recovery_armed = False
        self._recovery_ready = False
        self._recovery_cooldown = 0
        self._recent_turn_history = deque(
            maxlen=max(
                self._recenter_turn_history_steps,
                self._recovery_straight_turn_history_steps,
                1,
            )
        )
        self._prev_speed_km_h = 0.0
        self._step_count = 0
        self._win_race_bonus_applied = False
        self._prev_crash_sidewalk = False
        self._prev_out_of_road = False
        self._prev_broken_yellow_edge = False
        self._crash_sidewalk_hold_remaining = 0
        self._out_of_road_hold_remaining = 0
        self._broken_yellow_hold_remaining = 0
        if isinstance(self._opponent_fn, MixedOpponentPool):
            opponent_label = self._opponent_fn.sample()
        else:
            opponent_label = self._opponent_label
        if hasattr(self._opponent_fn, "reset"):
            self._opponent_fn.reset()
        ego_info = info_dict.get(self.ego_id, {})
        ego_info["map_name"] = self._current_map_name
        ego_info["opponent_label"] = opponent_label
        return self._last_ego_obs.copy(), ego_info

    def _get_route_completion(self):
        if self.ego_id in self.env.agents:
            try:
                return float(self.env.agents[self.ego_id].navigation.route_completion)
            except Exception:
                pass
        return float(self._prev_route_completion)

    def _update_opponent_progress(self, infos):
        opponent_ids = {
            aid for aid in infos.keys() if aid != self.ego_id and aid != "__all__"
        }
        opponent_ids.update(self._opponent_route_completions.keys())

        for aid in opponent_ids:
            self._opponent_route_completions.setdefault(aid, 0.0)
            if infos.get(aid, {}).get("arrive_dest", False):
                self._opponents_arrived.add(aid)
                self._opponent_route_completions[aid] = max(
                    self._opponent_route_completions[aid], 1.0
                )
                continue

            if aid in self.env.agents:
                try:
                    self._opponent_route_completions[aid] = float(
                        self.env.agents[aid].navigation.route_completion
                    )
                except Exception:
                    pass

    def _get_best_opponent_route_completion(self):
        if not self._opponent_route_completions:
            return 0.0
        return float(max(self._opponent_route_completions.values()))

    def _get_ego_contact_names(self):
        if self.ego_id not in self.env.agents:
            return set()
        vehicle = self.env.agents[self.ego_id]
        try:
            result_static = self.env.engine.physics_world.static_world.contactTest(
                vehicle.chassis.node(), True
            )
            result_dynamic = self.env.engine.physics_world.dynamic_world.contactTest(
                vehicle.chassis.node(), True
            )
        except Exception:
            return set()

        contact_names = set()
        for contact in result_static.getContacts() + result_dynamic.getContacts():
            node0 = contact.getNode0()
            node1 = contact.getNode1()
            node = node0 if node1.getName() == MetaDriveType.VEHICLE else node1
            contact_names.add(node.getName())
        return contact_names

    def _prepare_action(self, action):
        # Keep training and eval aligned: the wrapper no longer rewrites actions.
        raw_action = np.asarray(action, dtype=np.float32).reshape(
            self.action_space.shape
        )
        return np.clip(raw_action, -1.0, 1.0)

    def step(self, action):
        raw_action = self._prepare_action(action)
        actions = {}
        for agent_id in list(self.env.agents.keys()):
            if agent_id == self.ego_id:
                actions[agent_id] = raw_action
            else:
                opp_obs = self._opponent_obs.get(
                    agent_id, np.zeros(self.observation_space.shape)
                )
                actions[agent_id] = self._opponent_fn(opp_obs, agent_id)

        obs, rewards, terms, truncs, infos = self.env.step(actions)
        self._opponent_obs = {k: v for k, v in obs.items() if k != self.ego_id}
        self._update_opponent_progress(infos)

        prev_ego_obs = self._last_ego_obs
        if self.ego_id in obs:
            ego_obs = obs[self.ego_id]
            self._last_ego_obs = ego_obs
        else:
            ego_obs = self._last_ego_obs

        self._step_count += 1
        base_reward = float(rewards.get(self.ego_id, 0.0))
        ego_terminated = terms.get(self.ego_id, terms.get("__all__", False))
        ego_truncated = truncs.get(self.ego_id, truncs.get("__all__", False))
        ego_info = dict(infos.get(self.ego_id, {}))

        current_route_completion = self._get_route_completion()
        route_delta = current_route_completion - self._prev_route_completion
        speed_km_h = float(ego_info.get("speed_km_h", 0.0))
        prev_speed_km_h = float(self._prev_speed_km_h)
        speed_delta_km_h = speed_km_h - prev_speed_km_h
        turn_mag = abs(float(raw_action[0]))
        throttle_cmd = float(raw_action[1]) if raw_action.shape[0] > 1 else 0.0
        best_opponent_route_completion = self._get_best_opponent_route_completion()
        lead_gap = current_route_completion - best_opponent_route_completion
        lead_gap_delta = lead_gap - self._prev_lead_gap
        contact_names = self._get_ego_contact_names()
        on_broken_yellow_edge = (
            MetaDriveType.LINE_BROKEN_SINGLE_YELLOW in contact_names
        )
        shaping_reward = 0.0
        recovery_bonus_applied = False
        lead_gap_bonus_applied = 0.0
        hold_lead_bonus_applied = 0.0
        fall_behind_penalty_applied = 0.0
        relative_gap_margin_reward_applied = 0.0
        relative_gap_delta_reward_applied = 0.0
        global_speed_bonus_applied = 0.0
        finish_pace_bonus_applied = 0.0
        recenter_bonus_applied = 0.0
        recovery_straight_bonus_applied = 0.0
        straight_speed_bonus_applied = 0.0
        side_clear_penalty_applied = 0.0
        stuck_behind_penalty_applied = 0.0
        win_race_bonus_applied = False
        turn_throttle_penalty_applied = 0.0
        turn_target_speed_penalty_applied = 0.0
        turn_target_speed_kmh = 0.0
        near_wall_penalty_applied = 0.0
        front_wall_penalty_applied = 0.0
        risk_front_penalty_applied = 0.0
        risk_side_penalty_applied = 0.0
        speed_shaping_applied = 0.0
        straight_brake_penalty_applied = 0.0
        straight_coast_penalty_applied = 0.0
        straight_decel_penalty_applied = 0.0
        crash_sidewalk_hold_penalty_applied = 0.0
        out_of_road_hold_penalty_applied = 0.0
        broken_yellow_hold_penalty_applied = 0.0
        hard_event_hold_active = False
        front_wall_min_distance_m = float(self._lidar_distance)
        near_wall_min_distance_m = float(self._side_detector_distance)
        side_clear_min_distance_m = float(self._side_detector_distance)
        straight_front_wall_min_distance_m = float(self._side_detector_distance)
        risk_front_min_distance_m = float(self._side_detector_distance)
        front_lidar_min_distance_m = float(self._lidar_distance)
        prev_side_clear_min_distance_m = float(self._side_detector_distance)
        clear_straight_open = False

        if route_delta < ROUTE_REGRESSION_THRESHOLD:
            shaping_reward -= ROUTE_REGRESSION_PENALTY_SCALE * abs(route_delta)
            self._reverse_steps += 1
        else:
            self._reverse_steps = 0

        if route_delta < STALL_PROGRESS_THRESHOLD:
            self._stall_steps += 1
        else:
            self._stall_steps = 0

        if self._stall_steps >= STALL_PENALTY_START:
            shaping_reward -= STALL_STEP_PENALTY

        if self._recovery_cooldown > 0:
            self._recovery_cooldown -= 1
        if self._near_wall_cooldown > 0:
            self._near_wall_cooldown -= 1
        if self._stuck_behind_cooldown > 0:
            self._stuck_behind_cooldown -= 1

        near_wall_min_distance_m = self._get_near_wall_min_distance_m(ego_obs)
        side_clear_min_distance_m = self._get_side_clear_min_distance_m(ego_obs)
        straight_front_wall_min_distance_m = self._get_straight_front_wall_min_distance_m(
            ego_obs
        )
        front_lidar_min_distance_m = self._get_front_lidar_min_distance_m(ego_obs)
        front_wall_min_distance_m = self._get_straight_front_wall_min_distance_m(
            ego_obs, angle_max_deg=self._front_wall_angle_max_deg
        )
        risk_front_min_distance_m = self._get_straight_front_wall_min_distance_m(
            ego_obs, angle_max_deg=self._risk_front_angle_max_deg
        )
        if prev_ego_obs is not None:
            prev_side_clear_min_distance_m = self._get_side_clear_min_distance_m(
                prev_ego_obs
            )

        opp_min_distance_m, opp_front_distance_m = self._get_opponent_distance_stats()
        near_opponent_now = (
            opp_min_distance_m <= self._combat_opponent_distance_threshold_m
            or opp_front_distance_m <= self._combat_front_distance_threshold_m
        )
        if near_opponent_now:
            self._combat_cooldown_remaining = max(self._combat_cooldown_steps, 0)
        elif self._combat_cooldown_remaining > 0:
            self._combat_cooldown_remaining -= 1
        combat_active = near_opponent_now or self._combat_cooldown_remaining > 0
        combat_soft_penalty_scale = (
            self._combat_soft_penalty_scale if combat_active else 1.0
        )
        combat_brake_penalty_scale = (
            self._combat_straight_brake_penalty_scale if combat_active else 1.0
        )
        combat_event_penalty_scale = (
            self._combat_event_penalty_scale if combat_active else 1.0
        )
        combat_hold_penalty_scale = (
            self._combat_hold_penalty_scale if combat_active else 1.0
        )

        if self._recovery_cooldown == 0 and (
            self._stall_steps >= RECOVERY_ARM_STALL_STEPS
            or self._reverse_steps >= RECOVERY_ARM_REVERSE_STEPS
        ):
            self._recovery_armed = True

        if self._recovery_armed and (
            throttle_cmd < RECOVERY_THROTTLE_THRESHOLD
            or (
                speed_km_h < RECOVERY_LOW_SPEED_THRESHOLD_KMH
                and turn_mag > RECOVERY_TURN_THRESHOLD
            )
        ):
            self._recovery_ready = True

        if (
            speed_km_h > HIGH_SPEED_THRESHOLD_KMH
            and route_delta < HIGH_SPEED_LOW_PROGRESS_THRESHOLD
        ):
            shaping_reward -= HIGH_SPEED_LOW_PROGRESS_PENALTY_SCALE * (
                speed_km_h - HIGH_SPEED_THRESHOLD_KMH
            )

        crash_sidewalk = ego_info.get("crash_sidewalk", False)
        out_of_road = ego_info.get("out_of_road", False)
        arrive_dest = ego_info.get("arrive_dest", False)
        crash_sidewalk_started = crash_sidewalk and not self._prev_crash_sidewalk
        out_of_road_started = out_of_road and not self._prev_out_of_road
        broken_yellow_started = (
            on_broken_yellow_edge and not self._prev_broken_yellow_edge
        )
        crash_sidewalk_penalty_applied = 0.0
        broken_yellow_edge_penalty_applied = 0.0

        if crash_sidewalk_started:
            crash_sidewalk_penalty_applied = (
                self._crash_sidewalk_event_penalty * combat_event_penalty_scale
            )
            shaping_reward -= crash_sidewalk_penalty_applied
            self._crash_sidewalk_hold_remaining = self._crash_sidewalk_hold_steps

        if crash_sidewalk:
            shaping_reward -= CRASH_SIDEWALK_EXTRA_PENALTY

        if out_of_road:
            shaping_reward -= OUT_OF_ROAD_EXTRA_PENALTY
            if out_of_road_started:
                self._out_of_road_hold_remaining = self._out_of_road_hold_steps

        if broken_yellow_started and not crash_sidewalk and not out_of_road:
            broken_yellow_edge_penalty_applied = (
                self._broken_yellow_edge_penalty * combat_event_penalty_scale
            )
            shaping_reward -= broken_yellow_edge_penalty_applied
            self._broken_yellow_hold_remaining = self._broken_yellow_hold_steps

        if self._crash_sidewalk_hold_remaining > 0:
            crash_sidewalk_hold_penalty_applied = (
                self._crash_sidewalk_hold_penalty * combat_hold_penalty_scale
            )
            shaping_reward -= crash_sidewalk_hold_penalty_applied
            self._crash_sidewalk_hold_remaining -= 1

        if self._out_of_road_hold_remaining > 0:
            out_of_road_hold_penalty_applied = self._out_of_road_hold_penalty
            shaping_reward -= out_of_road_hold_penalty_applied
            self._out_of_road_hold_remaining -= 1

        if self._broken_yellow_hold_remaining > 0:
            broken_yellow_hold_penalty_applied = (
                self._broken_yellow_hold_penalty * combat_hold_penalty_scale
            )
            shaping_reward -= broken_yellow_hold_penalty_applied
            self._broken_yellow_hold_remaining -= 1

        hard_bad_frame = on_broken_yellow_edge or crash_sidewalk or out_of_road
        hard_event_hold_active = (
            self._crash_sidewalk_hold_remaining > 0
            or self._out_of_road_hold_remaining > 0
            or self._broken_yellow_hold_remaining > 0
            or crash_sidewalk_hold_penalty_applied > 0.0
            or out_of_road_hold_penalty_applied > 0.0
            or broken_yellow_hold_penalty_applied > 0.0
        )

        if (
            not hard_bad_frame
            and speed_km_h > self._high_turn_throttle_speed_threshold_kmh
            and turn_mag > self._high_turn_throttle_steer_threshold
            and throttle_cmd > self._high_turn_throttle_cmd_threshold
        ):
            turn_excess = min(
                (
                    turn_mag - self._high_turn_throttle_steer_threshold
                ) / (1.0 - self._high_turn_throttle_steer_threshold),
                1.0,
            )
            throttle_excess = min(
                (
                    throttle_cmd - self._high_turn_throttle_cmd_threshold
                ) / (1.0 - self._high_turn_throttle_cmd_threshold),
                1.0,
            )
            speed_excess = min(
                (
                    speed_km_h - self._high_turn_throttle_speed_threshold_kmh
                ) / 20.0,
                1.0,
            )
            turn_throttle_penalty_applied = (
                self._high_turn_throttle_penalty_scale
                * turn_excess
                * throttle_excess
                * speed_excess
            )

        if (
            not hard_bad_frame
            and turn_mag > self._turn_target_speed_steer_threshold
        ):
            turn_excess = min(
                (
                    turn_mag - self._turn_target_speed_steer_threshold
                ) / (1.0 - self._turn_target_speed_steer_threshold),
                1.0,
            )
            turn_target_speed_kmh = max(
                self._turn_target_speed_min_kmh,
                self._turn_target_speed_base_kmh
                - (
                    self._turn_target_speed_base_kmh
                    - self._turn_target_speed_min_kmh
                )
                * turn_excess,
            )
            if speed_km_h > turn_target_speed_kmh:
                speed_excess = min(
                    (speed_km_h - turn_target_speed_kmh)
                    / self._turn_target_speed_excess_norm_kmh,
                    1.0,
                )
                turn_target_speed_penalty_applied = (
                    self._turn_target_speed_penalty_scale
                    * turn_excess
                    * speed_excess
                )

        if (
            not hard_bad_frame
            and speed_km_h > self._near_wall_speed_threshold_kmh
            and turn_mag > self._near_wall_turn_steer_threshold
        ):
            if (
                near_wall_min_distance_m < self._near_wall_distance_threshold_m
                and self._near_wall_cooldown == 0
            ):
                speed_excess = min(
                    (
                        speed_km_h - self._near_wall_speed_threshold_kmh
                    ) / 20.0,
                    1.0,
                )
                distance_excess = min(
                    (
                        self._near_wall_distance_threshold_m - near_wall_min_distance_m
                    ) / self._near_wall_distance_threshold_m,
                    1.0,
                )
                near_wall_penalty_applied = (
                    self._near_wall_penalty_scale
                    * speed_excess
                    * distance_excess
                ) * combat_soft_penalty_scale
                if near_wall_penalty_applied > 0.0:
                    self._near_wall_cooldown = self._near_wall_cooldown_steps

        if (
            not hard_bad_frame
            and self._front_wall_penalty_scale > 0.0
            and speed_km_h > self._front_wall_speed_threshold_kmh
            and front_wall_min_distance_m < self._front_wall_distance_threshold_m
            and turn_mag < self._front_wall_steer_gate_max
        ):
            proximity = 1.0 - (
                front_wall_min_distance_m / self._front_wall_distance_threshold_m
            )
            speed_excess = min(
                (speed_km_h - self._front_wall_speed_threshold_kmh)
                / max(self._front_wall_speed_norm_kmh, 1e-6),
                1.0,
            )
            front_wall_penalty_applied = (
                self._front_wall_penalty_scale * proximity * speed_excess
            ) * combat_soft_penalty_scale

        if (
            not hard_bad_frame
            and self._side_clear_penalty_scale > 0.0
            and speed_km_h > self._side_clear_speed_threshold_kmh
        ):
            if side_clear_min_distance_m < self._side_clear_warn_center_m:
                speed_excess = min(
                    (
                        speed_km_h - self._side_clear_speed_threshold_kmh
                    ) / 20.0,
                    1.0,
                )
                clearance_span = max(
                    self._side_clear_warn_center_m - self._side_clear_hard_center_m,
                    1e-6,
                )
                clearance_excess = min(
                    max(
                        self._side_clear_warn_center_m - side_clear_min_distance_m,
                        0.0,
                    )
                    / clearance_span,
                    1.0,
                )
                side_clear_penalty_applied = (
                    self._side_clear_penalty_scale
                    * speed_excess
                    * clearance_excess
                ) * combat_soft_penalty_scale

        if (
            not hard_bad_frame
            and self._risk_front_penalty_scale > 0.0
            and speed_km_h > self._risk_front_speed_threshold_kmh
            and turn_mag > self._risk_front_turn_min
            and turn_mag < self._risk_front_steer_gate_max
        ):
            front_risk_distance_m = risk_front_min_distance_m
            front_proximity = self._proximity_penalty(
                front_risk_distance_m,
                self._risk_front_distance_far_m,
                self._risk_front_distance_near_m,
            )
            front_speed_term = self._safe_ramp(
                speed_km_h,
                self._risk_front_speed_threshold_kmh,
                self._risk_front_speed_threshold_kmh + self._risk_front_speed_norm_kmh,
                power=1.0,
            )
            risk_front_penalty_applied = (
                self._risk_front_penalty_scale * front_proximity * front_speed_term
            ) * combat_soft_penalty_scale

        if (
            not hard_bad_frame
            and self._risk_side_penalty_scale > 0.0
            and speed_km_h > self._risk_side_speed_threshold_kmh
        ):
            side_proximity = self._proximity_penalty(
                side_clear_min_distance_m,
                self._risk_side_distance_far_m,
                self._risk_side_distance_near_m,
            )
            side_speed_term = self._safe_ramp(
                speed_km_h,
                self._risk_side_speed_threshold_kmh,
                self._risk_side_speed_threshold_kmh + self._risk_side_speed_norm_kmh,
                power=1.0,
            )
            risk_side_penalty_applied = (
                self._risk_side_penalty_scale * side_proximity * side_speed_term
            ) * combat_soft_penalty_scale

        clear_straight_open = (
            not hard_bad_frame
            and turn_mag < self._speed_shaping_turn_max
            and front_lidar_min_distance_m > self._speed_shaping_front_clear_distance_m
            and side_clear_min_distance_m > self._speed_shaping_side_clear_distance_m
            and straight_front_wall_min_distance_m
            > self._speed_shaping_front_wall_clear_distance_m
        )

        if (
            clear_straight_open
            and self._straight_brake_penalty_scale > 0.0
            and turn_mag < self._straight_brake_turn_max
            and speed_km_h > self._straight_brake_speed_threshold_kmh
            and throttle_cmd < self._straight_brake_cmd_threshold
            and front_lidar_min_distance_m > self._straight_brake_front_clear_distance_m
            and side_clear_min_distance_m > self._straight_brake_side_clear_distance_m
        ):
            brake_excess = min(
                (
                    abs(throttle_cmd) - abs(self._straight_brake_cmd_threshold)
                )
                / max(1.0 - abs(self._straight_brake_cmd_threshold), 1e-6),
                1.0,
            )
            speed_excess = min(
                (
                    speed_km_h - self._straight_brake_speed_threshold_kmh
                ) / 20.0,
                1.0,
            )
            straight_brake_penalty_applied = (
                self._straight_brake_penalty_scale
                * brake_excess
                * speed_excess
            ) * combat_brake_penalty_scale

        if (
            clear_straight_open
            and self._straight_coast_penalty_scale > 0.0
            and turn_mag < self._straight_coast_turn_max
            and self._straight_coast_speed_min_kmh
            < speed_km_h
            < self._straight_coast_speed_max_kmh
            and abs(throttle_cmd) < self._straight_coast_throttle_abs_max
            and front_lidar_min_distance_m > self._straight_coast_front_clear_distance_m
            and side_clear_min_distance_m > self._straight_coast_side_clear_distance_m
        ):
            throttle_gap = 1.0 - min(
                abs(throttle_cmd)
                / max(self._straight_coast_throttle_abs_max, 1e-6),
                1.0,
            )
            speed_span = max(
                self._straight_coast_speed_max_kmh
                - self._straight_coast_speed_min_kmh,
                1e-6,
            )
            low_speed_factor = min(
                max(self._straight_coast_speed_max_kmh - speed_km_h, 0.0)
                / speed_span,
                1.0,
            )
            straight_coast_penalty_applied = (
                self._straight_coast_penalty_scale
                * throttle_gap
                * low_speed_factor
            ) * combat_soft_penalty_scale

        if (
            clear_straight_open
            and self._straight_decel_penalty_scale > 0.0
            and turn_mag < self._straight_decel_turn_max
            and self._straight_decel_speed_min_kmh
            < speed_km_h
            < self._straight_decel_speed_max_kmh
            and abs(throttle_cmd) < self._straight_decel_throttle_abs_max
            and speed_delta_km_h < self._straight_decel_min_accel_kmh_per_step
            and front_lidar_min_distance_m > self._straight_decel_front_clear_distance_m
            and side_clear_min_distance_m > self._straight_decel_side_clear_distance_m
        ):
            accel_deficit = min(
                (
                    self._straight_decel_min_accel_kmh_per_step
                    - speed_delta_km_h
                )
                / max(self._straight_decel_accel_norm_kmh_per_step, 1e-6),
                1.0,
            )
            throttle_gap = 1.0 - min(
                abs(throttle_cmd)
                / max(self._straight_decel_throttle_abs_max, 1e-6),
                1.0,
            )
            straight_decel_penalty_applied = (
                self._straight_decel_penalty_scale
                * accel_deficit
                * throttle_gap
            ) * combat_soft_penalty_scale

        if self._stuck_behind_penalty > 0.0:
            stuck_behind_active = (
                not hard_bad_frame
                and lead_gap < 0.0
                and route_delta > 0.0
                and lead_gap_delta <= STUCK_BEHIND_LEAD_DELTA_THRESHOLD
                and front_lidar_min_distance_m < self._stuck_behind_distance_threshold_m
            )
            if stuck_behind_active:
                self._stuck_behind_steps += 1
            else:
                self._stuck_behind_steps = 0

            if (
                stuck_behind_active
                and self._stuck_behind_steps >= self._stuck_behind_steps_required
                and self._stuck_behind_cooldown == 0
            ):
                stuck_behind_penalty_applied = self._stuck_behind_penalty
                self._stuck_behind_cooldown = self._stuck_behind_cooldown_steps
                self._stuck_behind_steps = 0
        else:
            self._stuck_behind_steps = 0

        # Keep full blocking for out-of-road. Under close-range combat, allow a
        # reduced positive signal even if the car is touching yellow/sidewall.
        out_of_road_context_active = (
            out_of_road
            or self._out_of_road_hold_remaining > 0
            or out_of_road_hold_penalty_applied > 0.0
        )
        linewall_contact_context_active = (
            (on_broken_yellow_edge or crash_sidewalk)
            or self._crash_sidewalk_hold_remaining > 0
            or self._broken_yellow_hold_remaining > 0
            or crash_sidewalk_hold_penalty_applied > 0.0
            or broken_yellow_hold_penalty_applied > 0.0
        )
        if out_of_road_context_active:
            positive_shaping_blocked = True
            positive_shaping_scale = 0.0
        elif hard_bad_frame or hard_event_hold_active:
            if combat_active and linewall_contact_context_active:
                positive_shaping_blocked = False
                positive_shaping_scale = self._combat_positive_scale
            else:
                positive_shaping_blocked = True
                positive_shaping_scale = 0.0
        else:
            positive_shaping_blocked = False
            positive_shaping_scale = 1.0

        if arrive_dest and not positive_shaping_blocked:
            shaping_reward += ARRIVAL_EXTRA_BONUS * positive_shaping_scale

        if (
            arrive_dest
            and self._finish_pace_bonus_scale > 0.0
            and self._finish_pace_target_steps > 0
            and not positive_shaping_blocked
        ):
            finish_pace_bonus_applied = self._finish_pace_bonus_scale * max(
                self._finish_pace_target_steps - self._step_count, 0
            ) / self._finish_pace_target_steps
            finish_pace_bonus_applied *= positive_shaping_scale
            shaping_reward += finish_pace_bonus_applied

        if (
            arrive_dest
            and not self._opponents_arrived
            and not self._win_race_bonus_applied
            and self._enable_win_race_bonus
            and not positive_shaping_blocked
        ):
            shaping_reward += self._win_race_bonus * positive_shaping_scale
            self._win_race_bonus_applied = True
            win_race_bonus_applied = True

        if (
            self._recovery_ready
            and route_delta > RECOVERY_PROGRESS_THRESHOLD
            and speed_km_h > RECOVERY_PROGRESS_SPEED_THRESHOLD_KMH
            and not crash_sidewalk
            and not out_of_road
            and not arrive_dest
            and not positive_shaping_blocked
        ):
            shaping_reward += RECOVERY_PROGRESS_BONUS * positive_shaping_scale
            recovery_bonus_applied = True
            self._recovery_armed = False
            self._recovery_ready = False
            self._recovery_cooldown = RECOVERY_COOLDOWN_STEPS

        if (
            self._speed_shaping_scale > 0.0
            and clear_straight_open
            and speed_km_h > self._speed_shaping_min_kmh
            and throttle_cmd > self._speed_shaping_throttle_min
            and not positive_shaping_blocked
        ):
            speed_shaping_applied = self._speed_shaping_scale * self._safe_ramp(
                speed_km_h,
                self._speed_shaping_min_kmh,
                self._speed_shaping_full_kmh,
                power=self._speed_shaping_power,
            )
            speed_shaping_applied *= positive_shaping_scale
            shaping_reward += speed_shaping_applied

        if (
            speed_km_h > self._straight_speed_bonus_threshold_kmh
            and turn_mag < self._straight_speed_steer_threshold
            and front_lidar_min_distance_m > STRAIGHT_SPEED_CLEAR_DISTANCE_M
            and straight_front_wall_min_distance_m
            > self._straight_speed_wall_clear_distance_m
            and side_clear_min_distance_m > self._straight_speed_side_clear_distance_m
            and not positive_shaping_blocked
        ):
            speed_window = max(
                self._straight_speed_bonus_full_kmh
                - self._straight_speed_bonus_threshold_kmh,
                1e-6,
            )
            speed_frac = min(
                (speed_km_h - self._straight_speed_bonus_threshold_kmh) / speed_window,
                1.0,
            )
            straight_speed_bonus_applied = self._straight_speed_bonus_scale * (
                speed_frac ** self._straight_speed_bonus_power
            )
            straight_speed_bonus_applied *= positive_shaping_scale
            shaping_reward += straight_speed_bonus_applied

        recenter_recent_turn = any(
            turn > self._recenter_turn_history_threshold
            for turn in self._recent_turn_history
        )
        recovery_straight_recent_turn = any(
            turn > self._recovery_straight_turn_history_threshold
            for turn in self._recent_turn_history
        )
        side_clear_delta_m = side_clear_min_distance_m - prev_side_clear_min_distance_m
        if (
            self._recenter_bonus_scale > 0.0
            and recenter_recent_turn
            and turn_mag < self._recenter_current_turn_max
            and speed_km_h > self._recenter_speed_threshold_kmh
            and side_clear_min_distance_m < self._recenter_side_clear_max_m
            and side_clear_delta_m > 0.0
            and not positive_shaping_blocked
        ):
            recenter_bonus_applied = self._recenter_bonus_scale * min(
                side_clear_delta_m / max(self._recenter_delta_norm_m, 1e-6),
                1.0,
            )
            recenter_bonus_applied *= positive_shaping_scale
            shaping_reward += recenter_bonus_applied

        if (
            self._recovery_straight_bonus_scale > 0.0
            and recovery_straight_recent_turn
            and turn_mag < self._recovery_straight_current_turn_max
            and self._recovery_straight_min_kmh < speed_km_h < self._recovery_straight_max_kmh
            and front_lidar_min_distance_m > STRAIGHT_SPEED_CLEAR_DISTANCE_M
            and straight_front_wall_min_distance_m
            > self._straight_speed_wall_clear_distance_m
            and side_clear_min_distance_m > self._straight_speed_side_clear_distance_m
            and not positive_shaping_blocked
        ):
            speed_span = max(
                self._recovery_straight_max_kmh - self._recovery_straight_min_kmh,
                1e-6,
            )
            speed_term = min(
                (speed_km_h - self._recovery_straight_min_kmh) / speed_span,
                1.0,
            )
            accel_term = min(
                max(speed_delta_km_h, 0.0)
                / max(self._recovery_straight_accel_norm_kmh, 1e-6),
                1.0,
            )
            recovery_straight_bonus_applied = (
                self._recovery_straight_bonus_scale * speed_term * accel_term
            )
            recovery_straight_bonus_applied *= positive_shaping_scale
            shaping_reward += recovery_straight_bonus_applied

        if (
            self._global_speed_bonus_scale > 0.0
            and route_delta > 0.0
            and not hard_bad_frame
            and not positive_shaping_blocked
        ):
            global_speed_bonus_applied = self._global_speed_bonus_scale * min(
                speed_km_h / max(self._global_speed_bonus_norm, 1e-6),
                1.0,
            )
            global_speed_bonus_applied *= positive_shaping_scale
            shaping_reward += global_speed_bonus_applied

        if route_delta > 0 and not positive_shaping_blocked:
            shaping_reward += (
                self._progress_rate_bonus_scale * route_delta * positive_shaping_scale
            )

        if self._step_count <= self._early_accel_horizon and not positive_shaping_blocked:
            shaping_reward += (
                self._early_accel_speed_scale
                * min(speed_km_h / self._early_accel_speed_norm, 1.0)
                * positive_shaping_scale
            )

        if (
            self._enable_lead_gap_bonus
            and lead_gap_delta > 0.0
            and not positive_shaping_blocked
        ):
            lead_gap_bonus_applied = (
                self._lead_gap_progress_bonus_scale * lead_gap_delta
            )
            lead_gap_bonus_applied *= positive_shaping_scale
            shaping_reward += lead_gap_bonus_applied

        if (
            self._hold_lead_bonus_scale > 0.0
            and lead_gap > 0.0
            and route_delta > 0.0
            and not positive_shaping_blocked
        ):
            hold_lead_bonus_applied = self._hold_lead_bonus_scale * min(
                lead_gap / max(self._hold_lead_ref_gap, 1e-6),
                1.0,
            )
            hold_lead_bonus_applied *= positive_shaping_scale
            shaping_reward += hold_lead_bonus_applied

        if lead_gap < 0.0 and self._prev_lead_gap >= 0.0:
            fall_behind_penalty_applied = self._fall_behind_event_penalty
            shaping_reward -= fall_behind_penalty_applied

        if route_delta > 0.0 and not positive_shaping_blocked:
            if self._relative_gap_margin_reward_scale != 0.0:
                gap_norm = np.tanh(
                    lead_gap / max(self._relative_gap_margin_ref_gap, 1e-6)
                )
                relative_gap_margin_reward_applied = (
                    self._relative_gap_margin_reward_scale
                    * gap_norm
                    * positive_shaping_scale
                )
                shaping_reward += relative_gap_margin_reward_applied

            if self._relative_gap_delta_reward_scale != 0.0:
                if lead_gap_delta >= 0.0:
                    delta_scale = self._relative_gap_delta_reward_scale
                    if lead_gap < 0.0:
                        delta_scale += self._relative_gap_catchup_delta_bonus_scale
                else:
                    delta_scale = (
                        self._relative_gap_delta_reward_scale
                        * self._relative_gap_delta_loss_scale
                    )
                relative_gap_delta_reward_applied = delta_scale * lead_gap_delta
                if self._relative_gap_delta_reward_clip > 0.0:
                    relative_gap_delta_reward_applied = float(
                        np.clip(
                            relative_gap_delta_reward_applied,
                            -self._relative_gap_delta_reward_clip,
                            self._relative_gap_delta_reward_clip,
                        )
                    )
                relative_gap_delta_reward_applied *= positive_shaping_scale
                shaping_reward += relative_gap_delta_reward_applied

        if (
            self._step_count <= EARLY_LEAD_HORIZON
            and lead_gap > 0
            and not positive_shaping_blocked
        ):
            shaping_reward += (
                EARLY_LEAD_BONUS_SCALE
                * min(lead_gap * 50, 1.0)
                * positive_shaping_scale
            )

        if lead_gap > 0 and self._prev_lead_gap <= 0 and not positive_shaping_blocked:
            shaping_reward += OVERTAKE_BONUS * positive_shaping_scale

        if 0 < lead_gap < CLOSE_RANGE_THRESHOLD and not positive_shaping_blocked:
            shaping_reward += CLOSE_RANGE_DEFENSE_BONUS * positive_shaping_scale

        if turn_throttle_penalty_applied > 0.0:
            shaping_reward -= turn_throttle_penalty_applied

        if turn_target_speed_penalty_applied > 0.0:
            shaping_reward -= turn_target_speed_penalty_applied

        if near_wall_penalty_applied > 0.0:
            shaping_reward -= near_wall_penalty_applied

        if front_wall_penalty_applied > 0.0:
            shaping_reward -= front_wall_penalty_applied

        if risk_front_penalty_applied > 0.0:
            shaping_reward -= risk_front_penalty_applied

        if risk_side_penalty_applied > 0.0:
            shaping_reward -= risk_side_penalty_applied

        if side_clear_penalty_applied > 0.0:
            shaping_reward -= side_clear_penalty_applied

        if straight_brake_penalty_applied > 0.0:
            shaping_reward -= straight_brake_penalty_applied

        if straight_coast_penalty_applied > 0.0:
            shaping_reward -= straight_coast_penalty_applied

        if straight_decel_penalty_applied > 0.0:
            shaping_reward -= straight_decel_penalty_applied

        if stuck_behind_penalty_applied > 0.0:
            shaping_reward -= stuck_behind_penalty_applied

        if (
            speed_km_h > HIGH_SPEED_TURN_THRESHOLD_KMH
            and turn_mag > HIGH_SPEED_TURN_STEER_THRESHOLD
        ):
            shaping_reward -= (
                HIGH_SPEED_TURN_PENALTY_SCALE
                * min(
                    (speed_km_h - HIGH_SPEED_TURN_THRESHOLD_KMH) / 20.0,
                    1.0,
                )
                * min(
                    (turn_mag - HIGH_SPEED_TURN_STEER_THRESHOLD)
                    / (1.0 - HIGH_SPEED_TURN_STEER_THRESHOLD),
                    1.0,
                )
            )

        early_terminated = False
        if self._enable_wrapper_early_terminate:
            if (
                not ego_terminated
                and not ego_truncated
                and not ego_info.get("arrive_dest", False)
                and (
                    self._stall_steps >= self._early_terminate_stall_steps
                    or self._reverse_steps >= self._early_terminate_reverse_steps
                )
            ):
                ego_terminated = True
                early_terminated = True
                shaping_reward -= self._early_terminate_penalty

        final_reward = base_reward + shaping_reward
        self._prev_route_completion = current_route_completion
        self._prev_lead_gap = lead_gap
        self._prev_crash_sidewalk = bool(crash_sidewalk)
        self._prev_out_of_road = bool(out_of_road)
        self._prev_broken_yellow_edge = bool(on_broken_yellow_edge)

        ego_info["base_reward"] = base_reward
        ego_info["shaping_reward"] = float(shaping_reward)
        ego_info["route_completion"] = current_route_completion
        ego_info["route_delta"] = float(route_delta)
        ego_info["best_opponent_route_completion"] = best_opponent_route_completion
        ego_info["lead_gap"] = float(lead_gap)
        ego_info["lead_gap_delta"] = float(lead_gap_delta)
        ego_info["lead_gap_bonus_applied"] = float(lead_gap_bonus_applied)
        ego_info["hold_lead_bonus_applied"] = float(hold_lead_bonus_applied)
        ego_info["fall_behind_penalty_applied"] = float(
            fall_behind_penalty_applied
        )
        ego_info["relative_gap_margin_reward_applied"] = float(
            relative_gap_margin_reward_applied
        )
        ego_info["relative_gap_delta_reward_applied"] = float(
            relative_gap_delta_reward_applied
        )
        ego_info["global_speed_bonus_applied"] = float(global_speed_bonus_applied)
        ego_info["finish_pace_bonus_applied"] = float(finish_pace_bonus_applied)
        ego_info["recenter_bonus_applied"] = float(recenter_bonus_applied)
        ego_info["recovery_straight_bonus_applied"] = float(
            recovery_straight_bonus_applied
        )
        ego_info["speed_shaping_applied"] = float(speed_shaping_applied)
        ego_info["straight_speed_bonus_applied"] = float(straight_speed_bonus_applied)
        ego_info["side_clear_penalty_applied"] = float(side_clear_penalty_applied)
        ego_info["straight_brake_penalty_applied"] = float(
            straight_brake_penalty_applied
        )
        ego_info["straight_coast_penalty_applied"] = float(
            straight_coast_penalty_applied
        )
        ego_info["straight_decel_penalty_applied"] = float(
            straight_decel_penalty_applied
        )
        ego_info["side_clear_min_distance_m"] = float(side_clear_min_distance_m)
        ego_info["side_clear_delta_m"] = float(side_clear_delta_m)
        ego_info["speed_delta_km_h"] = float(speed_delta_km_h)
        ego_info["stuck_behind_penalty_applied"] = float(stuck_behind_penalty_applied)
        ego_info["front_lidar_min_distance_m"] = float(front_lidar_min_distance_m)
        ego_info["front_wall_min_distance_m"] = float(front_wall_min_distance_m)
        ego_info["risk_front_min_distance_m"] = float(risk_front_min_distance_m)
        ego_info["front_wall_penalty_applied"] = float(front_wall_penalty_applied)
        ego_info["risk_front_penalty_applied"] = float(risk_front_penalty_applied)
        ego_info["risk_side_penalty_applied"] = float(risk_side_penalty_applied)
        ego_info["straight_front_wall_min_distance_m"] = float(
            straight_front_wall_min_distance_m
        )
        ego_info["clear_straight_open"] = bool(clear_straight_open)
        ego_info["stuck_behind_steps"] = int(self._stuck_behind_steps)
        ego_info["stuck_behind_cooldown"] = int(self._stuck_behind_cooldown)
        ego_info["win_race_bonus_applied"] = win_race_bonus_applied
        ego_info["turn_throttle_penalty_applied"] = float(
            turn_throttle_penalty_applied
        )
        ego_info["turn_target_speed_penalty_applied"] = float(
            turn_target_speed_penalty_applied
        )
        ego_info["turn_target_speed_kmh"] = float(turn_target_speed_kmh)
        ego_info["near_wall_penalty_applied"] = float(near_wall_penalty_applied)
        ego_info["near_wall_min_distance_m"] = float(near_wall_min_distance_m)
        ego_info["near_wall_cooldown"] = int(self._near_wall_cooldown)
        ego_info["crash_sidewalk_penalty_applied"] = float(
            crash_sidewalk_penalty_applied
        )
        ego_info["broken_yellow_edge_penalty_applied"] = float(
            broken_yellow_edge_penalty_applied
        )
        ego_info["crash_sidewalk_hold_penalty_applied"] = float(
            crash_sidewalk_hold_penalty_applied
        )
        ego_info["out_of_road_hold_penalty_applied"] = float(
            out_of_road_hold_penalty_applied
        )
        ego_info["broken_yellow_hold_penalty_applied"] = float(
            broken_yellow_hold_penalty_applied
        )
        ego_info["hard_event_hold_active"] = bool(hard_event_hold_active)
        ego_info["crash_sidewalk_hold_remaining"] = int(
            self._crash_sidewalk_hold_remaining
        )
        ego_info["out_of_road_hold_remaining"] = int(self._out_of_road_hold_remaining)
        ego_info["broken_yellow_hold_remaining"] = int(
            self._broken_yellow_hold_remaining
        )
        ego_info["positive_shaping_blocked"] = positive_shaping_blocked
        ego_info["positive_shaping_scale"] = float(positive_shaping_scale)
        ego_info["turn_mag"] = turn_mag
        ego_info["on_broken_yellow_edge"] = on_broken_yellow_edge
        ego_info["combat_active"] = bool(combat_active)
        ego_info["combat_cooldown_remaining"] = int(self._combat_cooldown_remaining)
        ego_info["opp_min_distance_m"] = float(opp_min_distance_m)
        ego_info["opp_front_distance_m"] = float(opp_front_distance_m)
        ego_info["combat_soft_penalty_scale_applied"] = float(
            combat_soft_penalty_scale
        )
        ego_info["combat_brake_penalty_scale_applied"] = float(
            combat_brake_penalty_scale
        )
        ego_info["combat_event_penalty_scale_applied"] = float(
            combat_event_penalty_scale
        )
        ego_info["combat_hold_penalty_scale_applied"] = float(
            combat_hold_penalty_scale
        )
        # Standardized short keys used by diagnostics scripts.
        ego_info["r_speed_shaping"] = float(speed_shaping_applied)
        ego_info["r_rel_gap_margin"] = float(relative_gap_margin_reward_applied)
        ego_info["r_rel_gap_delta"] = float(relative_gap_delta_reward_applied)
        ego_info["p_brake_clear"] = float(straight_brake_penalty_applied)
        ego_info["p_coast_clear"] = float(straight_coast_penalty_applied)
        ego_info["p_decel_clear"] = float(straight_decel_penalty_applied)
        ego_info["p_front"] = float(risk_front_penalty_applied)
        ego_info["p_side"] = float(risk_side_penalty_applied)
        ego_info["stall_steps"] = self._stall_steps
        ego_info["reverse_steps"] = self._reverse_steps
        ego_info["recovery_armed"] = self._recovery_armed
        ego_info["recovery_ready"] = self._recovery_ready
        ego_info["recovery_bonus_applied"] = recovery_bonus_applied
        ego_info["raw_action"] = raw_action.copy()
        ego_info["applied_action"] = raw_action.copy()
        self._recent_turn_history.append(turn_mag)
        self._prev_speed_km_h = speed_km_h
        ego_info["early_terminated_by_wrapper"] = early_terminated
        ego_info["map_name"] = self._current_map_name
        ego_info["opponent_label"] = (
            self._opponent_fn.current_label
            if isinstance(self._opponent_fn, MixedOpponentPool)
            else self._opponent_label
        )

        return (
            ego_obs.copy(),
            float(final_reward),
            bool(ego_terminated),
            bool(ego_truncated),
            ego_info,
        )

    def set_opponent_policy(self, policy):
        """Update the opponent policy (e.g., for self-play curriculum).

        Args:
            policy: Either a string name ("random", "aggressive", "still")
                    or a callable with signature (obs, agent_id) -> action.
        """
        self.set_opponent_source(policy=policy)

    def set_opponent_source(self, policy=None, agent_dir=None, opponent_mix=None):
        """Update the active opponent source for future episodes."""
        provided = [policy is not None, agent_dir is not None, opponent_mix is not None]
        if sum(provided) != 1:
            raise ValueError(
                "Exactly one of policy, agent_dir, or opponent_mix must be provided."
            )

        if opponent_mix is not None:
            self._opponent_mix = copy.deepcopy(opponent_mix)
            self._opponent_agent_dir = None
            self._opponent_fn = MixedOpponentPool(self._opponent_mix)
            self._opponent_label = None
        elif agent_dir is not None:
            self._opponent_mix = None
            self._opponent_agent_dir = agent_dir
            self._opponent_fn = SelfPlayOpponent(agent_dir)
            self._opponent_label = os.path.basename(os.path.normpath(agent_dir))
        elif isinstance(policy, str):
            self._opponent_mix = None
            self._opponent_agent_dir = None
            self._opponent_fn = OPPONENT_POLICIES[policy]
            self._opponent_label = policy
        else:
            self._opponent_mix = None
            self._opponent_agent_dir = None
            self._opponent_fn = policy
            self._opponent_label = getattr(policy, "__name__", "custom")

    def render(self):
        pass

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
        if self._map_restore is not None:
            self._map_restore()
            self._map_restore = None


def make_racing_env(
    rank=0,
    num_agents=2,
    opponent_policy="aggressive",
    opponent_agent_dir=None,
    opponent_mix=None,
    map_name=None,
    map_names=None,
    extra_config=None,
    reward_config=None,
    enable_win_race_bonus=True,
    enable_lead_gap_bonus=True,
    win_race_bonus=WIN_RACE_BONUS,
    lead_gap_progress_bonus_scale=LEAD_GAP_PROGRESS_BONUS_SCALE,
):
    def _init():
        env = RacingEnv(
            num_agents=num_agents,
            opponent_policy=opponent_policy,
            opponent_agent_dir=opponent_agent_dir,
            opponent_mix=opponent_mix,
            map_name=map_name,
            map_names=map_names,
            extra_config=extra_config,
            reward_config=reward_config,
            random_seed=rank,
            enable_win_race_bonus=enable_win_race_bonus,
            enable_lead_gap_bonus=enable_lead_gap_bonus,
            win_race_bonus=win_race_bonus,
            lead_gap_progress_bonus_scale=lead_gap_progress_bonus_scale,
        )
        return env

    return _init
