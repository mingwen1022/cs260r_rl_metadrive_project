"""Reward precheck on circuit using wrapper-side reward diagnostics.

This script validates whether straight action penalties and continuous risk/speed
terms are firing as expected before long training runs.
"""

import argparse
import json
import os
import statistics
import sys
from typing import Dict, Tuple

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent_loader import load_policy
from env import DEFAULT_REWARD_CONFIG, RacingEnv


CIRCUIT_ZONES: Dict[str, Tuple[float, float]] = {
    "zone1_first_long_straight": (0.12, 0.24),
    "zone2_pre_finish_straight": (0.88, 0.99),
}


def _load_reward_config(config_path):
    if not config_path:
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {config_path} must be a YAML mapping.")
    return {k: cfg[k] for k in DEFAULT_REWARD_CONFIG.keys() if k in cfg}


def _mean(values):
    return float(np.mean(values)) if values else 0.0


def _median(values):
    return float(statistics.median(values)) if values else 0.0


def run_precheck(args):
    reward_cfg = _load_reward_config(args.config)
    policy = load_policy(args.agent_dir)
    env = RacingEnv(
        num_agents=1,
        opponent_policy=args.opponent_policy,
        map_name=args.map_name,
        reward_config=reward_cfg if reward_cfg else None,
        random_seed=args.seed,
    )

    summary = {
        "agent_dir": args.agent_dir,
        "config": args.config,
        "map": args.map_name,
        "episodes": args.episodes,
        "frames": 0,
        "arrive_count": 0,
        "avg_speed_kmh": 0.0,
        "avg_route_completion": 0.0,
        "penalty_frames": {
            "p_brake_clear": 0,
            "p_coast_clear": 0,
            "p_decel_clear": 0,
            "p_front": 0,
            "p_side": 0,
        },
        "trigger_coverage": {
            "brake_candidate_frames": 0,
            "brake_hit_frames": 0,
            "coast_candidate_frames": 0,
            "coast_hit_frames": 0,
            "decel_candidate_frames": 0,
            "decel_hit_frames": 0,
            "turn_false_positive_frames": 0,
        },
        "overlap": {
            "positive_and_action_penalty_frames": 0,
            "positive_and_risk_penalty_frames": 0,
        },
        "risk_front_distance_stats": {
            "min_m": 0.0,
            "p10_m": 0.0,
            "p50_m": 0.0,
            "p90_m": 0.0,
            "pct_below_far": 0.0,
            "pct_below_near": 0.0,
        },
        "straight_front_wall_stats": {
            "min_m": 0.0,
            "p10_m": 0.0,
            "p50_m": 0.0,
            "p90_m": 0.0,
        },
        "side_clear_stats": {
            "min_m": 0.0,
            "p10_m": 0.0,
            "p50_m": 0.0,
            "p90_m": 0.0,
        },
        "zones": {
            zone_name: {
                "frames": 0,
                "speed_mean_kmh": 0.0,
                "speed_median_kmh": 0.0,
                "brake_trigger_rate": 0.0,
                "coast_trigger_rate": 0.0,
                "decel_trigger_rate": 0.0,
            }
            for zone_name in CIRCUIT_ZONES
        },
    }

    ep_speed_means = []
    ep_routes = []
    zone_speed_values = {name: [] for name in CIRCUIT_ZONES}
    zone_brake_frames = {name: 0 for name in CIRCUIT_ZONES}
    zone_coast_frames = {name: 0 for name in CIRCUIT_ZONES}
    zone_decel_frames = {name: 0 for name in CIRCUIT_ZONES}
    risk_front_distance_values = []
    straight_front_wall_values = []
    side_clear_values = []

    brake_speed_th = float(
        reward_cfg.get(
            "straight_brake_speed_threshold_kmh",
            DEFAULT_REWARD_CONFIG["straight_brake_speed_threshold_kmh"],
        )
    )
    brake_cmd_th = float(
        reward_cfg.get(
            "straight_brake_cmd_threshold",
            DEFAULT_REWARD_CONFIG["straight_brake_cmd_threshold"],
        )
    )
    brake_turn_max = float(
        reward_cfg.get(
            "straight_brake_turn_max",
            DEFAULT_REWARD_CONFIG["straight_brake_turn_max"],
        )
    )

    coast_speed_min = float(
        reward_cfg.get(
            "straight_coast_speed_min_kmh",
            DEFAULT_REWARD_CONFIG["straight_coast_speed_min_kmh"],
        )
    )
    coast_speed_max = float(
        reward_cfg.get(
            "straight_coast_speed_max_kmh",
            DEFAULT_REWARD_CONFIG["straight_coast_speed_max_kmh"],
        )
    )
    coast_turn_max = float(
        reward_cfg.get(
            "straight_coast_turn_max",
            DEFAULT_REWARD_CONFIG["straight_coast_turn_max"],
        )
    )
    coast_throttle_max = float(
        reward_cfg.get(
            "straight_coast_throttle_abs_max",
            DEFAULT_REWARD_CONFIG["straight_coast_throttle_abs_max"],
        )
    )

    decel_speed_min = float(
        reward_cfg.get(
            "straight_decel_speed_min_kmh",
            DEFAULT_REWARD_CONFIG["straight_decel_speed_min_kmh"],
        )
    )
    decel_speed_max = float(
        reward_cfg.get(
            "straight_decel_speed_max_kmh",
            DEFAULT_REWARD_CONFIG["straight_decel_speed_max_kmh"],
        )
    )
    decel_turn_max = float(
        reward_cfg.get(
            "straight_decel_turn_max",
            DEFAULT_REWARD_CONFIG["straight_decel_turn_max"],
        )
    )
    decel_throttle_max = float(
        reward_cfg.get(
            "straight_decel_throttle_abs_max",
            DEFAULT_REWARD_CONFIG["straight_decel_throttle_abs_max"],
        )
    )
    decel_min_accel = float(
        reward_cfg.get(
            "straight_decel_min_accel_kmh_per_step",
            DEFAULT_REWARD_CONFIG["straight_decel_min_accel_kmh_per_step"],
        )
    )

    for ep in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + ep)
        if hasattr(policy, "reset"):
            policy.reset()
        done = False
        truncated = False
        ep_speeds = []
        last_route = 0.0

        while not (done or truncated):
            action = np.clip(np.asarray(policy(obs), dtype=np.float32), -1.0, 1.0)
            obs, _, done, truncated, info = env.step(action)

            speed = float(info.get("speed_km_h", 0.0))
            route = float(info.get("route_completion", 0.0))
            turn_mag = float(info.get("turn_mag", abs(float(action[0]))))
            throttle = float(action[1]) if action.shape[0] > 1 else 0.0
            speed_delta = float(info.get("speed_delta_km_h", 0.0))
            clear_straight = bool(info.get("clear_straight_open", False))

            p_brake = float(info.get("p_brake_clear", 0.0))
            p_coast = float(info.get("p_coast_clear", 0.0))
            p_decel = float(info.get("p_decel_clear", 0.0))
            p_front = float(info.get("p_front", 0.0))
            p_side = float(info.get("p_side", 0.0))
            r_speed = float(info.get("r_speed_shaping", 0.0))
            risk_front_dist = float(info.get("risk_front_min_distance_m", 0.0))
            straight_front_wall_dist = float(
                info.get("straight_front_wall_min_distance_m", 0.0)
            )
            side_clear_dist = float(info.get("side_clear_min_distance_m", 0.0))

            summary["frames"] += 1
            ep_speeds.append(speed)
            last_route = route
            risk_front_distance_values.append(risk_front_dist)
            straight_front_wall_values.append(straight_front_wall_dist)
            side_clear_values.append(side_clear_dist)

            if p_brake > 0.0:
                summary["penalty_frames"]["p_brake_clear"] += 1
            if p_coast > 0.0:
                summary["penalty_frames"]["p_coast_clear"] += 1
            if p_decel > 0.0:
                summary["penalty_frames"]["p_decel_clear"] += 1
            if p_front > 0.0:
                summary["penalty_frames"]["p_front"] += 1
            if p_side > 0.0:
                summary["penalty_frames"]["p_side"] += 1

            if (
                clear_straight
                and turn_mag < brake_turn_max
                and speed > brake_speed_th
                and throttle < brake_cmd_th
            ):
                summary["trigger_coverage"]["brake_candidate_frames"] += 1
                if p_brake > 0.0:
                    summary["trigger_coverage"]["brake_hit_frames"] += 1

            if (
                clear_straight
                and turn_mag < coast_turn_max
                and coast_speed_min < speed < coast_speed_max
                and abs(throttle) < coast_throttle_max
            ):
                summary["trigger_coverage"]["coast_candidate_frames"] += 1
                if p_coast > 0.0:
                    summary["trigger_coverage"]["coast_hit_frames"] += 1

            if (
                clear_straight
                and turn_mag < decel_turn_max
                and decel_speed_min < speed < decel_speed_max
                and abs(throttle) < decel_throttle_max
                and speed_delta < decel_min_accel
            ):
                summary["trigger_coverage"]["decel_candidate_frames"] += 1
                if p_decel > 0.0:
                    summary["trigger_coverage"]["decel_hit_frames"] += 1

            if turn_mag > 0.35 and (p_brake > 0.0 or p_coast > 0.0 or p_decel > 0.0):
                summary["trigger_coverage"]["turn_false_positive_frames"] += 1

            if r_speed > 0.0 and (p_brake + p_coast + p_decel) > 0.0:
                summary["overlap"]["positive_and_action_penalty_frames"] += 1
            if r_speed > 0.0 and (p_front + p_side) > 0.0:
                summary["overlap"]["positive_and_risk_penalty_frames"] += 1

            for zone_name, (lo, hi) in CIRCUIT_ZONES.items():
                if lo <= route <= hi:
                    summary["zones"][zone_name]["frames"] += 1
                    zone_speed_values[zone_name].append(speed)
                    if p_brake > 0.0:
                        zone_brake_frames[zone_name] += 1
                    if p_coast > 0.0:
                        zone_coast_frames[zone_name] += 1
                    if p_decel > 0.0:
                        zone_decel_frames[zone_name] += 1

        if bool(info.get("arrive_dest", False)):
            summary["arrive_count"] += 1
        ep_speed_means.append(_mean(ep_speeds))
        ep_routes.append(last_route)

    for zone_name in CIRCUIT_ZONES:
        frames = max(summary["zones"][zone_name]["frames"], 1)
        summary["zones"][zone_name]["speed_mean_kmh"] = _mean(zone_speed_values[zone_name])
        summary["zones"][zone_name]["speed_median_kmh"] = _median(zone_speed_values[zone_name])
        summary["zones"][zone_name]["brake_trigger_rate"] = (
            zone_brake_frames[zone_name] / frames
        )
        summary["zones"][zone_name]["coast_trigger_rate"] = (
            zone_coast_frames[zone_name] / frames
        )
        summary["zones"][zone_name]["decel_trigger_rate"] = (
            zone_decel_frames[zone_name] / frames
        )

    summary["avg_speed_kmh"] = _mean(ep_speed_means)
    summary["avg_route_completion"] = _mean(ep_routes)
    summary["arrive_rate"] = (
        summary["arrive_count"] / max(args.episodes, 1)
    )
    if risk_front_distance_values:
        arr = np.asarray(risk_front_distance_values, dtype=np.float32)
        summary["risk_front_distance_stats"] = {
            "min_m": float(np.min(arr)),
            "p10_m": float(np.quantile(arr, 0.1)),
            "p50_m": float(np.quantile(arr, 0.5)),
            "p90_m": float(np.quantile(arr, 0.9)),
            "pct_below_far": float(
                np.mean(arr < float(reward_cfg.get("risk_front_distance_far_m", 0.0)))
            ),
            "pct_below_near": float(
                np.mean(arr < float(reward_cfg.get("risk_front_distance_near_m", 0.0)))
            ),
        }
    if straight_front_wall_values:
        arr = np.asarray(straight_front_wall_values, dtype=np.float32)
        summary["straight_front_wall_stats"] = {
            "min_m": float(np.min(arr)),
            "p10_m": float(np.quantile(arr, 0.1)),
            "p50_m": float(np.quantile(arr, 0.5)),
            "p90_m": float(np.quantile(arr, 0.9)),
        }
    if side_clear_values:
        arr = np.asarray(side_clear_values, dtype=np.float32)
        summary["side_clear_stats"] = {
            "min_m": float(np.min(arr)),
            "p10_m": float(np.quantile(arr, 0.1)),
            "p50_m": float(np.quantile(arr, 0.5)),
            "p90_m": float(np.quantile(arr, 0.9)),
        }

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    env.close()
    print(json.dumps(summary, indent=2))
    print(f"\nSaved precheck summary to {args.out_json}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-dir", required=True)
    parser.add_argument("--config", default=None, help="Training YAML for reward params.")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--map-name", default="circuit")
    parser.add_argument("--opponent-policy", default="still")
    parser.add_argument(
        "--out-json",
        default="output/analysis/reward_precheck_summary.json",
    )
    args = parser.parse_args()
    run_precheck(args)


if __name__ == "__main__":
    main()
