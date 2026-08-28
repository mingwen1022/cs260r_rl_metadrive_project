"""
Full training script for the multi-agent racing environment.

Trains a PPO agent with:
- Curriculum learning (start with fewer opponents, scale up)
- Periodic evaluation with detailed metrics
- Self-play support (optional)
- TensorBoard logging

Usage:
    python train.py
    python train.py --total-timesteps 2000000 --num-agents 6
"""

import argparse
import copy
from datetime import datetime
import json
import os
import shutil
import time

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.torch_layers import (
    CombinedExtractor,
    FlattenExtractor,
    NatureCNN,
)
from stable_baselines3.common.vec_env import SubprocVecEnv

from agent_loader import load_policy
from custom_policies import (
    BranchFeaturesExtractor,
    ConvBranchFeaturesExtractor,
    LayerNormActorCriticPolicy,
    LayerNormMlpExtractor,
    PlainActorCriticPolicy,
)
from eval_local import evaluate_single_policy, evaluate_versus_policies
from env import OPPONENT_POLICIES, RacingEnv, make_racing_env
from racing_maps import RACING_MAPS, set_racing_map

UID = os.environ.get("CS260R_UID", "000000000")  # export CS260R_UID=<your UID> before submitting
NAME = os.environ.get("CS260R_NAME", "mw")  # export CS260R_NAME=<your agent name>

if UID == "000000000":
    print("[warn] CS260R_UID is not set; generated agent dirs will use the placeholder UID.")
if NAME == "Your Agent Name":
    print("Consider updating the agent name from the default placeholder.")


DEFAULT_POLICY_KWARGS = {
    "net_arch": {
        "pi": [256, 256],
        "vf": [256, 256],
    }
}

ACTIVATION_FN_ALIASES = {
    "relu": torch.nn.ReLU,
    "tanh": torch.nn.Tanh,
    "elu": torch.nn.ELU,
    "gelu": torch.nn.GELU,
    "leakyrelu": torch.nn.LeakyReLU,
    "selu": torch.nn.SELU,
    "silu": torch.nn.SiLU,
}

FEATURES_EXTRACTOR_CLASS_ALIASES = {
    "flattenextractor": FlattenExtractor,
    "naturecnn": NatureCNN,
    "combinedextractor": CombinedExtractor,
    "branchextractor": BranchFeaturesExtractor,
    "branchfeaturesextractor": BranchFeaturesExtractor,
    "convbranchextractor": ConvBranchFeaturesExtractor,
    "convbranchfeaturesextractor": ConvBranchFeaturesExtractor,
}

OPTIMIZER_CLASS_ALIASES = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "rmsprop": torch.optim.RMSprop,
    "sgd": torch.optim.SGD,
}

POLICY_ARCH_ALIASES = {
    "mlp": "MlpPolicy",
    "layernorm_mlp": LayerNormActorCriticPolicy,
    "plain_mlp": PlainActorCriticPolicy,
}

RESUME_MODE_CHOICES = ("full", "policy_only")

REWARD_CONFIG_FIELDS = (
    "progress_rate_bonus_scale",
    "early_accel_horizon",
    "early_accel_speed_scale",
    "early_accel_speed_norm",
    "straight_speed_bonus_scale",
    "straight_speed_bonus_threshold_kmh",
    "straight_speed_steer_threshold",
    "straight_speed_bonus_full_kmh",
    "straight_speed_bonus_power",
    "straight_speed_front_wall_angle_max_deg",
    "straight_speed_wall_clear_distance_m",
    "straight_speed_side_clear_distance_m",
    "global_speed_bonus_scale",
    "global_speed_bonus_norm",
    "finish_pace_bonus_scale",
    "finish_pace_target_steps",
    "recenter_bonus_scale",
    "recenter_delta_norm_m",
    "recenter_turn_history_steps",
    "recenter_turn_history_threshold",
    "recenter_current_turn_max",
    "recenter_speed_threshold_kmh",
    "recenter_side_clear_max_m",
    "recovery_straight_bonus_scale",
    "recovery_straight_min_kmh",
    "recovery_straight_max_kmh",
    "recovery_straight_accel_norm_kmh",
    "recovery_straight_turn_history_steps",
    "recovery_straight_turn_history_threshold",
    "recovery_straight_current_turn_max",
    "side_clear_penalty_scale",
    "side_clear_speed_threshold_kmh",
    "side_clear_warn_center_m",
    "side_clear_hard_center_m",
    "side_clear_angle_min_deg",
    "side_clear_angle_max_deg",
    "stuck_behind_penalty",
    "stuck_behind_steps",
    "stuck_behind_distance_threshold_m",
    "stuck_behind_angle_max_deg",
    "stuck_behind_cooldown_steps",
    "crash_sidewalk_event_penalty",
    "broken_yellow_edge_penalty",
    "high_turn_throttle_penalty_scale",
    "high_turn_throttle_steer_threshold",
    "high_turn_throttle_cmd_threshold",
    "high_turn_throttle_speed_threshold_kmh",
    "turn_target_speed_penalty_scale",
    "turn_target_speed_steer_threshold",
    "turn_target_speed_base_kmh",
    "turn_target_speed_min_kmh",
    "turn_target_speed_excess_norm_kmh",
    "near_wall_penalty_scale",
    "near_wall_turn_steer_threshold",
    "near_wall_speed_threshold_kmh",
    "near_wall_distance_threshold_m",
    "near_wall_angle_min_deg",
    "near_wall_angle_max_deg",
    "near_wall_cooldown_steps",
    "front_wall_penalty_scale",
    "front_wall_distance_threshold_m",
    "front_wall_speed_threshold_kmh",
    "front_wall_speed_norm_kmh",
    "front_wall_angle_max_deg",
    "front_wall_steer_gate_max",
    "speed_shaping_scale",
    "speed_shaping_turn_max",
    "speed_shaping_min_kmh",
    "speed_shaping_full_kmh",
    "speed_shaping_power",
    "speed_shaping_throttle_min",
    "speed_shaping_front_clear_distance_m",
    "speed_shaping_side_clear_distance_m",
    "speed_shaping_front_wall_clear_distance_m",
    "risk_front_penalty_scale",
    "risk_front_speed_threshold_kmh",
    "risk_front_speed_norm_kmh",
    "risk_front_distance_far_m",
    "risk_front_distance_near_m",
    "risk_front_angle_max_deg",
    "risk_front_turn_min",
    "risk_front_steer_gate_max",
    "risk_side_penalty_scale",
    "risk_side_speed_threshold_kmh",
    "risk_side_speed_norm_kmh",
    "risk_side_distance_far_m",
    "risk_side_distance_near_m",
    "straight_brake_penalty_scale",
    "straight_brake_turn_max",
    "straight_brake_speed_threshold_kmh",
    "straight_brake_cmd_threshold",
    "straight_brake_front_clear_distance_m",
    "straight_brake_side_clear_distance_m",
    "straight_coast_penalty_scale",
    "straight_coast_turn_max",
    "straight_coast_throttle_abs_max",
    "straight_coast_speed_min_kmh",
    "straight_coast_speed_max_kmh",
    "straight_coast_front_clear_distance_m",
    "straight_coast_side_clear_distance_m",
    "straight_decel_penalty_scale",
    "straight_decel_turn_max",
    "straight_decel_throttle_abs_max",
    "straight_decel_speed_min_kmh",
    "straight_decel_speed_max_kmh",
    "straight_decel_front_clear_distance_m",
    "straight_decel_side_clear_distance_m",
    "straight_decel_min_accel_kmh_per_step",
    "straight_decel_accel_norm_kmh_per_step",
    "hold_lead_bonus_scale",
    "hold_lead_ref_gap",
    "fall_behind_event_penalty",
    "relative_gap_margin_reward_scale",
    "relative_gap_margin_ref_gap",
    "relative_gap_delta_reward_scale",
    "relative_gap_delta_loss_scale",
    "relative_gap_catchup_delta_bonus_scale",
    "relative_gap_delta_reward_clip",
    "combat_opponent_distance_threshold_m",
    "combat_front_distance_threshold_m",
    "combat_front_angle_max_deg",
    "combat_cooldown_steps",
    "combat_soft_penalty_scale",
    "combat_straight_brake_penalty_scale",
    "combat_event_penalty_scale",
    "combat_hold_penalty_scale",
    "combat_positive_scale",
    "enable_wrapper_early_terminate",
    "early_terminate_stall_steps",
    "early_terminate_reverse_steps",
    "early_terminate_penalty",
    "crash_sidewalk_hold_steps",
    "crash_sidewalk_hold_penalty",
    "out_of_road_hold_steps",
    "out_of_road_hold_penalty",
    "broken_yellow_hold_steps",
    "broken_yellow_hold_penalty",
)


def linear_schedule(initial_value: float, end_fraction: float = 0.1):
    """Linear decay from initial_value to initial_value * end_fraction."""
    min_value = initial_value * end_fraction
    def schedule(progress_remaining: float) -> float:
        return min_value + progress_remaining * (initial_value - min_value)
    return schedule


def resolve_lr(raw_lr):
    """Parse lr config value.

    Supported formats:
        3e-4              constant lr
        linear_3e-4       linear decay to 10% of initial value
        linear_3e-4_0.05  linear decay to 5% of initial value
    """
    if isinstance(raw_lr, (int, float)):
        return float(raw_lr), f"constant {float(raw_lr)}"
    raw_str = str(raw_lr).strip().lower()
    if raw_str.startswith("linear_"):
        parts = raw_str.split("_")[1:]
        try:
            initial = float(parts[0])
            end_frac = float(parts[1]) if len(parts) > 1 else 0.1
        except (IndexError, ValueError) as exc:
            raise ValueError(
                f"Invalid lr schedule format: '{raw_lr}'. "
                "Expected 'linear_<float>' or 'linear_<float>_<end_fraction>'."
            ) from exc
        end_value = initial * end_frac
        return linear_schedule(initial, end_frac), f"linear {initial} -> {end_value}"
    try:
        return float(raw_str), f"constant {float(raw_str)}"
    except ValueError as exc:
        raise ValueError(
            f"Invalid lr value: '{raw_lr}'. "
            "Use a float (e.g. 3e-4) or 'linear_<float>' (e.g. linear_3e-4)."
        ) from exc


def parse_bool_arg(raw_value):
    if isinstance(raw_value, bool):
        return raw_value
    normalized = str(raw_value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {raw_value}")


class RacingMetricsCallback(BaseCallback):
    """Logs additional racing-specific metrics to TensorBoard."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self._episode_rewards = []
        self._episode_lengths = []
        self._route_completions = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._episode_rewards.append(info["episode"]["r"])
                self._episode_lengths.append(info["episode"]["l"])
            if "route_completion" in info:
                self._route_completions.append(info["route_completion"])

        if len(self._episode_rewards) >= 10:
            self.logger.record("racing/mean_reward", np.mean(self._episode_rewards))
            self.logger.record("racing/mean_length", np.mean(self._episode_lengths))
            if self._route_completions:
                self.logger.record(
                    "racing/mean_route_completion", np.mean(self._route_completions)
                )
            self._episode_rewards.clear()
            self._episode_lengths.clear()
            self._route_completions.clear()

        return True


RAW_EVAL_SPECIAL_TOKENS = {"current_best_raw_eval", "current_selfplay_snapshot"}


class RawEvalModelPolicy:
    """Adapter exposing the in-memory SB3 model through the exported policy API."""

    def __init__(self, model):
        self._model = model

    def reset(self):
        pass

    def __call__(self, obs):
        action, _ = self._model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)


def _run_on_map(map_name, fn):
    restore = set_racing_map(map_name)
    try:
        return fn()
    finally:
        restore()


def _sanitize_metric_name(raw_value):
    return "".join(
        ch if ch.isalnum() else "_" for ch in str(raw_value).strip().lower()
    ).strip("_")


def _append_jsonl(path, payload):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(_serialize_for_yaml(payload), sort_keys=False) + "\n")


def _select_agent_slot(summary_rows, agent_slot):
    for row in summary_rows:
        if row.get("agent_slot") == agent_slot:
            return row
    raise ValueError(f"Agent slot '{agent_slot}' not found in versus summary.")


class RawEvalCallback(BaseCallback):
    """Run fixed raw-env anchor evals and save the best checkpoint by raw metrics."""

    def __init__(
        self,
        *,
        save_dir,
        log_dir,
        base_agent_name,
        baseline_agent_dir,
        raw_eval_freq,
        raw_eval_num_episodes,
        seed,
        challenger_agent_dirs=None,
        verbose=0,
    ):
        super().__init__(verbose)
        self.save_dir = save_dir
        self.log_dir = log_dir
        self.base_agent_name = base_agent_name
        self.baseline_agent_dir = baseline_agent_dir
        self.raw_eval_freq = int(raw_eval_freq)
        self.raw_eval_num_episodes = int(raw_eval_num_episodes)
        self.seed = int(seed)
        self.challenger_agent_dirs = list(challenger_agent_dirs or [])
        self.best_model_dir = os.path.join(self.save_dir, "best_raw_eval")
        self.best_model_path = os.path.join(self.best_model_dir, "best_model.zip")
        self.best_agent_dir = os.path.abspath(
            os.path.join("agents", f"{self.base_agent_name}_best_raw_eval")
        )
        self.current_selfplay_snapshot_dir = os.path.abspath(
            os.path.join("agents", f"{self.base_agent_name}_selfplay_snapshot")
        )
        self.history_path = os.path.join(self.log_dir, "raw_eval_history.jsonl")
        self.best_summary_path = os.path.join(
            self.log_dir, "best_raw_eval_summary.yaml"
        )
        self.best_score = None
        self.best_record = None
        self._last_eval_step = 0
        self._anchor_specs = [
            {
                "key": "single_circuit_still",
                "mode": "single",
                "map_name": "circuit",
                "opponent": "still",
                "seed_offset": 0,
            },
            {
                "key": "single_hairpin_still",
                "mode": "single",
                "map_name": "hairpin",
                "opponent": "still",
                "seed_offset": 1,
            },
            {
                "key": "versus_circuit_baseline",
                "mode": "versus",
                "map_name": "circuit",
                "opponent": "baseline",
                "seed_offset": 2,
            },
            {
                "key": "versus_hairpin_baseline",
                "mode": "versus",
                "map_name": "hairpin",
                "opponent": "baseline",
                "seed_offset": 3,
            },
        ]
        self._anchor_log_aliases = {
            "single_circuit_still": "scs",
            "single_hairpin_still": "shs",
            "versus_circuit_baseline": "vcb",
            "versus_hairpin_baseline": "vhb",
        }
        self._metric_log_aliases = {
            "avg_reward": "rew",
            "avg_route_completion": "route",
            "avg_speed": "speed",
            "arrive_count": "arr",
            "win_count": "win",
            "lose_count": "lose",
            "speed_step50": "s50",
            "speed_step100": "s100",
            "speed_step150": "s150",
            "route_step50": "r50",
            "route_step100": "r100",
            "route_step150": "r150",
            "first_arrive_step_mean": "first_arr",
        }

    def _on_step(self) -> bool:
        if self.raw_eval_freq <= 0:
            return True
        if self.num_timesteps - self._last_eval_step < self.raw_eval_freq:
            return True

        self._last_eval_step = self.num_timesteps
        record = {
            "timesteps": int(self.num_timesteps),
            "anchor": self._run_anchor_eval(),
        }
        record["score"] = self._score_anchor_results(record["anchor"])
        self._record_anchor_metrics(record["anchor"])

        if self.challenger_agent_dirs:
            record["challenger"] = self._run_challenger_eval()
            self._record_challenger_metrics(record["challenger"])

        improved = self.best_score is None or record["score"] > self.best_score
        record["is_best"] = improved
        _append_jsonl(self.history_path, record)

        if improved:
            self.best_score = record["score"]
            self.best_record = record
            os.makedirs(self.best_model_dir, exist_ok=True)
            self.model.save(self.best_model_path)
            convert_to_submission(self.model, self.best_agent_dir)
            best_summary = {
                "saved_at": datetime.now().isoformat(timespec="seconds"),
                "timesteps": int(self.num_timesteps),
                "best_model_path": os.path.abspath(self.best_model_path),
                "best_agent_dir": os.path.abspath(self.best_agent_dir),
                "score": record["score"],
                "anchor": record["anchor"],
                "challenger": record.get("challenger"),
            }
            with open(self.best_summary_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(
                    _serialize_for_yaml(best_summary),
                    f,
                    sort_keys=False,
                    allow_unicode=False,
                )

        self.logger.record("raw_anchor/is_best", float(improved))
        self.logger.record("raw_anchor/score_vcb", float(record["score"][0]))
        self.logger.record("raw_anchor/score_vhb", float(record["score"][1]))
        self.logger.record("raw_anchor/score_scs_arr", float(record["score"][2]))
        self.logger.record("raw_anchor/score_avg_route", float(record["score"][3]))
        return True

    def _run_anchor_eval(self):
        results = {}
        for spec in self._anchor_specs:
            eval_seed = self.seed + spec["seed_offset"]
            if spec["mode"] == "single":
                ego_summary = _run_on_map(
                    spec["map_name"],
                    lambda spec=spec, eval_seed=eval_seed: evaluate_single_policy(
                        RawEvalModelPolicy(self.model),
                        OPPONENT_POLICIES[spec["opponent"]],
                        num_episodes=self.raw_eval_num_episodes,
                        num_agents=2,
                        render=False,
                        seed=eval_seed,
                    ),
                )
            else:
                ego_summary = _select_agent_slot(
                    _run_on_map(
                        spec["map_name"],
                        lambda spec=spec, eval_seed=eval_seed: evaluate_versus_policies(
                            {
                                "agent0": RawEvalModelPolicy(self.model),
                                "agent1": load_policy(self.baseline_agent_dir),
                            },
                            {
                                "agent0": "current_model",
                                "agent1": os.path.basename(
                                    os.path.normpath(self.baseline_agent_dir)
                                ),
                            },
                            num_episodes=self.raw_eval_num_episodes,
                            render=False,
                            seed=eval_seed,
                        ),
                    ),
                    "agent0",
                )
            results[spec["key"]] = ego_summary
        return results

    def _resolve_challenger_path(self, challenger_ref):
        if challenger_ref == "current_best_raw_eval":
            return self.best_agent_dir if os.path.isdir(self.best_agent_dir) else None
        if challenger_ref == "current_selfplay_snapshot":
            if os.path.isdir(self.current_selfplay_snapshot_dir):
                return self.current_selfplay_snapshot_dir
            if os.path.isdir(self.best_agent_dir):
                return self.best_agent_dir
            return None
        return challenger_ref

    def _run_challenger_eval(self):
        results = {}
        for challenger_ref in self.challenger_agent_dirs:
            resolved_path = self._resolve_challenger_path(challenger_ref)
            challenger_key = _sanitize_metric_name(challenger_ref)
            if resolved_path is None or not os.path.isdir(resolved_path):
                results[challenger_key] = {
                    "ref": challenger_ref,
                    "resolved_path": resolved_path,
                    "status": "skipped",
                    "reason": "challenger agent dir not available yet",
                }
                continue

            challenger_label = os.path.basename(os.path.normpath(resolved_path))
            map_results = {}
            for map_offset, map_name in enumerate(("circuit", "hairpin")):
                ego_summary = _select_agent_slot(
                    _run_on_map(
                        map_name,
                        lambda map_name=map_name, map_offset=map_offset: evaluate_versus_policies(
                            {
                                "agent0": RawEvalModelPolicy(self.model),
                                "agent1": load_policy(resolved_path),
                            },
                            {
                                "agent0": "current_model",
                                "agent1": challenger_label,
                            },
                            num_episodes=self.raw_eval_num_episodes,
                            render=False,
                            seed=self.seed + 10 + map_offset,
                        ),
                    ),
                    "agent0",
                )
                map_results[map_name] = ego_summary

            results[challenger_key] = {
                "ref": challenger_ref,
                "resolved_path": resolved_path,
                "status": "ok",
                "maps": map_results,
            }
        return results

    def _record_anchor_metrics(self, anchor_results):
        for key, summary in anchor_results.items():
            prefix = f"raw_anchor/{self._anchor_log_aliases.get(key, key)}"
            self._record_summary_metrics(prefix, summary)

    def _record_challenger_metrics(self, challenger_results):
        for idx, challenger_key in enumerate(sorted(challenger_results)):
            challenger_result = challenger_results[challenger_key]
            prefix = f"raw_ch/{idx}"
            if challenger_result.get("status") != "ok":
                self.logger.record(f"{prefix}/available", 0.0)
                continue
            self.logger.record(f"{prefix}/available", 1.0)
            for map_name, summary in challenger_result["maps"].items():
                self._record_summary_metrics(f"{prefix}/{map_name}", summary)

    def _record_summary_metrics(self, prefix, summary):
        metric_names = (
            "avg_reward",
            "avg_route_completion",
            "avg_speed",
            "arrive_count",
            "win_count",
            "lose_count",
            "speed_step50",
            "speed_step100",
            "speed_step150",
            "route_step50",
            "route_step100",
            "route_step150",
            "first_arrive_step_mean",
        )
        for metric_name in metric_names:
            value = summary.get(metric_name)
            if value in (None, ""):
                continue
            metric_alias = self._metric_log_aliases[metric_name]
            self.logger.record(f"{prefix}/{metric_alias}", float(value))

    def _score_anchor_results(self, anchor_results):
        versus_circuit = anchor_results["versus_circuit_baseline"]
        versus_hairpin = anchor_results["versus_hairpin_baseline"]
        single_circuit = anchor_results["single_circuit_still"]
        avg_route_completion = float(
            np.mean(
                [
                    anchor_results["single_circuit_still"]["avg_route_completion"],
                    anchor_results["single_hairpin_still"]["avg_route_completion"],
                    anchor_results["versus_circuit_baseline"]["avg_route_completion"],
                    anchor_results["versus_hairpin_baseline"]["avg_route_completion"],
                ]
            )
        )
        return (
            int(versus_circuit["win_count"]),
            int(versus_hairpin["win_count"]),
            int(single_circuit["arrive_count"]),
            avg_route_completion,
        )


def build_parser():
    parser = argparse.ArgumentParser(description="Train a racing agent (full example)")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file. Command-line args override YAML values.",
    )
    parser.add_argument("--total-timesteps", type=int, default=2_000_000)
    parser.add_argument("--num-train-envs", type=int, default=8)
    parser.add_argument("--num-eval-envs", type=int, default=2)
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument(
        "--map",
        type=str,
        default=None,
        help="Optional fixed training map name. Mutually exclusive with --train-maps.",
    )
    parser.add_argument(
        "--train-maps",
        type=str,
        default=None,
        help="Optional comma-separated map names for per-episode random training.",
    )
    parser.add_argument(
        "--opponent-policy",
        type=str,
        default="aggressive",
        help="Built-in opponent policy name. Mutually exclusive with --opponent-agent-dir.",
    )
    parser.add_argument(
        "--opponent-agent-dir",
        type=str,
        default=None,
        help="Optional exported agent directory used as the fixed training opponent.",
    )
    parser.add_argument(
        "--opponent-mix",
        type=str,
        default=None,
        help=(
            "Optional YAML list of episode-level opponent entries. Mutually exclusive "
            "with --opponent-policy and --opponent-agent-dir."
        ),
    )
    parser.add_argument(
        "--eval-opponent-mix",
        type=str,
        default=None,
        help=(
            "Optional YAML list of episode-level opponent entries used only for "
            "internal eval. Null reuses --opponent-mix."
        ),
    )
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument(
        "--run-name",
        type=str,
        default="auto",
        help="Optional run subdirectory for save_dir/log_dir. Use 'auto' for a timestamp, null/none to disable.",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Optional SB3 checkpoint/best/final path to resume from. Null/none starts fresh.",
    )
    parser.add_argument(
        "--resume-mode",
        type=str,
        default="full",
        choices=RESUME_MODE_CHOICES,
        help=(
            "Resume behavior. 'full' restores optimizer state and continues timesteps. "
            "'policy_only' copies only network weights into a fresh optimizer."
        ),
    )
    parser.add_argument("--save-freq", type=int, default=10_000)
    parser.add_argument("--eval-freq", type=int, default=50_000)
    parser.add_argument(
        "--raw-eval-freq",
        type=int,
        default=20_000,
        help="Fixed raw-env anchor eval cadence in environment timesteps.",
    )
    parser.add_argument(
        "--raw-eval-num-episodes",
        type=int,
        default=20,
        help="Episodes per raw-env anchor or challenger eval.",
    )
    parser.add_argument(
        "--raw-eval-baseline-agent-dir",
        type=str,
        default="agents/baseline_agent",
        help="Baseline exported agent directory used by the fixed raw anchor eval.",
    )
    parser.add_argument(
        "--raw-eval-challenger-agent-dirs",
        type=str,
        default=None,
        help=(
            "Optional YAML list or comma-separated challenger agent dirs for raw eval. "
            "Supports the special tokens current_best_raw_eval and "
            "current_selfplay_snapshot."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=str, default="3e-4",
                        help="Learning rate: float for constant, or 'linear_<float>' for linear decay to 0.")
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument(
        "--enable-win-race-bonus",
        type=parse_bool_arg,
        default=True,
        help="Whether to add a one-time bonus when ego reaches the finish before any opponent.",
    )
    parser.add_argument(
        "--enable-lead-gap-bonus",
        type=parse_bool_arg,
        default=True,
        help="Whether to reward only positive increases in ego lead gap over the best opponent.",
    )
    parser.add_argument(
        "--win-race-bonus",
        type=float,
        default=2.0,
        help="One-time bonus applied when ego finishes before all opponents.",
    )
    parser.add_argument(
        "--lead-gap-progress-bonus-scale",
        type=float,
        default=4.0,
        help="Scale for positive-only lead-gap progress reward.",
    )
    parser.add_argument(
        "--progress-rate-bonus-scale",
        type=float,
        default=150.0,
        help="Scale for route-delta progress shaping.",
    )
    parser.add_argument(
        "--early-accel-horizon",
        type=int,
        default=100,
        help="Number of early steps eligible for early acceleration shaping.",
    )
    parser.add_argument(
        "--early-accel-speed-scale",
        type=float,
        default=0.08,
        help="Scale for early acceleration speed shaping.",
    )
    parser.add_argument(
        "--early-accel-speed-norm",
        type=float,
        default=75.0,
        help="Speed normalization constant for early acceleration shaping.",
    )
    parser.add_argument(
        "--straight-speed-bonus-scale",
        type=float,
        default=0.0,
        help="Scale for straight-line speed shaping.",
    )
    parser.add_argument(
        "--straight-speed-bonus-threshold-kmh",
        type=float,
        default=50.0,
        help="Minimum speed for straight-line speed shaping.",
    )
    parser.add_argument(
        "--straight-speed-steer-threshold",
        type=float,
        default=0.30,
        help="Maximum turn magnitude considered straight for straight speed shaping.",
    )
    parser.add_argument(
        "--straight-speed-bonus-full-kmh",
        type=float,
        default=80.0,
        help="Speed where straight-line speed shaping reaches its cap.",
    )
    parser.add_argument(
        "--straight-speed-bonus-power",
        type=float,
        default=1.0,
        help="Exponent applied to straight-line speed shaping fraction; >1 emphasizes higher speeds.",
    )
    parser.add_argument(
        "--straight-speed-front-wall-angle-max-deg",
        type=float,
        default=25.0,
        help="Half-angle of the narrow front wall sector used by straight-line speed shaping.",
    )
    parser.add_argument(
        "--straight-speed-wall-clear-distance-m",
        type=float,
        default=4.5,
        help="Minimum front-wall clearance required for straight-line speed shaping.",
    )
    parser.add_argument(
        "--straight-speed-side-clear-distance-m",
        type=float,
        default=1.4,
        help="Minimum side clearance required for straight-line speed shaping.",
    )
    parser.add_argument(
        "--global-speed-bonus-scale",
        type=float,
        default=0.0,
        help="Scale for a global speed bonus applied on any forward-progress frame not blocked by penalties.",
    )
    parser.add_argument(
        "--global-speed-bonus-norm",
        type=float,
        default=75.0,
        help="Speed normalization constant for the global speed bonus.",
    )
    parser.add_argument(
        "--finish-pace-bonus-scale",
        type=float,
        default=0.0,
        help="One-time arrival bonus scaled by how early the agent finishes relative to a target step count.",
    )
    parser.add_argument(
        "--finish-pace-target-steps",
        type=int,
        default=1000,
        help="Target arrival step count used to normalize the finish-pace bonus.",
    )
    parser.add_argument(
        "--recenter-bonus-scale",
        type=float,
        default=0.0,
        help="Scale for a small reward that encourages moving away from the wall after corner exit.",
    )
    parser.add_argument(
        "--recenter-delta-norm-m",
        type=float,
        default=0.3,
        help="Side-clearance increase that saturates the recenter bonus.",
    )
    parser.add_argument(
        "--recenter-turn-history-steps",
        type=int,
        default=8,
        help="Number of recent steps inspected to detect a preceding corner before recentering.",
    )
    parser.add_argument(
        "--recenter-turn-history-threshold",
        type=float,
        default=0.55,
        help="Turn magnitude in recent history that arms the recenter bonus.",
    )
    parser.add_argument(
        "--recenter-current-turn-max",
        type=float,
        default=0.30,
        help="Maximum current turn magnitude allowed when applying the recenter bonus.",
    )
    parser.add_argument(
        "--recenter-speed-threshold-kmh",
        type=float,
        default=35.0,
        help="Minimum speed required to apply the recenter bonus.",
    )
    parser.add_argument(
        "--recenter-side-clear-max-m",
        type=float,
        default=2.5,
        help="Only apply the recenter bonus while the car is still relatively close to the wall.",
    )
    parser.add_argument(
        "--recovery-straight-bonus-scale",
        type=float,
        default=0.0,
        help="Scale for the post-corner straight recovery bonus that bridges acceleration back into the main straight-speed reward zone.",
    )
    parser.add_argument(
        "--recovery-straight-min-kmh",
        type=float,
        default=35.0,
        help="Minimum speed for the post-corner straight recovery bonus.",
    )
    parser.add_argument(
        "--recovery-straight-max-kmh",
        type=float,
        default=50.0,
        help="Maximum speed for the post-corner straight recovery bonus; above this the main straight-speed reward should dominate.",
    )
    parser.add_argument(
        "--recovery-straight-accel-norm-kmh",
        type=float,
        default=4.0,
        help="Speed increase that saturates the acceleration factor of the post-corner straight recovery bonus.",
    )
    parser.add_argument(
        "--recovery-straight-turn-history-steps",
        type=int,
        default=12,
        help="Number of recent steps inspected to detect a preceding corner before applying the post-corner straight recovery bonus.",
    )
    parser.add_argument(
        "--recovery-straight-turn-history-threshold",
        type=float,
        default=0.50,
        help="Recent turn magnitude threshold that arms the post-corner straight recovery bonus.",
    )
    parser.add_argument(
        "--recovery-straight-current-turn-max",
        type=float,
        default=0.45,
        help="Maximum current turn magnitude allowed when applying the post-corner straight recovery bonus.",
    )
    parser.add_argument(
        "--side-clear-penalty-scale",
        type=float,
        default=0.0,
        help="Scale for the side-boundary safety corridor penalty.",
    )
    parser.add_argument(
        "--side-clear-speed-threshold-kmh",
        type=float,
        default=40.0,
        help="Speed threshold for the side-boundary safety corridor penalty.",
    )
    parser.add_argument(
        "--side-clear-warn-center-m",
        type=float,
        default=1.4,
        help="Center-to-wall distance where the side-boundary penalty starts.",
    )
    parser.add_argument(
        "--side-clear-hard-center-m",
        type=float,
        default=1.2,
        help="Center-to-wall distance where the side-boundary penalty saturates.",
    )
    parser.add_argument(
        "--side-clear-angle-min-deg",
        type=float,
        default=80.0,
        help="Lower bound of the lateral side-detector sector for side-boundary penalty.",
    )
    parser.add_argument(
        "--side-clear-angle-max-deg",
        type=float,
        default=100.0,
        help="Upper bound of the lateral side-detector sector for side-boundary penalty.",
    )
    parser.add_argument(
        "--stuck-behind-penalty",
        type=float,
        default=0.0,
        help="One-time penalty when ego spends too many consecutive steps stuck behind a close front opponent without improving lead gap.",
    )
    parser.add_argument(
        "--stuck-behind-steps",
        type=int,
        default=12,
        help="Consecutive steps required before applying the stuck-behind penalty.",
    )
    parser.add_argument(
        "--stuck-behind-distance-threshold-m",
        type=float,
        default=10.0,
        help="Front lidar distance threshold in meters for the stuck-behind penalty.",
    )
    parser.add_argument(
        "--stuck-behind-angle-max-deg",
        type=float,
        default=12.0,
        help="Half-angle of the front lidar sector used to detect a blocking front opponent.",
    )
    parser.add_argument(
        "--stuck-behind-cooldown-steps",
        type=int,
        default=8,
        help="Cooldown after a stuck-behind penalty before it can trigger again.",
    )
    parser.add_argument(
        "--crash-sidewalk-event-penalty",
        type=float,
        default=25.0,
        help="One-time penalty when crash_sidewalk first becomes true.",
    )
    parser.add_argument(
        "--broken-yellow-edge-penalty",
        type=float,
        default=25.0,
        help="Penalty for touching ROAD_LINE_BROKEN_SINGLE_YELLOW before wall contact.",
    )
    parser.add_argument(
        "--high-turn-throttle-penalty-scale",
        type=float,
        default=8.0,
        help="Scale for the high-turn high-throttle penalty.",
    )
    parser.add_argument(
        "--high-turn-throttle-steer-threshold",
        type=float,
        default=0.60,
        help="Turn magnitude threshold for the high-turn high-throttle penalty.",
    )
    parser.add_argument(
        "--high-turn-throttle-cmd-threshold",
        type=float,
        default=0.65,
        help="Throttle threshold for the high-turn high-throttle penalty.",
    )
    parser.add_argument(
        "--high-turn-throttle-speed-threshold-kmh",
        type=float,
        default=50.0,
        help="Speed threshold for the high-turn high-throttle penalty.",
    )
    parser.add_argument(
        "--turn-target-speed-penalty-scale",
        type=float,
        default=8.0,
        help="Scale for the turn target-speed penalty.",
    )
    parser.add_argument(
        "--turn-target-speed-steer-threshold",
        type=float,
        default=0.70,
        help="Turn magnitude threshold for the turn target-speed penalty.",
    )
    parser.add_argument(
        "--turn-target-speed-base-kmh",
        type=float,
        default=50.0,
        help="Target speed at the turn target-speed threshold.",
    )
    parser.add_argument(
        "--turn-target-speed-min-kmh",
        type=float,
        default=28.0,
        help="Minimum target speed under the sharpest turns.",
    )
    parser.add_argument(
        "--turn-target-speed-excess-norm-kmh",
        type=float,
        default=20.0,
        help="Normalization range for speed excess in the turn target-speed penalty.",
    )
    parser.add_argument(
        "--near-wall-penalty-scale",
        type=float,
        default=8.0,
        help="Scale for the turn-aware near-wall penalty derived from side_detector.",
    )
    parser.add_argument(
        "--near-wall-turn-steer-threshold",
        type=float,
        default=0.35,
        help="Turn magnitude threshold for enabling the near-wall penalty.",
    )
    parser.add_argument(
        "--near-wall-speed-threshold-kmh",
        type=float,
        default=35.0,
        help="Speed threshold for enabling the near-wall penalty.",
    )
    parser.add_argument(
        "--near-wall-distance-threshold-m",
        type=float,
        default=2.5,
        help="Distance-to-wall threshold in meters for the near-wall penalty.",
    )
    parser.add_argument(
        "--near-wall-angle-min-deg",
        type=float,
        default=10.0,
        help="Lower bound of the forward inner-wall angular sector in degrees.",
    )
    parser.add_argument(
        "--near-wall-angle-max-deg",
        type=float,
        default=80.0,
        help="Upper bound of the forward inner-wall angular sector in degrees.",
    )
    parser.add_argument(
        "--near-wall-cooldown-steps",
        type=int,
        default=8,
        help="Steps to wait after a near-wall penalty before it can trigger again. Set 0 for continuous.",
    )
    parser.add_argument(
        "--front-wall-penalty-scale",
        type=float,
        default=0.0,
        help="Scale for front-wall speed penalty (0 = disabled).",
    )
    parser.add_argument(
        "--front-wall-distance-threshold-m",
        type=float,
        default=12.0,
        help="Front lidar distance at which penalty starts (meters).",
    )
    parser.add_argument(
        "--front-wall-speed-threshold-kmh",
        type=float,
        default=55.0,
        help="Speed above which front-wall penalty activates (km/h).",
    )
    parser.add_argument(
        "--front-wall-speed-norm-kmh",
        type=float,
        default=25.0,
        help="Speed range over which front-wall penalty scales to maximum (km/h).",
    )
    parser.add_argument(
        "--front-wall-angle-max-deg",
        type=float,
        default=30.0,
        help="Half-angle of the front lidar cone used for front-wall detection (degrees).",
    )
    parser.add_argument(
        "--front-wall-steer-gate-max",
        type=float,
        default=1.0,
        help="Steering magnitude above which front-wall penalty is suppressed (0.25 = only fires on near-straight approaches).",
    )
    parser.add_argument(
        "--speed-shaping-scale",
        type=float,
        default=0.0,
        help="Scale for continuous straight-line speed shaping under clear-space conditions.",
    )
    parser.add_argument(
        "--speed-shaping-turn-max",
        type=float,
        default=0.22,
        help="Maximum turn magnitude treated as straight for speed shaping.",
    )
    parser.add_argument(
        "--speed-shaping-min-kmh",
        type=float,
        default=45.0,
        help="Speed where speed shaping starts ramping up.",
    )
    parser.add_argument(
        "--speed-shaping-full-kmh",
        type=float,
        default=85.0,
        help="Speed where speed shaping saturates.",
    )
    parser.add_argument(
        "--speed-shaping-power",
        type=float,
        default=1.2,
        help="Exponent for speed-shaping ramp; >1 emphasizes higher speed.",
    )
    parser.add_argument(
        "--speed-shaping-throttle-min",
        type=float,
        default=-1.0,
        help="Minimum throttle command required for speed shaping.",
    )
    parser.add_argument(
        "--speed-shaping-front-clear-distance-m",
        type=float,
        default=18.0,
        help="Minimum front lidar clearance required for speed shaping.",
    )
    parser.add_argument(
        "--speed-shaping-side-clear-distance-m",
        type=float,
        default=1.2,
        help="Minimum side clearance required for speed shaping.",
    )
    parser.add_argument(
        "--speed-shaping-front-wall-clear-distance-m",
        type=float,
        default=4.5,
        help="Minimum narrow forward wall clearance required for speed shaping.",
    )
    parser.add_argument(
        "--risk-front-penalty-scale",
        type=float,
        default=0.0,
        help="Scale for continuous front-proximity risk penalty.",
    )
    parser.add_argument(
        "--risk-front-speed-threshold-kmh",
        type=float,
        default=35.0,
        help="Speed threshold for front-proximity risk penalty.",
    )
    parser.add_argument(
        "--risk-front-speed-norm-kmh",
        type=float,
        default=35.0,
        help="Speed normalization range for front-proximity risk penalty.",
    )
    parser.add_argument(
        "--risk-front-distance-far-m",
        type=float,
        default=8.0,
        help="Front distance where front risk penalty starts ramping.",
    )
    parser.add_argument(
        "--risk-front-distance-near-m",
        type=float,
        default=2.0,
        help="Front distance where front risk penalty saturates.",
    )
    parser.add_argument(
        "--risk-front-angle-max-deg",
        type=float,
        default=25.0,
        help="Half-angle of forward detector cone for front risk distance.",
    )
    parser.add_argument(
        "--risk-front-turn-min",
        type=float,
        default=0.0,
        help="Minimum turn magnitude required for front-proximity risk penalty.",
    )
    parser.add_argument(
        "--risk-front-steer-gate-max",
        type=float,
        default=1.0,
        help="Steering magnitude above which front risk penalty is suppressed.",
    )
    parser.add_argument(
        "--risk-side-penalty-scale",
        type=float,
        default=0.0,
        help="Scale for continuous side-proximity risk penalty.",
    )
    parser.add_argument(
        "--risk-side-speed-threshold-kmh",
        type=float,
        default=35.0,
        help="Speed threshold for side-proximity risk penalty.",
    )
    parser.add_argument(
        "--risk-side-speed-norm-kmh",
        type=float,
        default=35.0,
        help="Speed normalization range for side-proximity risk penalty.",
    )
    parser.add_argument(
        "--risk-side-distance-far-m",
        type=float,
        default=2.0,
        help="Side clearance where side risk penalty starts ramping.",
    )
    parser.add_argument(
        "--risk-side-distance-near-m",
        type=float,
        default=1.1,
        help="Side clearance where side risk penalty saturates.",
    )
    parser.add_argument(
        "--straight-brake-penalty-scale",
        type=float,
        default=0.0,
        help="Penalty scale for unnecessary braking on clear straights.",
    )
    parser.add_argument(
        "--straight-brake-turn-max",
        type=float,
        default=0.20,
        help="Maximum turn magnitude for straight-brake penalty to apply.",
    )
    parser.add_argument(
        "--straight-brake-speed-threshold-kmh",
        type=float,
        default=45.0,
        help="Speed threshold for straight-brake penalty (km/h).",
    )
    parser.add_argument(
        "--straight-brake-cmd-threshold",
        type=float,
        default=-0.30,
        help="Brake command threshold for straight-brake penalty (negative throttle).",
    )
    parser.add_argument(
        "--straight-brake-front-clear-distance-m",
        type=float,
        default=20.0,
        help="Minimum front lidar clearance to treat a brake as unnecessary (meters).",
    )
    parser.add_argument(
        "--straight-brake-side-clear-distance-m",
        type=float,
        default=1.2,
        help="Minimum side clearance to treat a brake as unnecessary (meters).",
    )
    parser.add_argument(
        "--straight-coast-penalty-scale",
        type=float,
        default=0.0,
        help="Penalty scale for low-throttle coasting on clear straights.",
    )
    parser.add_argument(
        "--straight-coast-turn-max",
        type=float,
        default=0.18,
        help="Maximum turn magnitude for straight-coast penalty to apply.",
    )
    parser.add_argument(
        "--straight-coast-throttle-abs-max",
        type=float,
        default=0.10,
        help="Absolute throttle bound treated as coasting for straight-coast penalty.",
    )
    parser.add_argument(
        "--straight-coast-speed-min-kmh",
        type=float,
        default=25.0,
        help="Minimum speed for straight-coast penalty (km/h).",
    )
    parser.add_argument(
        "--straight-coast-speed-max-kmh",
        type=float,
        default=65.0,
        help="Maximum speed for straight-coast penalty (km/h).",
    )
    parser.add_argument(
        "--straight-coast-front-clear-distance-m",
        type=float,
        default=20.0,
        help="Minimum front lidar clearance for straight-coast penalty (meters).",
    )
    parser.add_argument(
        "--straight-coast-side-clear-distance-m",
        type=float,
        default=1.2,
        help="Minimum side clearance for straight-coast penalty (meters).",
    )
    parser.add_argument(
        "--straight-decel-penalty-scale",
        type=float,
        default=0.0,
        help="Penalty scale for low-throttle straight-line speed-drop / no-accel behavior after corner exit.",
    )
    parser.add_argument(
        "--straight-decel-turn-max",
        type=float,
        default=0.20,
        help="Maximum turn magnitude for straight-decel penalty to apply.",
    )
    parser.add_argument(
        "--straight-decel-throttle-abs-max",
        type=float,
        default=0.20,
        help="Maximum absolute throttle treated as low-throttle for straight-decel penalty.",
    )
    parser.add_argument(
        "--straight-decel-speed-min-kmh",
        type=float,
        default=28.0,
        help="Minimum speed for straight-decel penalty (km/h).",
    )
    parser.add_argument(
        "--straight-decel-speed-max-kmh",
        type=float,
        default=70.0,
        help="Maximum speed for straight-decel penalty (km/h).",
    )
    parser.add_argument(
        "--straight-decel-front-clear-distance-m",
        type=float,
        default=20.0,
        help="Minimum front lidar clearance for straight-decel penalty (meters).",
    )
    parser.add_argument(
        "--straight-decel-side-clear-distance-m",
        type=float,
        default=1.2,
        help="Minimum side clearance for straight-decel penalty (meters).",
    )
    parser.add_argument(
        "--straight-decel-min-accel-kmh-per-step",
        type=float,
        default=0.05,
        help="Required minimum speed increase per step on clear straights; lower values trigger straight-decel penalty.",
    )
    parser.add_argument(
        "--straight-decel-accel-norm-kmh-per-step",
        type=float,
        default=0.8,
        help="Acceleration-deficit normalization range for straight-decel penalty.",
    )
    parser.add_argument(
        "--hold-lead-bonus-scale",
        type=float,
        default=0.0,
        help="Small per-step bonus for maintaining a positive lead while still making forward progress.",
    )
    parser.add_argument(
        "--hold-lead-ref-gap",
        type=float,
        default=0.02,
        help="Lead-gap value that saturates the hold-lead bonus.",
    )
    parser.add_argument(
        "--fall-behind-event-penalty",
        type=float,
        default=0.0,
        help="One-time penalty when the ego car transitions from non-losing to losing position.",
    )
    parser.add_argument(
        "--relative-gap-margin-reward-scale",
        type=float,
        default=0.0,
        help="Signed per-step reward scale based on smooth lead-gap margin (tanh).",
    )
    parser.add_argument(
        "--relative-gap-margin-ref-gap",
        type=float,
        default=0.08,
        help="Lead-gap reference used to normalize signed margin reward.",
    )
    parser.add_argument(
        "--relative-gap-delta-reward-scale",
        type=float,
        default=0.0,
        help="Base scale on lead-gap delta; positive delta rewards, negative delta penalizes.",
    )
    parser.add_argument(
        "--relative-gap-delta-loss-scale",
        type=float,
        default=1.3,
        help="Multiplier for negative lead-gap delta penalty.",
    )
    parser.add_argument(
        "--relative-gap-catchup-delta-bonus-scale",
        type=float,
        default=0.0,
        help="Extra bonus scale for positive lead-gap delta while currently behind.",
    )
    parser.add_argument(
        "--relative-gap-delta-reward-clip",
        type=float,
        default=1.0,
        help="Absolute per-step clip for lead-gap-delta reward term (0 disables clipping).",
    )
    parser.add_argument(
        "--combat-opponent-distance-threshold-m",
        type=float,
        default=8.0,
        help="Combat context trigger based on nearest-opponent geometric distance (meters).",
    )
    parser.add_argument(
        "--combat-front-distance-threshold-m",
        type=float,
        default=14.0,
        help="Combat context trigger based on nearest front-opponent distance (meters).",
    )
    parser.add_argument(
        "--combat-front-angle-max-deg",
        type=float,
        default=35.0,
        help="Forward cone half-angle for front-opponent combat distance (degrees).",
    )
    parser.add_argument(
        "--combat-cooldown-steps",
        type=int,
        default=25,
        help="Steps to keep combat context active after proximity trigger disappears.",
    )
    parser.add_argument(
        "--combat-soft-penalty-scale",
        type=float,
        default=0.25,
        help="Multiplier applied to selected soft penalties during combat context.",
    )
    parser.add_argument(
        "--combat-straight-brake-penalty-scale",
        type=float,
        default=0.55,
        help="Multiplier applied to straight-brake penalty during combat context.",
    )
    parser.add_argument(
        "--combat-event-penalty-scale",
        type=float,
        default=0.35,
        help="Multiplier applied to crash-sidewalk/broken-yellow event penalties during combat context.",
    )
    parser.add_argument(
        "--combat-hold-penalty-scale",
        type=float,
        default=0.20,
        help="Multiplier applied to crash-sidewalk/broken-yellow hold penalties during combat context.",
    )
    parser.add_argument(
        "--combat-positive-scale",
        type=float,
        default=0.35,
        help="Positive shaping scale when in combat context and only line/wall contacts are active.",
    )
    parser.add_argument(
        "--enable-wrapper-early-terminate",
        type=parse_bool_arg,
        default=False,
        help="Whether to end irrecoverably stalled episodes early in the wrapper.",
    )
    parser.add_argument(
        "--early-terminate-stall-steps",
        type=int,
        default=50,
        help="Wrapper early-terminate threshold for consecutive low-progress steps.",
    )
    parser.add_argument(
        "--early-terminate-reverse-steps",
        type=int,
        default=15,
        help="Wrapper early-terminate threshold for consecutive reverse-progress steps.",
    )
    parser.add_argument(
        "--early-terminate-penalty",
        type=float,
        default=3.0,
        help="Additional shaping penalty applied when wrapper early termination triggers.",
    )
    parser.add_argument(
        "--crash-sidewalk-hold-steps",
        type=int,
        default=0,
        help="Number of post-event hold steps for crash-sidewalk penalty.",
    )
    parser.add_argument(
        "--crash-sidewalk-hold-penalty",
        type=float,
        default=0.0,
        help="Per-step hold penalty after crash-sidewalk starts.",
    )
    parser.add_argument(
        "--out-of-road-hold-steps",
        type=int,
        default=0,
        help="Number of post-event hold steps for out-of-road penalty.",
    )
    parser.add_argument(
        "--out-of-road-hold-penalty",
        type=float,
        default=0.0,
        help="Per-step hold penalty after out-of-road starts.",
    )
    parser.add_argument(
        "--broken-yellow-hold-steps",
        type=int,
        default=0,
        help="Number of post-event hold steps for broken-yellow penalty.",
    )
    parser.add_argument(
        "--broken-yellow-hold-penalty",
        type=float,
        default=0.0,
        help="Per-step hold penalty after touching broken yellow edge.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Training device. 'auto' prefers mps, then cuda, then cpu.",
    )
    parser.add_argument(
        "--policy-kwargs",
        type=str,
        default=None,
        help="Optional YAML/JSON-like override for SB3 policy_kwargs. Use 'none' to keep defaults.",
    )
    parser.add_argument(
        "--policy-arch",
        type=str,
        default="mlp",
        choices=sorted(POLICY_ARCH_ALIASES),
        help="Policy architecture family used to build the actor/critic MLP.",
    )
    return parser


def load_config(config_path):
    """Load a YAML config file and return a flat dict of argument overrides."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    if not isinstance(config, dict):
        raise ValueError("Training config must be a YAML mapping at the top level.")

    return config


def parse_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=str, default=None)
    config_args, _ = config_parser.parse_known_args()

    parser = build_parser()
    if config_args.config:
        config_values = load_config(config_args.config)
        valid_keys = {action.dest for action in parser._actions}
        unknown_keys = sorted(set(config_values) - valid_keys)
        if unknown_keys:
            parser.error(
                f"Unknown config keys in {config_args.config}: {', '.join(unknown_keys)}"
            )
        parser.set_defaults(**config_values)

    return parser.parse_args()


def _parse_mapping_like(raw_value, field_name):
    if raw_value is None:
        return None
    if isinstance(raw_value, dict):
        return raw_value
    if isinstance(raw_value, str):
        if raw_value.strip().lower() in {"none", "null", ""}:
            return None
        parsed = yaml.safe_load(raw_value)
        if parsed is None:
            return None
        if not isinstance(parsed, dict):
            raise ValueError(f"{field_name} must be a mapping or null.")
        return parsed
    raise ValueError(f"{field_name} must be a mapping or null.")


def _resolve_activation_fn(activation_name):
    if activation_name is None:
        return None
    if isinstance(activation_name, type) and issubclass(
        activation_name, torch.nn.Module
    ):
        return activation_name
    if not isinstance(activation_name, str):
        raise ValueError("policy_kwargs.activation_fn must be a string or null.")

    normalized_name = activation_name.strip().lower().replace("_", "")
    if normalized_name not in ACTIVATION_FN_ALIASES:
        supported = ", ".join(sorted(ACTIVATION_FN_ALIASES))
        raise ValueError(
            "Unsupported policy_kwargs.activation_fn "
            f"'{activation_name}'. Supported values: {supported}"
        )
    return ACTIVATION_FN_ALIASES[normalized_name]


def _resolve_features_extractor_class(extractor_name):
    if extractor_name is None:
        return None
    if isinstance(extractor_name, type):
        return extractor_name
    if not isinstance(extractor_name, str):
        raise ValueError(
            "policy_kwargs.features_extractor_class must be a string or null."
        )

    normalized_name = extractor_name.strip().lower().replace("_", "")
    if normalized_name not in FEATURES_EXTRACTOR_CLASS_ALIASES:
        supported = ", ".join(sorted(FEATURES_EXTRACTOR_CLASS_ALIASES))
        raise ValueError(
            "Unsupported policy_kwargs.features_extractor_class "
            f"'{extractor_name}'. Supported values: {supported}"
        )
    return FEATURES_EXTRACTOR_CLASS_ALIASES[normalized_name]


def _resolve_optimizer_class(optimizer_name):
    if optimizer_name is None:
        return None
    if isinstance(optimizer_name, type):
        return optimizer_name
    if not isinstance(optimizer_name, str):
        raise ValueError("policy_kwargs.optimizer_class must be a string or null.")

    normalized_name = optimizer_name.strip().lower().replace("_", "")
    if normalized_name not in OPTIMIZER_CLASS_ALIASES:
        supported = ", ".join(sorted(OPTIMIZER_CLASS_ALIASES))
        raise ValueError(
            "Unsupported policy_kwargs.optimizer_class "
            f"'{optimizer_name}'. Supported values: {supported}"
        )
    return OPTIMIZER_CLASS_ALIASES[normalized_name]


def build_policy_kwargs(policy_kwargs_config):
    """Build SB3 policy_kwargs, preserving the current defaults when omitted."""
    config = _parse_mapping_like(policy_kwargs_config, "policy_kwargs")
    policy_kwargs = copy.deepcopy(DEFAULT_POLICY_KWARGS)

    if config is None:
        return policy_kwargs

    net_arch = config.get("net_arch")
    if net_arch is not None:
        if isinstance(net_arch, dict):
            merged_net_arch = copy.deepcopy(policy_kwargs["net_arch"])
            for branch in ("pi", "vf"):
                if branch in net_arch and net_arch[branch] is not None:
                    merged_net_arch[branch] = net_arch[branch]
            policy_kwargs["net_arch"] = merged_net_arch
        else:
            policy_kwargs["net_arch"] = net_arch

    for key, value in config.items():
        if key == "net_arch" or value is None:
            continue
        if key == "activation_fn":
            policy_kwargs[key] = _resolve_activation_fn(value)
        elif key == "features_extractor_class":
            policy_kwargs[key] = _resolve_features_extractor_class(value)
        elif key == "optimizer_class":
            policy_kwargs[key] = _resolve_optimizer_class(value)
        elif key in {"features_extractor_kwargs", "optimizer_kwargs"}:
            policy_kwargs[key] = _parse_mapping_like(value, f"policy_kwargs.{key}")
        else:
            policy_kwargs[key] = value

    if policy_kwargs.get("features_extractor_class") in {
        BranchFeaturesExtractor,
        ConvBranchFeaturesExtractor,
    }:
        extractor_kwargs = copy.deepcopy(
            policy_kwargs.get("features_extractor_kwargs") or {}
        )
        activation_fn = policy_kwargs.get("activation_fn", torch.nn.Tanh)
        extractor_kwargs.setdefault("activation_fn", activation_fn)
        extractor_kwargs.setdefault(
            "activation_name", getattr(activation_fn, "__name__", "Tanh")
        )
        policy_kwargs["features_extractor_kwargs"] = extractor_kwargs

    return policy_kwargs


def resolve_policy_arch(raw_policy_arch):
    if raw_policy_arch is None:
        return "mlp"
    if not isinstance(raw_policy_arch, str):
        raw_policy_arch = str(raw_policy_arch)

    normalized = raw_policy_arch.strip().lower()
    if normalized in {"", "none", "null"}:
        return "mlp"
    if normalized not in POLICY_ARCH_ALIASES:
        supported = ", ".join(sorted(POLICY_ARCH_ALIASES))
        raise ValueError(
            f"Unknown policy_arch '{raw_policy_arch}'. Supported values: {supported}"
        )
    return normalized


def infer_policy_arch_from_policy(policy):
    if isinstance(policy.mlp_extractor, LayerNormMlpExtractor):
        return "layernorm_mlp"
    if isinstance(policy, PlainActorCriticPolicy):
        return "plain_mlp"
    return "mlp"


def resolve_torch_device(requested_device):
    """Resolve the torch device to use for training."""
    mps_backend = getattr(torch.backends, "mps", None)
    mps_is_built = bool(mps_backend and mps_backend.is_built())
    mps_is_available = bool(mps_backend and mps_backend.is_available())
    cuda_is_available = torch.cuda.is_available()

    if requested_device == "auto":
        if mps_is_available:
            return "mps", "Auto-selected MPS"
        if cuda_is_available:
            return "cuda", "Auto-selected CUDA"
        return "cpu", "Auto-selected CPU"

    if requested_device == "mps":
        if mps_is_available:
            return "mps", "Using requested MPS"
        if not mps_is_built:
            raise RuntimeError(
                "--device mps was requested, but this PyTorch build has no MPS support."
            )
        raise RuntimeError(
            "--device mps was requested, but MPS is unavailable on this machine."
        )

    if requested_device == "cuda":
        if cuda_is_available:
            return "cuda", "Using requested CUDA"
        raise RuntimeError(
            "--device cuda was requested, but CUDA is unavailable on this machine."
        )

    return "cpu", "Using requested CPU"


def resolve_run_name(raw_run_name):
    if raw_run_name is None:
        return None
    if not isinstance(raw_run_name, str):
        return str(raw_run_name)

    normalized = raw_run_name.strip()
    if normalized.lower() in {"", "none", "null"}:
        return None
    if normalized.lower() == "auto":
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    return normalized


def resolve_resume_path(raw_resume_path):
    if raw_resume_path is None:
        return None
    if not isinstance(raw_resume_path, str):
        raw_resume_path = str(raw_resume_path)

    normalized = raw_resume_path.strip()
    if normalized.lower() in {"", "none", "null"}:
        return None

    candidate_paths = [normalized]
    if not normalized.endswith(".zip"):
        candidate_paths.append(f"{normalized}.zip")

    for candidate in candidate_paths:
        if os.path.exists(candidate):
            return os.path.abspath(candidate)

    checked = ", ".join(candidate_paths)
    raise FileNotFoundError(f"Resume checkpoint not found. Checked: {checked}")


def resolve_resume_mode(raw_resume_mode):
    normalized = _normalize_optional_string(raw_resume_mode)
    if normalized is None:
        return "full"
    normalized = normalized.lower().replace("-", "_")
    if normalized not in RESUME_MODE_CHOICES:
        supported = ", ".join(RESUME_MODE_CHOICES)
        raise ValueError(
            f"Unknown resume_mode '{raw_resume_mode}'. Supported values: {supported}"
        )
    return normalized


def _normalize_optional_string(value):
    if value is None:
        return None
    if not isinstance(value, str):
        value = str(value)
    normalized = value.strip()
    if normalized.lower() in {"", "none", "null"}:
        return None
    return normalized


def _normalize_string_list(raw_value, field_name):
    if raw_value is None:
        return None
    if isinstance(raw_value, (list, tuple)):
        items = list(raw_value)
    elif isinstance(raw_value, str):
        normalized = raw_value.strip()
        if normalized.lower() in {"", "none", "null"}:
            return None
        parsed = yaml.safe_load(normalized)
        if isinstance(parsed, list):
            items = parsed
        else:
            items = [item.strip() for item in normalized.split(",")]
    else:
        raise ValueError(f"{field_name} must be a list, comma-separated string, or null.")

    cleaned = []
    for item in items:
        normalized_item = _normalize_optional_string(item)
        if normalized_item is not None:
            cleaned.append(normalized_item)
    return cleaned or None


def resolve_training_maps(raw_map, raw_train_maps):
    resolved_map = _normalize_optional_string(raw_map)
    resolved_train_maps = _normalize_string_list(raw_train_maps, "train_maps")

    if resolved_map and resolved_train_maps:
        raise ValueError("map and train_maps are mutually exclusive.")

    if resolved_map:
        if resolved_map not in RACING_MAPS:
            raise ValueError(
                f"Unknown map '{resolved_map}'. Available maps: {sorted(RACING_MAPS)}"
            )
        return resolved_map, None

    if resolved_train_maps:
        unknown_maps = sorted(set(resolved_train_maps) - set(RACING_MAPS))
        if unknown_maps:
            raise ValueError(
                f"Unknown train_maps entries: {unknown_maps}. "
                f"Available maps: {sorted(RACING_MAPS)}"
            )
        return None, resolved_train_maps

    return "circuit", None


def resolve_opponent_source(raw_opponent_policy, raw_opponent_agent_dir):
    resolved_opponent_agent_dir = _normalize_optional_string(raw_opponent_agent_dir)
    resolved_opponent_policy = _normalize_optional_string(raw_opponent_policy)

    if resolved_opponent_policy and resolved_opponent_agent_dir:
        raise ValueError(
            "opponent_policy and opponent_agent_dir are mutually exclusive."
        )

    if resolved_opponent_agent_dir:
        if not os.path.isdir(resolved_opponent_agent_dir):
            raise FileNotFoundError(
                f"Opponent agent directory not found: {resolved_opponent_agent_dir}"
            )
        return None, resolved_opponent_agent_dir

    if resolved_opponent_policy is None:
        resolved_opponent_policy = "aggressive"

    if resolved_opponent_policy not in OPPONENT_POLICIES:
        raise ValueError(
            f"Unknown opponent_policy '{resolved_opponent_policy}'. "
            f"Available: {sorted(OPPONENT_POLICIES)}"
        )

    return resolved_opponent_policy, None


def resolve_opponent_mix(raw_opponent_mix, field_name):
    if raw_opponent_mix is None:
        return None

    if isinstance(raw_opponent_mix, str):
        normalized = raw_opponent_mix.strip()
        if normalized.lower() in {"", "none", "null"}:
            return None
        parsed = yaml.safe_load(normalized)
    else:
        parsed = raw_opponent_mix

    if parsed is None:
        return None

    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of opponent entries or null.")

    resolved = []
    total_weight = 0.0
    for index, raw_entry in enumerate(parsed):
        if not isinstance(raw_entry, dict):
            raise ValueError(f"{field_name}[{index}] must be a mapping.")

        entry_type = _normalize_optional_string(raw_entry.get("type"))
        if entry_type not in {"policy", "agent"}:
            raise ValueError(
                f"{field_name}[{index}].type must be 'policy' or 'agent'."
            )

        raw_weight = raw_entry.get("weight", 1.0)
        try:
            weight = float(raw_weight)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{field_name}[{index}].weight must be a positive number."
            ) from exc
        if weight <= 0.0:
            raise ValueError(f"{field_name}[{index}].weight must be > 0.")

        label = _normalize_optional_string(raw_entry.get("label"))
        resolved_entry = {
            "type": entry_type,
            "weight": weight,
        }

        if entry_type == "policy":
            policy_name = _normalize_optional_string(raw_entry.get("name"))
            if policy_name not in OPPONENT_POLICIES:
                raise ValueError(
                    f"{field_name}[{index}].name must be one of "
                    f"{sorted(OPPONENT_POLICIES)}."
                )
            resolved_entry["name"] = policy_name
            resolved_entry["label"] = label or policy_name
        else:
            agent_path = _normalize_optional_string(raw_entry.get("path"))
            if agent_path is None:
                raise ValueError(f"{field_name}[{index}].path is required.")
            if not os.path.isdir(agent_path):
                raise FileNotFoundError(
                    f"{field_name}[{index}] agent directory not found: {agent_path}"
                )
            agent_path = os.path.abspath(agent_path)
            resolved_entry["path"] = agent_path
            resolved_entry["label"] = label or os.path.basename(
                os.path.normpath(agent_path)
            )

        resolved.append(resolved_entry)
        total_weight += weight

    for entry in resolved:
        entry["weight"] = entry["weight"] / total_weight

    return resolved


def resolve_raw_eval_baseline_agent_dir(raw_baseline_agent_dir):
    resolved = _normalize_optional_string(raw_baseline_agent_dir)
    if resolved is None:
        raise ValueError("raw_eval_baseline_agent_dir must not be null.")
    if not os.path.isdir(resolved):
        raise FileNotFoundError(
            f"Raw eval baseline agent directory not found: {resolved}"
        )
    return os.path.abspath(resolved)


def resolve_raw_eval_challenger_agent_dirs(raw_value):
    challengers = _normalize_string_list(
        raw_value, "raw_eval_challenger_agent_dirs"
    )
    if challengers is None:
        return None

    resolved = []
    for challenger in challengers:
        if challenger in RAW_EVAL_SPECIAL_TOKENS:
            resolved.append(challenger)
            continue
        if not os.path.isdir(challenger):
            raise FileNotFoundError(
                f"Raw eval challenger agent directory not found: {challenger}"
            )
        resolved.append(os.path.abspath(challenger))
    return resolved


def _serialize_for_yaml(value):
    if isinstance(value, dict):
        return {k: _serialize_for_yaml(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_serialize_for_yaml(v) for v in value]
    if isinstance(value, tuple):
        return [_serialize_for_yaml(v) for v in value]
    if isinstance(value, type):
        return value.__name__
    return value


def build_reward_config(args):
    return {field: getattr(args, field) for field in REWARD_CONFIG_FIELDS}


def extract_policy_signature(policy):
    features_extractor_class = getattr(policy, "features_extractor_class", None)
    if features_extractor_class is None:
        features_extractor_class = type(policy.features_extractor)
    extractor_kwargs = copy.deepcopy(
        getattr(policy, "features_extractor_kwargs", None)
    )
    extractor_signature = None
    if hasattr(policy.features_extractor, "export_metadata"):
        extractor_signature = policy.features_extractor.export_metadata()
    return {
        "policy_arch": infer_policy_arch_from_policy(policy),
        "activation_fn": getattr(policy.activation_fn, "__name__", None),
        "net_arch": _serialize_for_yaml(copy.deepcopy(policy.net_arch)),
        "features_extractor_class": getattr(
            features_extractor_class, "__name__", str(features_extractor_class)
        ),
        "features_extractor_kwargs": _serialize_for_yaml(extractor_kwargs),
        "features_extractor_signature": _serialize_for_yaml(extractor_signature),
        "observation_space_shape": tuple(policy.observation_space.shape),
        "action_space_shape": tuple(policy.action_space.shape),
    }


def validate_policy_only_resume_compatibility(*, loaded_model, fresh_model, resume_from):
    loaded_signature = extract_policy_signature(loaded_model.policy)
    fresh_signature = extract_policy_signature(fresh_model.policy)
    mismatches = []
    for key in (
        "policy_arch",
        "activation_fn",
        "net_arch",
        "features_extractor_class",
        "features_extractor_kwargs",
        "features_extractor_signature",
        "observation_space_shape",
        "action_space_shape",
    ):
        if loaded_signature[key] != fresh_signature[key]:
            mismatches.append(
                f"{key}: checkpoint={loaded_signature[key]!r}, "
                f"current={fresh_signature[key]!r}"
            )
    if mismatches:
        mismatch_text = "; ".join(mismatches)
        raise ValueError(
            "policy_only resume is incompatible with the requested model "
            f"configuration for {resume_from}. Mismatches: {mismatch_text}"
        )


def save_run_config_snapshot(
    *,
    args,
    run_name,
    resume_from,
    save_dir,
    log_dir,
    device,
    policy_kwargs,
    resolved_map,
    resolved_train_maps,
    resolved_opponent_policy,
    resolved_opponent_agent_dir,
    resolved_opponent_mix,
    resolved_eval_opponent_mix,
    resolved_policy_arch,
    resolved_resume_mode,
    resolved_reward_config,
    resolved_raw_eval_baseline_agent_dir,
    resolved_raw_eval_challenger_agent_dirs,
):
    """Save the input config and resolved runtime config into the run log dir."""
    if args.config:
        shutil.copy2(args.config, os.path.join(log_dir, "source_train_config.yaml"))

    resolved_config = copy.deepcopy(vars(args))
    resolved_config["run_name"] = run_name
    resolved_config["save_dir_base"] = args.save_dir
    resolved_config["log_dir_base"] = args.log_dir
    resolved_config["save_dir"] = save_dir
    resolved_config["log_dir"] = log_dir
    resolved_config["resolved_resume_from"] = resume_from
    resolved_config["resolved_device"] = device
    resolved_config["resolved_policy_kwargs"] = _serialize_for_yaml(policy_kwargs)
    resolved_config["resolved_map"] = resolved_map
    resolved_config["resolved_train_maps"] = resolved_train_maps
    resolved_config["resolved_opponent_policy"] = resolved_opponent_policy
    resolved_config["resolved_opponent_agent_dir"] = resolved_opponent_agent_dir
    resolved_config["resolved_opponent_mix"] = resolved_opponent_mix
    resolved_config["resolved_eval_opponent_mix"] = resolved_eval_opponent_mix
    resolved_config["resolved_policy_arch"] = resolved_policy_arch
    resolved_config["resolved_resume_mode"] = resolved_resume_mode
    resolved_config["resolved_reward_config"] = _serialize_for_yaml(resolved_reward_config)
    resolved_config["resolved_raw_eval_baseline_agent_dir"] = (
        resolved_raw_eval_baseline_agent_dir
    )
    resolved_config["resolved_raw_eval_challenger_agent_dirs"] = (
        resolved_raw_eval_challenger_agent_dirs
    )
    resolved_config["saved_at"] = datetime.now().isoformat(timespec="seconds")

    with open(
        os.path.join(log_dir, "resolved_train_config.yaml"),
        "w",
        encoding="utf-8",
    ) as f:
        yaml.safe_dump(
            _serialize_for_yaml(resolved_config),
            f,
            sort_keys=False,
            allow_unicode=False,
        )


def main():
    args = parse_args()
    device, device_message = resolve_torch_device(args.device)
    resolved_lr, lr_description = resolve_lr(args.lr)
    policy_kwargs = build_policy_kwargs(args.policy_kwargs)
    resolved_policy_arch = resolve_policy_arch(args.policy_arch)
    if resolved_policy_arch != "layernorm_mlp":
        policy_kwargs.pop("layer_norm_eps", None)
    run_name = resolve_run_name(args.run_name)
    resume_from = resolve_resume_path(args.resume_from)
    resolved_resume_mode = resolve_resume_mode(args.resume_mode)
    resolved_reward_config = build_reward_config(args)
    resolved_map, resolved_train_maps = resolve_training_maps(
        args.map, args.train_maps
    )
    resolved_opponent_mix = resolve_opponent_mix(args.opponent_mix, "opponent_mix")
    if resolved_opponent_mix is not None:
        if _normalize_optional_string(args.opponent_policy) or _normalize_optional_string(
            args.opponent_agent_dir
        ):
            raise ValueError(
                "opponent_mix is mutually exclusive with opponent_policy and opponent_agent_dir."
            )
        resolved_opponent_policy = None
        resolved_opponent_agent_dir = None
    else:
        resolved_opponent_policy, resolved_opponent_agent_dir = resolve_opponent_source(
            args.opponent_policy, args.opponent_agent_dir
        )

    resolved_eval_opponent_mix = resolve_opponent_mix(
        args.eval_opponent_mix, "eval_opponent_mix"
    )
    if resolved_eval_opponent_mix is None:
        resolved_eval_opponent_mix = copy.deepcopy(resolved_opponent_mix)
    if args.raw_eval_freq > 0:
        resolved_raw_eval_baseline_agent_dir = resolve_raw_eval_baseline_agent_dir(
            args.raw_eval_baseline_agent_dir
        )
    else:
        resolved_raw_eval_baseline_agent_dir = None
    resolved_raw_eval_challenger_agent_dirs = resolve_raw_eval_challenger_agent_dirs(
        args.raw_eval_challenger_agent_dirs
    )

    save_dir = os.path.join(args.save_dir, run_name) if run_name else args.save_dir
    log_dir = os.path.join(args.log_dir, run_name) if run_name else args.log_dir
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    base_agent_name = f"agent_{UID}_{run_name}" if run_name else f"agent_{UID}"
    save_run_config_snapshot(
        args=args,
        run_name=run_name,
        resume_from=resume_from,
        save_dir=save_dir,
        log_dir=log_dir,
        device=device,
        policy_kwargs=policy_kwargs,
        resolved_map=resolved_map,
        resolved_train_maps=resolved_train_maps,
        resolved_opponent_policy=resolved_opponent_policy,
        resolved_opponent_agent_dir=resolved_opponent_agent_dir,
        resolved_opponent_mix=resolved_opponent_mix,
        resolved_eval_opponent_mix=resolved_eval_opponent_mix,
        resolved_policy_arch=resolved_policy_arch,
        resolved_resume_mode=resolved_resume_mode,
        resolved_reward_config=resolved_reward_config,
        resolved_raw_eval_baseline_agent_dir=resolved_raw_eval_baseline_agent_dir,
        resolved_raw_eval_challenger_agent_dirs=resolved_raw_eval_challenger_agent_dirs,
    )

    print("=" * 60)
    print("Multi-Agent Racing - Full Training Example")
    print("=" * 60)
    print(f"  Total timesteps: {args.total_timesteps:,}")
    print(f"  Train envs: {args.num_train_envs}")
    print(f"  Agents per race: {args.num_agents}")
    print(f"  Opponent policy: {resolved_opponent_policy or 'none'}")
    print(f"  Opponent agent dir: {resolved_opponent_agent_dir or 'none'}")
    print(f"  Opponent mix: {resolved_opponent_mix or 'none'}")
    print(f"  Eval opponent mix: {resolved_eval_opponent_mix or 'none'}")
    print(f"  Raw eval freq: {args.raw_eval_freq}")
    print(f"  Raw eval episodes: {args.raw_eval_num_episodes}")
    print(
        "  Raw eval baseline agent dir: "
        f"{resolved_raw_eval_baseline_agent_dir or 'none'}"
    )
    print(
        "  Raw eval challenger agent dirs: "
        f"{resolved_raw_eval_challenger_agent_dirs or 'none'}"
    )
    print(f"  Map: {resolved_map or 'none'}")
    print(f"  Train maps: {resolved_train_maps or 'none'}")
    print(f"  LR: {lr_description}, Batch: {args.batch_size}")
    print(f"  Seed: {args.seed}")
    print(f"  VF coef: {args.vf_coef}, Max grad norm: {args.max_grad_norm}")
    print(
        "  Competitive bonus: "
        f"win={args.enable_win_race_bonus} ({args.win_race_bonus}), "
        f"lead_gap={args.enable_lead_gap_bonus} ({args.lead_gap_progress_bonus_scale})"
    )
    print(f"  Resume mode: {resolved_resume_mode}")
    print(f"  Reward config: {resolved_reward_config}")
    print(f"  Device: {device} ({device_message})")
    print(f"  Config: {args.config or 'none'}")
    print(f"  Run name: {run_name or 'none'}")
    print(f"  Resume from: {resume_from or 'none'}")
    print(f"  Save dir: {save_dir}")
    print(f"  Log dir: {log_dir}")
    print(f"  Policy arch: {resolved_policy_arch}")
    print(f"  Policy kwargs: {policy_kwargs}")
    print("=" * 60)

    # Create environments
    train_envs = SubprocVecEnv(
        [
            make_racing_env(
                rank=i,
                num_agents=args.num_agents,
                opponent_policy=resolved_opponent_policy,
                opponent_agent_dir=resolved_opponent_agent_dir,
                opponent_mix=resolved_opponent_mix,
                map_name=resolved_map,
                map_names=resolved_train_maps,
                enable_win_race_bonus=args.enable_win_race_bonus,
                enable_lead_gap_bonus=args.enable_lead_gap_bonus,
                win_race_bonus=args.win_race_bonus,
                lead_gap_progress_bonus_scale=args.lead_gap_progress_bonus_scale,
                reward_config=resolved_reward_config,
            )
            for i in range(args.num_train_envs)
        ]
    )

    eval_envs = SubprocVecEnv(
        [
            make_racing_env(
                rank=100 + i,
                num_agents=args.num_agents,
                opponent_policy=(
                    None if resolved_eval_opponent_mix is not None else resolved_opponent_policy
                ),
                opponent_agent_dir=(
                    None
                    if resolved_eval_opponent_mix is not None
                    else resolved_opponent_agent_dir
                ),
                opponent_mix=resolved_eval_opponent_mix,
                map_name=resolved_map,
                map_names=resolved_train_maps,
                enable_win_race_bonus=args.enable_win_race_bonus,
                enable_lead_gap_bonus=args.enable_lead_gap_bonus,
                win_race_bonus=args.win_race_bonus,
                lead_gap_progress_bonus_scale=args.lead_gap_progress_bonus_scale,
                reward_config=resolved_reward_config,
            )
            for i in range(args.num_eval_envs)
        ]
    )

    # Callbacks
    callbacks = [
        CheckpointCallback(
            save_freq=max(args.save_freq // args.num_train_envs, 1),
            save_path=save_dir,
            name_prefix="racing_ppo",
        ),
        EvalCallback(
            eval_envs,
            best_model_save_path=os.path.join(save_dir, "best"),
            log_path=log_dir,
            eval_freq=max(args.eval_freq // args.num_train_envs, 1),
            n_eval_episodes=16,
            deterministic=True,
        ),
        RacingMetricsCallback(),
        RawEvalCallback(
            save_dir=save_dir,
            log_dir=log_dir,
            base_agent_name=base_agent_name,
            baseline_agent_dir=resolved_raw_eval_baseline_agent_dir,
            raw_eval_freq=args.raw_eval_freq,
            raw_eval_num_episodes=args.raw_eval_num_episodes,
            seed=args.seed,
            challenger_agent_dirs=resolved_raw_eval_challenger_agent_dirs,
            verbose=1,
        ),
    ]

    model_kwargs = dict(
        device=device,
        verbose=1,
        seed=args.seed,
        tensorboard_log=log_dir,
        n_steps=args.n_steps,
        n_epochs=args.n_epochs,
        learning_rate=resolved_lr,
        batch_size=args.batch_size,
        clip_range=args.clip_range,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        policy_kwargs=policy_kwargs,
    )
    policy_class = POLICY_ARCH_ALIASES[resolved_policy_arch]

    # Create or resume PPO agent with tuned hyperparameters
    if resume_from and resolved_resume_mode == "full":
        print(f"\nResuming PPO from {resume_from} (full)")
        print("  total_timesteps will be treated as additional training steps.")
        model = PPO.load(
            resume_from,
            env=train_envs,
            **model_kwargs,
        )
        loaded_policy_arch = infer_policy_arch_from_policy(model.policy)
        if loaded_policy_arch != resolved_policy_arch:
            raise ValueError(
                "resume_from architecture does not match policy_arch. "
                f"Requested '{resolved_policy_arch}', but checkpoint contains "
                f"'{loaded_policy_arch}'. Start from scratch or resume from a "
                "checkpoint built with the same architecture."
            )
    else:
        model = PPO(
            policy_class,
            train_envs,
            **model_kwargs,
        )
        if resume_from and resolved_resume_mode == "policy_only":
            print(f"\nResuming PPO from {resume_from} (policy_only)")
            print("  network weights will be restored into a fresh optimizer state.")
            checkpoint_model = PPO.load(resume_from, device=device)
            validate_policy_only_resume_compatibility(
                loaded_model=checkpoint_model,
                fresh_model=model,
                resume_from=resume_from,
            )
            try:
                model.policy.load_state_dict(
                    checkpoint_model.policy.state_dict(),
                    strict=True,
                )
            except RuntimeError as exc:
                raise ValueError(
                    "policy_only resume could not load the checkpoint weights into "
                    f"the requested model configuration: {resume_from}"
                ) from exc
            del checkpoint_model

    print(f"\nPolicy architecture: {model.policy}")
    print(f"Observation space: {train_envs.observation_space}")
    print(f"Action space: {train_envs.action_space}")
    print()

    t0 = time.time()
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callbacks,
        reset_num_timesteps=(
            resolved_resume_mode == "policy_only" or not bool(resume_from)
        ),
        progress_bar=True,
    )
    elapsed = time.time() - t0

    # Save final model
    final_path = os.path.join(save_dir, "racing_ppo_final")
    model.save(final_path)
    print(f"\nTraining complete in {elapsed:.0f}s")
    print(f"Final model saved to {final_path}")

    # Auto-convert to submission format
    print("\nConverting to submission format...")
    best_path = os.path.join(save_dir, "best", "best_model.zip")
    if os.path.exists(best_path):
        best_export_model = PPO.load(best_path, device=device)
        best_agent_dir = os.path.join("agents", base_agent_name)
        convert_to_submission(best_export_model, best_agent_dir)
        print(f"Best model exported to {best_agent_dir}/")
    else:
        print("Best model not found, skipping best export.")

    final_agent_dir = os.path.join("agents", f"{base_agent_name}_final")
    convert_to_submission(model, final_agent_dir)
    print(f"Final model exported to {final_agent_dir}/")

    train_envs.close()
    eval_envs.close()


def _extract_linear_hidden_sizes(module):
    hidden_sizes = []
    for layer in module:
        if isinstance(layer, torch.nn.Linear):
            hidden_sizes.append(layer.out_features)
    return hidden_sizes


def _cpu_state_dict(module):
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def convert_to_submission(model, output_dir):
    """Extract policy from SB3 model and save as standalone agent."""
    os.makedirs(output_dir, exist_ok=True)
    policy = model.policy

    obs_dim = policy.observation_space.shape[0]
    action_dim = policy.action_space.shape[0]
    arch_type = infer_policy_arch_from_policy(policy)
    activation_name = getattr(policy.activation_fn, "__name__", None)
    if activation_name is None:
        raise ValueError("Unable to determine policy activation function for export.")

    features_extractor = policy.features_extractor
    features_extractor_class = type(features_extractor).__name__
    policy_hidden_sizes = _extract_linear_hidden_sizes(policy.mlp_extractor.policy_net)

    checkpoint = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "policy_hidden_sizes": policy_hidden_sizes,
        "arch_type": arch_type,
        "activation_name": activation_name,
        "layer_norm_eps": (
            float(getattr(policy, "layer_norm_eps", 1e-5))
            if arch_type == "layernorm_mlp"
            else None
        ),
        "features_extractor_class": features_extractor_class,
        "policy_net_state_dict": _cpu_state_dict(policy.mlp_extractor.policy_net),
        "action_mean_state_dict": _cpu_state_dict(policy.action_net),
    }

    if hasattr(features_extractor, "export_metadata"):
        checkpoint["features_extractor_metadata"] = features_extractor.export_metadata()
        checkpoint["features_extractor_state_dict"] = _cpu_state_dict(features_extractor)
    else:
        checkpoint["features_extractor_metadata"] = None
        checkpoint["features_extractor_state_dict"] = None

    torch.save(checkpoint, os.path.join(output_dir, "model.pt"))

    agent_code = '''"""Exported trained racing agent."""

import os
import numpy as np
import torch
import torch.nn as nn


def _build_policy_mlp(input_dim, hidden_sizes, activation_name, arch_type="mlp", layer_norm_eps=1e-5):
    activation_cls = getattr(nn, activation_name, None)
    if activation_cls is None:
        raise ValueError(f"Unsupported activation function: {activation_name}")
    layers = []
    in_dim = input_dim
    for hidden_dim in hidden_sizes:
        layers.append(nn.Linear(in_dim, hidden_dim))
        if arch_type == "layernorm_mlp":
            layers.append(nn.LayerNorm(hidden_dim, eps=layer_norm_eps))
        layers.append(activation_cls())
        in_dim = hidden_dim
    return nn.Sequential(*layers), in_dim


class BranchFeaturesExtractor(nn.Module):
    def __init__(self, metadata):
        super().__init__()
        self.split_dims = {
            key: tuple(value) for key, value in metadata["split_dims"].items()
        }
        self.branch_hidden_dims = {
            key: list(value) for key, value in metadata["branch_hidden_dims"].items()
        }
        self.fused_dim = int(metadata["fused_dim"])
        self.activation_name = metadata["activation_name"]
        activation_cls = getattr(nn, self.activation_name, None)
        if activation_cls is None:
            raise ValueError(f"Unsupported activation function: {self.activation_name}")

        side_dim = self.split_dims["side_detector"][1] - self.split_dims["side_detector"][0]
        ego_dim = self.split_dims["ego_core"][1] - self.split_dims["ego_core"][0]
        navi_dim = self.split_dims["navi"][1] - self.split_dims["navi"][0]
        lidar_dim = self.split_dims["lidar"][1] - self.split_dims["lidar"][0]

        self.side_branch, side_out_dim = _build_policy_mlp(
            side_dim,
            self.branch_hidden_dims["side_detector"],
            self.activation_name,
            arch_type="mlp",
        )
        self.ego_navi_branch, ego_navi_out_dim = _build_policy_mlp(
            ego_dim + navi_dim,
            self.branch_hidden_dims["ego_navi"],
            self.activation_name,
            arch_type="mlp",
        )
        self.lidar_branch, lidar_out_dim = _build_policy_mlp(
            lidar_dim,
            self.branch_hidden_dims["lidar"],
            self.activation_name,
            arch_type="mlp",
        )
        fusion_in_dim = side_out_dim + ego_navi_out_dim + lidar_out_dim
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in_dim, self.fused_dim),
            activation_cls(),
        )

    def forward(self, obs):
        side_slice = slice(*self.split_dims["side_detector"])
        ego_slice = slice(*self.split_dims["ego_core"])
        navi_slice = slice(*self.split_dims["navi"])
        lidar_slice = slice(*self.split_dims["lidar"])
        side_features = self.side_branch(obs[..., side_slice])
        ego_navi = torch.cat([obs[..., ego_slice], obs[..., navi_slice]], dim=-1)
        ego_navi_features = self.ego_navi_branch(ego_navi)
        lidar_features = self.lidar_branch(obs[..., lidar_slice])
        fused = torch.cat([side_features, ego_navi_features, lidar_features], dim=-1)
        return self.fusion(fused)


class ConvBranchFeaturesExtractor(nn.Module):
    def __init__(self, metadata):
        super().__init__()
        self.split_dims = {
            key: tuple(value) for key, value in metadata["split_dims"].items()
        }
        self.ego_navi_hidden_dims = list(metadata["ego_navi_hidden_dims"])
        self.conv_channels = list(metadata["conv_channels"])
        self.kernel_size = int(metadata["kernel_size"])
        self.branch_output_dim = int(metadata["branch_output_dim"])
        self.fused_dim = int(metadata["fused_dim"])
        self.activation_name = metadata["activation_name"]
        activation_cls = getattr(nn, self.activation_name, None)
        if activation_cls is None:
            raise ValueError(f"Unsupported activation function: {self.activation_name}")

        side_dim = self.split_dims["side_detector"][1] - self.split_dims["side_detector"][0]
        ego_dim = self.split_dims["ego_core"][1] - self.split_dims["ego_core"][0]
        navi_dim = self.split_dims["navi"][1] - self.split_dims["navi"][0]
        lidar_dim = self.split_dims["lidar"][1] - self.split_dims["lidar"][0]

        self.side_branch = self._build_conv_branch(side_dim, activation_cls)
        self.ego_navi_branch, _ = _build_policy_mlp(
            ego_dim + navi_dim,
            self.ego_navi_hidden_dims,
            self.activation_name,
            arch_type="mlp",
        )
        self.lidar_branch = self._build_conv_branch(lidar_dim, activation_cls)
        self.fusion = nn.Sequential(
            nn.Linear(self.branch_output_dim * 3, self.fused_dim),
            activation_cls(),
        )

    def _build_conv_branch(self, input_dim, activation_cls):
        layers = []
        in_channels = 1
        padding = self.kernel_size // 2
        for out_channels in self.conv_channels:
            layers.append(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=self.kernel_size,
                    padding=padding,
                    padding_mode="circular",
                )
            )
            layers.append(activation_cls())
            in_channels = out_channels
        layers.append(nn.Flatten())
        layers.append(nn.Linear(in_channels * input_dim, self.branch_output_dim))
        layers.append(activation_cls())
        return nn.Sequential(*layers)

    def forward(self, obs):
        side_slice = slice(*self.split_dims["side_detector"])
        ego_slice = slice(*self.split_dims["ego_core"])
        navi_slice = slice(*self.split_dims["navi"])
        lidar_slice = slice(*self.split_dims["lidar"])
        side_features = self.side_branch(obs[..., side_slice].unsqueeze(-2))
        ego_navi = torch.cat([obs[..., ego_slice], obs[..., navi_slice]], dim=-1)
        ego_navi_features = self.ego_navi_branch(ego_navi)
        lidar_features = self.lidar_branch(obs[..., lidar_slice].unsqueeze(-2))
        fused = torch.cat([side_features, ego_navi_features, lidar_features], dim=-1)
        return self.fusion(fused)


class PolicyNetwork(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.obs_dim = int(checkpoint["obs_dim"])
        self.action_dim = int(checkpoint["action_dim"])
        self.arch_type = checkpoint.get("arch_type", "mlp")
        self.activation_name = checkpoint.get("activation_name", "Tanh")
        self.layer_norm_eps = checkpoint.get("layer_norm_eps", 1e-5)
        self.features_extractor_class = checkpoint.get("features_extractor_class", "FlattenExtractor")

        feature_dim = self.obs_dim
        self.features_extractor = None
        if self.features_extractor_class == "BranchFeaturesExtractor":
            metadata = checkpoint.get("features_extractor_metadata")
            if metadata is None:
                raise ValueError("Missing features_extractor_metadata for BranchFeaturesExtractor export.")
            self.features_extractor = BranchFeaturesExtractor(metadata)
            feature_dim = self.features_extractor.fused_dim
        elif self.features_extractor_class == "ConvBranchFeaturesExtractor":
            metadata = checkpoint.get("features_extractor_metadata")
            if metadata is None:
                raise ValueError("Missing features_extractor_metadata for ConvBranchFeaturesExtractor export.")
            self.features_extractor = ConvBranchFeaturesExtractor(metadata)
            feature_dim = self.features_extractor.fused_dim

        self.policy_features, last_dim = _build_policy_mlp(
            feature_dim,
            checkpoint["policy_hidden_sizes"],
            self.activation_name,
            arch_type=self.arch_type,
            layer_norm_eps=self.layer_norm_eps,
        )
        self.action_mean = nn.Linear(last_dim, self.action_dim)

        features_extractor_state = checkpoint.get("features_extractor_state_dict")
        if self.features_extractor is not None and features_extractor_state is not None:
            self.features_extractor.load_state_dict(features_extractor_state)
        self.policy_features.load_state_dict(checkpoint["policy_net_state_dict"])
        self.action_mean.load_state_dict(checkpoint["action_mean_state_dict"])

    def forward(self, obs):
        features = obs
        if self.features_extractor is not None:
            features = self.features_extractor(obs)
        latent = self.policy_features(features)
        return self.action_mean(latent)


class Policy:
    CREATOR_NAME = "__CREATOR_NAME__"
    CREATOR_UID = "__CREATOR_UID__"

    def __init__(self):
        model_path = os.path.join(os.path.dirname(__file__), "model.pt")
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model = PolicyNetwork(checkpoint)
        self.model.eval()

    def reset(self):
        pass

    @torch.no_grad()
    def __call__(self, obs):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        action = self.model(obs_tensor).squeeze(0).numpy()
        return np.clip(action, -1.0, 1.0)
'''
    agent_code = agent_code.replace("__CREATOR_NAME__", NAME).replace(
        "__CREATOR_UID__", UID
    )
    with open(os.path.join(output_dir, "agent.py"), "w", encoding="utf-8") as f:
        f.write(agent_code)


if __name__ == "__main__":
    main()
