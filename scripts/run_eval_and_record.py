#!/usr/bin/env python3
"""Run eval_local.py, persist raw logs, and append a CSV summary row."""

import argparse
import csv
import datetime as dt
import os
import re
import shlex
import subprocess
import sys


CSV_COLUMNS = [
    "run_id",
    "timestamp",
    "label",
    "mode",
    "map",
    "num_episodes",
    "num_agents",
    "opponent_policy",
    "seed",
    "agent_a_dir",
    "agent_b_dir",
    "command",
    "log_path",
    "agent_a_avg_reward",
    "agent_a_avg_route_completion",
    "agent_a_avg_speed",
    "agent_a_speed_step50",
    "agent_a_speed_step100",
    "agent_a_speed_step150",
    "agent_a_route_step50",
    "agent_a_route_step100",
    "agent_a_route_step150",
    "agent_a_first_arrive_step_mean",
    "agent_a_arrive_count",
    "agent_a_win_count",
    "agent_a_lose_count",
    "agent_b_avg_reward",
    "agent_b_avg_route_completion",
    "agent_b_avg_speed",
    "agent_b_speed_step50",
    "agent_b_speed_step100",
    "agent_b_speed_step150",
    "agent_b_route_step50",
    "agent_b_route_step100",
    "agent_b_route_step150",
    "agent_b_first_arrive_step_mean",
    "agent_b_arrive_count",
    "agent_b_win_count",
    "agent_b_lose_count",
]


SINGLE_PATTERNS = {
    "agent_a_avg_reward": re.compile(r"^\s*avg_reward:\s+(-?\d+(?:\.\d+)?)\s*$"),
    "agent_a_avg_route_completion": re.compile(
        r"^\s*avg_route_completion:\s+(\d+(?:\.\d+)?)%\s*$"
    ),
    "agent_a_avg_speed": re.compile(
        r"^\s*avg_speed:\s+(-?\d+(?:\.\d+)?)\s+km/h\s*$"
    ),
    "agent_a_speed_step50": re.compile(
        r"^\s*step50_speed:\s+(-?\d+(?:\.\d+)?)\s+km/h\s*$"
    ),
    "agent_a_speed_step100": re.compile(
        r"^\s*step100_speed:\s+(-?\d+(?:\.\d+)?)\s+km/h\s*$"
    ),
    "agent_a_speed_step150": re.compile(
        r"^\s*step150_speed:\s+(-?\d+(?:\.\d+)?)\s+km/h\s*$"
    ),
    "agent_a_route_step50": re.compile(
        r"^\s*step50_route:\s+(\d+(?:\.\d+)?)%\s*$"
    ),
    "agent_a_route_step100": re.compile(
        r"^\s*step100_route:\s+(\d+(?:\.\d+)?)%\s*$"
    ),
    "agent_a_route_step150": re.compile(
        r"^\s*step150_route:\s+(\d+(?:\.\d+)?)%\s*$"
    ),
    "agent_a_first_arrive_step_mean": re.compile(
        r"^\s*first_arrive_step_mean:\s+((?:-?\d+(?:\.\d+)?)|n/a)\s*$"
    ),
    "agent_a_arrive_count": re.compile(r"^\s*arrive_count:\s+(\d+)/(\d+)\s*$"),
    "agent_a_win_count": re.compile(r"^\s*win_count:\s+(\d+)\s*$"),
    "agent_a_lose_count": re.compile(r"^\s*lose_count:\s+(\d+)\s*$"),
}


VERSUS_PATTERN = re.compile(
    r"^\s*#\d+\s+"
    r"(?P<slot>agent\d+)\s+\((?P<name>[^)]+)\):\s+"
    r"wins=(?P<wins>\d+),\s+"
    r"losses=(?P<losses>\d+),\s+"
    r"avg_reward=(?P<avg_reward>-?\d+(?:\.\d+)?),\s+"
    r"avg_route=(?P<avg_route>\d+(?:\.\d+)?)%,\s+"
    r"avg_speed=(?P<avg_speed>-?\d+(?:\.\d+)?)\s+km/h,\s+"
    r"arrive=(?P<arrive>\d+)/(?P<num_episodes>\d+)\s*$"
)

VERSUS_STEP_PATTERN = re.compile(
    r"^\s*(?P<slot>agent\d+)_(?P<metric>"
    r"step50_speed|step100_speed|step150_speed|"
    r"step50_route|step100_route|step150_route|"
    r"first_arrive_step_mean"
    r"):\s+(?P<value>(?:-?\d+(?:\.\d+)?)|n/a)(?:\s+km/h|%)?\s*$"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run eval_local.py and record a CSV summary row."
    )
    parser.add_argument("--agent-dirs", type=str, nargs="+", required=True)
    parser.add_argument("--mode", type=str, default="single", choices=["single", "versus"])
    parser.add_argument("--num-episodes", type=int, default=5)
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument("--opponent-policy", type=str, default="aggressive")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--map", type=str, default="circuit")
    parser.add_argument("--csv-path", type=str, default="output/eval/results.csv")
    parser.add_argument("--log-dir", type=str, default="output/eval/logs")
    parser.add_argument("--label", type=str, default="")
    return parser.parse_args()


def ensure_parent_dir(path):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def make_run_id(mode, map_name):
    now = dt.datetime.now()
    return f"{now.strftime('%Y%m%d_%H%M%S_%f')[:-3]}_{mode}_{map_name}"


def build_eval_command(args):
    command = [
        sys.executable,
        "-u",
        "eval_local.py",
        "--agent-dirs",
        *args.agent_dirs,
        "--mode",
        args.mode,
        "--num-episodes",
        str(args.num_episodes),
        "--map",
        args.map,
        "--seed",
        str(args.seed),
    ]
    if args.mode == "single":
        command.extend(
            [
                "--num-agents",
                str(args.num_agents),
                "--opponent-policy",
                args.opponent_policy,
            ]
        )
    if args.render:
        command.append("--render")
    return command


def run_and_capture(command, workdir):
    child_env = os.environ.copy()
    child_env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        command,
        cwd=workdir,
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    return process.wait(), "".join(lines)


def parse_single_output(output, expected_num_episodes):
    row = {}
    for line in output.splitlines():
        for key, pattern in SINGLE_PATTERNS.items():
            match = pattern.match(line)
            if not match:
                continue
            if key == "agent_a_arrive_count":
                row[key] = int(match.group(1))
                if int(match.group(2)) != expected_num_episodes:
                    raise ValueError("Single-mode arrive_count episodes mismatch.")
            elif key in {
                "agent_a_avg_route_completion",
                "agent_a_route_step50",
                "agent_a_route_step100",
                "agent_a_route_step150",
            }:
                row[key] = float(match.group(1)) / 100.0
            elif key == "agent_a_first_arrive_step_mean":
                value = match.group(1)
                row[key] = "" if value == "n/a" else float(value)
            elif key in {"agent_a_win_count", "agent_a_lose_count"}:
                row[key] = int(match.group(1))
            else:
                row[key] = float(match.group(1))
    missing = [key for key in SINGLE_PATTERNS if key not in row]
    if missing:
        raise ValueError(f"Failed to parse single-mode summary fields: {missing}")
    return row


def parse_versus_output(output, expected_num_episodes, agent_dirs):
    parsed_by_slot = {}
    step_metrics_by_slot = {}
    for line in output.splitlines():
        match = VERSUS_PATTERN.match(line)
        if not match:
            step_match = VERSUS_STEP_PATTERN.match(line)
            if not step_match:
                continue
            slot = step_match.group("slot")
            metric = step_match.group("metric")
            raw_value = step_match.group("value")
            slot_metrics = step_metrics_by_slot.setdefault(slot, {})
            if metric.startswith("step") and metric.endswith("_route"):
                slot_metrics[metric] = float(raw_value) / 100.0
            elif raw_value == "n/a":
                slot_metrics[metric] = ""
            else:
                slot_metrics[metric] = float(raw_value)
            continue

        slot = match.group("slot")
        parsed_by_slot[slot] = {
            "avg_reward": float(match.group("avg_reward")),
            "avg_route_completion": float(match.group("avg_route")) / 100.0,
            "avg_speed": float(match.group("avg_speed")),
            "arrive_count": int(match.group("arrive")),
            "win_count": int(match.group("wins")),
            "lose_count": int(match.group("losses")),
        }
        if int(match.group("num_episodes")) != expected_num_episodes:
            raise ValueError("Versus-mode arrive_count episodes mismatch.")

    required_slots = [f"agent{i}" for i in range(len(agent_dirs))]
    missing = [slot for slot in required_slots if slot not in parsed_by_slot]
    if missing:
        raise ValueError(f"Failed to parse versus summary for slots: {missing}")

    row = {}
    for idx, prefix in enumerate(["agent_a", "agent_b"]):
        if idx >= len(agent_dirs):
            break
        slot = required_slots[idx]
        metrics = parsed_by_slot[slot]
        step_metrics = step_metrics_by_slot.get(slot, {})
        row[f"{prefix}_avg_reward"] = metrics["avg_reward"]
        row[f"{prefix}_avg_route_completion"] = metrics["avg_route_completion"]
        row[f"{prefix}_avg_speed"] = metrics["avg_speed"]
        row[f"{prefix}_speed_step50"] = step_metrics.get("step50_speed", "")
        row[f"{prefix}_speed_step100"] = step_metrics.get("step100_speed", "")
        row[f"{prefix}_speed_step150"] = step_metrics.get("step150_speed", "")
        row[f"{prefix}_route_step50"] = step_metrics.get("step50_route", "")
        row[f"{prefix}_route_step100"] = step_metrics.get("step100_route", "")
        row[f"{prefix}_route_step150"] = step_metrics.get("step150_route", "")
        row[f"{prefix}_first_arrive_step_mean"] = step_metrics.get(
            "first_arrive_step_mean", ""
        )
        row[f"{prefix}_arrive_count"] = metrics["arrive_count"]
        row[f"{prefix}_win_count"] = metrics["win_count"]
        row[f"{prefix}_lose_count"] = metrics["lose_count"]
    return row


def write_log(log_path, output):
    ensure_parent_dir(log_path)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(output)


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _read_csv_header(csv_path):
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        try:
            return next(reader)
        except StopIteration:
            return []


def _normalize_existing_row(row):
    normalized = {column: row.get(column, "") for column in CSV_COLUMNS}
    log_path = row.get("log_path", "")
    mode = row.get("mode", "")
    num_episodes = _safe_int(row.get("num_episodes"))

    if log_path and os.path.isfile(log_path) and mode in {"single", "versus"}:
        try:
            with open(log_path, encoding="utf-8") as f:
                output = f.read()
            if mode == "single":
                parsed = parse_single_output(output, num_episodes)
            else:
                agent_dirs = [
                    agent_dir
                    for agent_dir in [row.get("agent_a_dir", ""), row.get("agent_b_dir", "")]
                    if agent_dir
                ]
                parsed = (
                    parse_versus_output(output, num_episodes, agent_dirs)
                    if len(agent_dirs) >= 2
                    else {}
                )
            normalized.update(parsed)
        except Exception:
            pass

    return {column: normalized.get(column, "") for column in CSV_COLUMNS}


def migrate_csv_if_needed(csv_path):
    if not os.path.exists(csv_path):
        return

    existing_header = _read_csv_header(csv_path)
    if existing_header == CSV_COLUMNS:
        return

    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        migrated_rows = []
        for row in reader:
            if not row:
                continue
            values = [value for key, value in row.items() if key is not None]
            if not any(str(value).strip() for value in values):
                continue
            migrated_rows.append(_normalize_existing_row(row))

    backup_path = (
        f"{csv_path}.bak.{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    os.replace(csv_path, backup_path)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(migrated_rows)

    print(
        f"Migrated CSV schema for {csv_path}; backed up previous file to {backup_path}"
    )


def append_csv(csv_path, row):
    ensure_parent_dir(csv_path)
    migrate_csv_if_needed(csv_path)
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in CSV_COLUMNS})


def main():
    args = parse_args()
    repo_root = os.path.abspath(os.getcwd())
    run_id = make_run_id(args.mode, args.map)
    timestamp = dt.datetime.now().isoformat(timespec="seconds")
    command = build_eval_command(args)
    command_str = " ".join(shlex.quote(part) for part in command)
    log_path = os.path.abspath(os.path.join(args.log_dir, f"{run_id}.log"))

    return_code, output = run_and_capture(command, repo_root)
    write_log(log_path, output)

    if return_code != 0:
        print(f"eval_local.py exited with status {return_code}. Raw log saved to {log_path}", file=sys.stderr)
        sys.exit(return_code)

    base_row = {
        "run_id": run_id,
        "timestamp": timestamp,
        "label": args.label,
        "mode": args.mode,
        "map": args.map,
        "num_episodes": args.num_episodes,
        "num_agents": args.num_agents if args.mode == "single" else len(args.agent_dirs),
        "opponent_policy": args.opponent_policy if args.mode == "single" else "",
        "seed": args.seed,
        "agent_a_dir": args.agent_dirs[0],
        "agent_b_dir": args.agent_dirs[1] if len(args.agent_dirs) > 1 else "",
        "command": command_str,
        "log_path": log_path,
    }

    try:
        if args.mode == "single":
            parsed = parse_single_output(output, args.num_episodes)
        else:
            parsed = parse_versus_output(output, args.num_episodes, args.agent_dirs)
    except ValueError as exc:
        print(f"Failed to parse eval summary: {exc}. Raw log saved to {log_path}", file=sys.stderr)
        sys.exit(1)

    row = {**base_row, **parsed}
    append_csv(os.path.abspath(args.csv_path), row)
    print(f"Recorded summary row to {os.path.abspath(args.csv_path)}")
    print(f"Saved raw log to {log_path}")


if __name__ == "__main__":
    main()
