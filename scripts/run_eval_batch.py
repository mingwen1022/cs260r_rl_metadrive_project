#!/usr/bin/env python3
"""Run a batch of eval_local.py evaluations defined in a YAML config file.

Usage:
    python scripts/run_eval_batch.py --config configs/eval_default.yaml --agent agents/agent_000000000_20260312_144419
    python scripts/run_eval_batch.py --config configs/eval_default.yaml --agent agents/agent_000000000_20260312_144419 --label my_run
    python scripts/run_eval_batch.py --config configs/eval_default.yaml --agent agents/agent_000000000_20260312_144419 --num-episodes 20
"""

import argparse
import os
import subprocess
import sys

import yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Run a batch of eval jobs from a YAML config.")
    parser.add_argument("--config", type=str, required=True, help="Path to eval batch YAML config.")
    parser.add_argument("--agent", type=str, required=True, help="Agent directory to evaluate.")
    parser.add_argument("--baseline", type=str, default=None,
                        help="Override baseline agent for versus mode (default from YAML).")
    parser.add_argument("--num-episodes", type=int, default=None,
                        help="Override number of episodes per job (default from YAML).")
    parser.add_argument("--label", type=str, default=None,
                        help="Label prefix for CSV rows (default: agent dir basename).")
    parser.add_argument("--csv-path", type=str, default=None, help="Override CSV output path.")
    parser.add_argument("--log-dir", type=str, default=None, help="Override log directory.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    defaults = config.get("defaults", {})
    jobs = config.get("jobs", [])

    if not jobs:
        print("No jobs defined in config.", file=sys.stderr)
        sys.exit(1)

    agent_dir = args.agent
    agent_name = os.path.basename(os.path.normpath(agent_dir))
    baseline = args.baseline or defaults.get("baseline", "agents/baseline_agent")
    num_episodes = args.num_episodes or defaults.get("num_episodes", 50)
    csv_path = args.csv_path or defaults.get("csv_path", "output/eval/mlp_result.csv")
    log_dir = args.log_dir or defaults.get("log_dir", "output/eval/logs")
    seed = args.seed if args.seed is not None else defaults.get("seed", 0)
    label_prefix = args.label or agent_name

    total = len(jobs)
    failed = 0

    for idx, job in enumerate(jobs, 1):
        mode = job["mode"]
        map_name = job["map"]
        job_label = f"{label_prefix}_{job.get('label', f'{mode}_{map_name}')}"

        cmd = [
            sys.executable, "scripts/run_eval_and_record.py",
            "--mode", mode,
            "--map", map_name,
            "--num-episodes", str(job.get("num_episodes", num_episodes)),
            "--seed", str(seed),
            "--csv-path", csv_path,
            "--log-dir", log_dir,
            "--label", job_label,
        ]

        if mode == "single":
            cmd.extend([
                "--agent-dirs", agent_dir,
                "--opponent-policy", job.get("opponent_policy", defaults.get("opponent_policy", "still")),
                "--num-agents", str(job.get("num_agents", defaults.get("num_agents", 2))),
            ])
        elif mode == "versus":
            job_baseline = job.get("baseline", baseline)
            cmd.extend(["--agent-dirs", agent_dir, job_baseline])

        print(f"\n{'='*60}")
        print(f"[{idx}/{total}] {job_label}")
        print(f"  mode={mode}  map={map_name}  episodes={job.get('num_episodes', num_episodes)}")
        print(f"{'='*60}")

        result = subprocess.run(cmd, cwd=os.path.abspath(os.path.dirname(os.path.dirname(__file__))))
        if result.returncode != 0:
            print(f"  FAILED (exit code {result.returncode})", file=sys.stderr)
            failed += 1

    print(f"\n{'='*60}")
    print(f"Batch complete: {total - failed}/{total} succeeded")
    if failed:
        print(f"  {failed} job(s) failed")
    print(f"Results in: {os.path.abspath(csv_path)}")
    print(f"{'='*60}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
