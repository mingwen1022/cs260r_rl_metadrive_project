"""Per-step evaluation trace for diagnosing agent behavior on a circuit map.

Outputs a CSV with one row per step per episode, including speed, throttle,
steering, route completion, rewards, and lidar-derived distances.
"""

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metadrive.envs.marl_envs.marl_racing_env import MultiAgentRacingEnv

from agent_loader import load_policy
from env import OPPONENT_POLICIES
from racing_maps import set_racing_map


def make_eval_env(num_agents, map_name, seed):
    set_racing_map(map_name)
    return MultiAgentRacingEnv(
        {
            "num_agents": num_agents,
            "use_render": False,
            "crash_done": False,
            "crash_vehicle_done": False,
            "crash_vehicle_penalty": 0.0,
            "crash_sidewalk_penalty": 25.0,
            "speed_reward": 0.2,
            "success_reward": 15.0,
            "idle_penalty": 2.0,
            "out_of_road_done": True,
            "allow_respawn": False,
            "horizon": 3000,
            "start_seed": seed,
            "map_config": {
                "lane_num": max(2, num_agents),
                "exit_length": 20,
                "bottle_lane_num": max(4, num_agents),
                "neck_lane_num": 1,
                "neck_length": 20,
            },
        }
    )


def get_side_detector_config(env, ego_id):
    vehicle = env.agents[ego_id]
    vc = vehicle.config
    sd_config = vc.get("side_detector", {})
    num_lasers = int(sd_config.get("num_lasers", 0))
    distance = float(sd_config.get("distance", 50.0))
    return num_lasers, distance


def get_lidar_config(env, ego_id):
    vehicle = env.agents[ego_id]
    vc = vehicle.config
    lidar_config = vc.get("lidar", {})
    num_lasers = int(lidar_config.get("num_lasers", 72))
    distance = float(lidar_config.get("distance", 50.0))
    return num_lasers, distance


def compute_angles(num_lasers, phase_offset_deg=0.0):
    if num_lasers <= 0:
        return np.array([])
    angles = np.arange(num_lasers, dtype=np.float32) * (360.0 / num_lasers) + phase_offset_deg
    return ((angles + 180.0) % 360.0) - 180.0


def sector_min_distance(values, angles, angle_min, angle_max, max_dist):
    mask = (np.abs(angles) >= angle_min) & (np.abs(angles) <= angle_max)
    if not np.any(mask):
        return max_dist
    return float(np.min(np.clip(values[mask], 0, 1))) * max_dist


def run_trace(agent_dir, opponent_policy_name, num_episodes, num_agents, map_name, seed, out_csv):
    policy = load_policy(agent_dir)
    opp_fn = OPPONENT_POLICIES[opponent_policy_name]
    env = make_eval_env(num_agents, map_name, seed)
    ego_id = "agent0"

    obs_dict, _ = env.reset()
    sd_num, sd_dist = get_side_detector_config(env, ego_id)
    lidar_num, lidar_dist = get_lidar_config(env, ego_id)
    sd_angles = compute_angles(sd_num, phase_offset_deg=90.0)
    lidar_angles = compute_angles(lidar_num, phase_offset_deg=0.0)

    fieldnames = [
        "episode", "step", "speed_km_h", "steer", "throttle",
        "route_completion", "route_delta", "reward",
        "crash_sidewalk", "out_of_road", "arrive_dest",
        "front_wall_0_20_m", "side_80_100_m", "front_lidar_12_m",
        "near_wall_0_55_m",
    ]

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for ep in range(num_episodes):
            obs_dict, _ = env.reset()
            if hasattr(policy, "reset"):
                policy.reset()
            opponent_obs = {k: v for k, v in obs_dict.items() if k != ego_id}
            ego_done = False
            prev_route = 0.0
            step = 0

            while not ego_done:
                ego_obs = obs_dict.get(ego_id, np.zeros(env.observation_space[ego_id].shape))
                action = policy(ego_obs)
                action = np.clip(np.asarray(action, dtype=np.float32), -1, 1)

                actions = {}
                for aid in list(env.agents.keys()):
                    if aid == ego_id:
                        actions[aid] = action
                    else:
                        opp_obs = opponent_obs.get(aid, np.zeros(env.observation_space[aid].shape))
                        actions[aid] = opp_fn(opp_obs, aid)

                obs_dict, rewards, terms, truncs, infos = env.step(actions)
                opponent_obs = {k: v for k, v in obs_dict.items() if k != ego_id}
                step += 1

                ego_info = infos.get(ego_id, {})
                speed = float(ego_info.get("speed_km_h", 0.0))
                steer = float(action[0])
                throttle = float(action[1]) if action.shape[0] > 1 else 0.0

                route = 0.0
                if ego_id in env.agents:
                    try:
                        route = float(env.agents[ego_id].navigation.route_completion)
                    except Exception:
                        pass
                route_delta = route - prev_route

                ego_obs_now = obs_dict.get(ego_id, ego_obs)
                sd_values = np.asarray(ego_obs_now[:sd_num], dtype=np.float32) if sd_num > 0 else np.array([])
                lidar_values = np.asarray(ego_obs_now[-lidar_num:], dtype=np.float32) if lidar_num > 0 else np.array([])

                front_wall = sector_min_distance(sd_values, sd_angles, 0, 20, sd_dist) if sd_num > 0 else -1
                side_clear = sector_min_distance(sd_values, sd_angles, 80, 100, sd_dist) if sd_num > 0 else -1
                front_lidar = sector_min_distance(lidar_values, lidar_angles, 0, 12, lidar_dist) if lidar_num > 0 else -1
                near_wall = sector_min_distance(sd_values, sd_angles, 0, 55, sd_dist) if sd_num > 0 else -1

                writer.writerow({
                    "episode": ep,
                    "step": step,
                    "speed_km_h": f"{speed:.2f}",
                    "steer": f"{steer:.4f}",
                    "throttle": f"{throttle:.4f}",
                    "route_completion": f"{route:.6f}",
                    "route_delta": f"{route_delta:.6f}",
                    "reward": f"{float(rewards.get(ego_id, 0)):.4f}",
                    "crash_sidewalk": ego_info.get("crash_sidewalk", False),
                    "out_of_road": ego_info.get("out_of_road", False),
                    "arrive_dest": ego_info.get("arrive_dest", False),
                    "front_wall_0_20_m": f"{front_wall:.2f}",
                    "side_80_100_m": f"{side_clear:.2f}",
                    "front_lidar_12_m": f"{front_lidar:.2f}",
                    "near_wall_0_55_m": f"{near_wall:.2f}",
                })

                prev_route = route
                ego_done = terms.get(ego_id, terms.get("__all__", False)) or truncs.get(
                    ego_id, truncs.get("__all__", False)
                )

            print(f"  Ep {ep}: steps={step}, route={prev_route:.2%}, speed_last={speed:.1f}")

    env.close()
    print(f"\nTrace saved to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-dir", required=True)
    parser.add_argument("--opponent-policy", default="still")
    parser.add_argument("--num-episodes", type=int, default=5)
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument("--map", default="circuit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-csv", default="output/eval/step_trace.csv")
    args = parser.parse_args()
    run_trace(args.agent_dir, args.opponent_policy, args.num_episodes, args.num_agents, args.map, args.seed, args.out_csv)
