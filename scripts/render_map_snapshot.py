"""Render a static top-down snapshot for a racing map."""

import argparse
import os
import sys

import cv2
import numpy as np
from metadrive.envs.marl_envs.marl_racing_env import MultiAgentRacingEnv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from racing_maps import RACING_MAPS, set_racing_map


def _compute_bev_size(env):
    bbox = env.current_map.road_network.get_bounding_box()
    x_ext = bbox[1] - bbox[0]
    y_ext = bbox[3] - bbox[2]
    film_px = int(np.ceil(1.15 * max(x_ext, y_ext))) + 10
    return (film_px, film_px)


def _make_env(seed):
    return MultiAgentRacingEnv(
        {
            "num_agents": 1,
            "use_render": False,
            "crash_done": False,
            "crash_vehicle_done": False,
            "crash_vehicle_penalty": 0.0,
            "crash_sidewalk_penalty": 25.0,
            "idle_penalty": 2.0,
            "out_of_road_done": True,
            "allow_respawn": False,
            "horizon": 3000,
            "start_seed": seed,
            "map_config": {
                "lane_num": 2,
                "exit_length": 20,
                "bottle_lane_num": 4,
                "neck_lane_num": 1,
                "neck_length": 20,
            },
        }
    )


def main():
    parser = argparse.ArgumentParser(description="Render top-down snapshot for a map.")
    parser.add_argument(
        "--map",
        type=str,
        default="circuit",
        choices=list(RACING_MAPS.keys()),
        help="Map name",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output image path. Default: output/analysis/maps/<map>.png",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--size",
        type=int,
        default=900,
        help="Output square image size in pixels.",
    )
    args = parser.parse_args()

    if args.output is None:
        out_path = os.path.join("output", "analysis", "maps", f"{args.map}.png")
    else:
        out_path = args.output
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    restore = set_racing_map(args.map)
    env = _make_env(seed=args.seed)
    try:
        env.reset()
        bev_size = _compute_bev_size(env)
        frame = env.render(
            mode="topdown",
            film_size=bev_size,
            screen_size=bev_size,
            scaling=1,
            target_agent_heading_up=False,
            center_on_map=True,
            window=False,
        )
        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (args.size, args.size), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(out_path, bgr):
            raise RuntimeError(f"Failed to save image: {out_path}")
        print(os.path.abspath(out_path))
    finally:
        env.close()
        restore()


if __name__ == "__main__":
    main()
