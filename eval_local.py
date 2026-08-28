"""
Local evaluation for multi-agent racing. Supports loading multiple agents
and racing them against each other.

Usage:
    # Test single agent vs opponents
    python eval_local.py --agent-dirs agents/example_agent

    # Race two agents against each other
    python eval_local.py --agent-dirs agents/agent_A agents/agent_B --mode versus

    # Visualize on a specific map
    python eval_local.py --agent-dirs agents/example_agent --render --map hairpin
"""

import argparse
import os

import numpy as np
from metadrive.envs.marl_envs.marl_racing_env import MultiAgentRacingEnv

from agent_loader import load_policy
from env import OPPONENT_POLICIES
from racing_maps import RACING_MAPS, set_racing_map

MILESTONE_STEPS = (50, 100, 150)


def _compute_bev_size(env):
    """Compute BEV film size from the map bounding box."""
    bbox = env.current_map.road_network.get_bounding_box()
    x_ext = bbox[1] - bbox[0]
    y_ext = bbox[3] - bbox[2]
    film_px = int(np.ceil(1.15 * max(x_ext, y_ext))) + 10
    return (film_px, film_px)


def _render_bev(env, bev_size, display_size=(600, 600)):
    """Render a BEV topdown frame and show it in a cv2 window."""
    import cv2
    try:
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
        bgr = cv2.resize(bgr, display_size)
        cv2.imshow("BEV", bgr)
        cv2.waitKey(1)
    except Exception:
        pass


def _make_eval_env(num_agents, render, seed):
    return MultiAgentRacingEnv(
        {
            "num_agents": num_agents,
            "use_render": render,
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
                "lane_num": max(2, num_agents),
                "exit_length": 20,
                "bottle_lane_num": max(4, num_agents),
                "neck_lane_num": 1,
                "neck_length": 20,
            },
        }
    )


def _empty_agent_stats():
    return {
        "rewards": [],
        "route_completions": [],
        "speeds": [],
        "win_count": 0,
        "lose_count": 0,
        "arrive_count": 0,
        "speed_by_step": {step: [] for step in MILESTONE_STEPS},
        "route_by_step": {step: [] for step in MILESTONE_STEPS},
        "first_arrive_steps": [],
    }


def _mean_or_none(values):
    return float(np.mean(values)) if values else None


def _record_missing_milestones(ep_speed_marks, ep_route_marks, last_speed, last_route):
    for step in MILESTONE_STEPS:
        ep_speed_marks.setdefault(step, float(last_speed))
        ep_route_marks.setdefault(step, float(last_route))


def _finalize_agent_stats(stats):
    return {
        "avg_reward": float(np.mean(stats["rewards"])) if stats["rewards"] else 0.0,
        "avg_route_completion": (
            float(np.mean(stats["route_completions"])) if stats["route_completions"] else 0.0
        ),
        "avg_speed": float(np.mean(stats["speeds"])) if stats["speeds"] else 0.0,
        "win_count": stats["win_count"],
        "lose_count": stats["lose_count"],
        "arrive_count": stats["arrive_count"],
        "speed_step50": _mean_or_none(stats["speed_by_step"][50]),
        "speed_step100": _mean_or_none(stats["speed_by_step"][100]),
        "speed_step150": _mean_or_none(stats["speed_by_step"][150]),
        "route_step50": _mean_or_none(stats["route_by_step"][50]),
        "route_step100": _mean_or_none(stats["route_by_step"][100]),
        "route_step150": _mean_or_none(stats["route_by_step"][150]),
        "first_arrive_step_mean": _mean_or_none(stats["first_arrive_steps"]),
        "details": {
            "rewards": [float(x) for x in stats["rewards"]],
            "route_completions": [float(x) for x in stats["route_completions"]],
            "speeds": [float(x) for x in stats["speeds"]],
            "arrive_count": stats["arrive_count"],
        },
    }


def _print_single_summary(summary, num_episodes):
    print(f"\n--- Results ({num_episodes} episodes) ---")
    print(f"  avg_reward:           {summary['avg_reward']:.2f}")
    print(f"  avg_route_completion: {summary['avg_route_completion']:.2%}")
    print(f"  avg_speed:            {summary['avg_speed']:.1f} km/h")
    print(f"  arrive_count:         {summary['arrive_count']}/{num_episodes}")
    print(f"  win_count:            {summary['win_count']}")
    print(f"  lose_count:           {summary['lose_count']}")
    print(f"  step50_speed:         {summary['speed_step50']:.1f} km/h")
    print(f"  step100_speed:        {summary['speed_step100']:.1f} km/h")
    print(f"  step150_speed:        {summary['speed_step150']:.1f} km/h")
    print(f"  step50_route:         {summary['route_step50']:.2%}")
    print(f"  step100_route:        {summary['route_step100']:.2%}")
    print(f"  step150_route:        {summary['route_step150']:.2%}")
    if summary["first_arrive_step_mean"] is None:
        print("  first_arrive_step_mean: n/a")
    else:
        print(f"  first_arrive_step_mean: {summary['first_arrive_step_mean']:.1f}")


def _print_versus_step_metrics(agent_ids, slot_summaries):
    for aid in agent_ids:
        summary = slot_summaries[aid]
        print(f"  {aid}_step50_speed: {summary['speed_step50']:.1f} km/h")
        print(f"  {aid}_step100_speed: {summary['speed_step100']:.1f} km/h")
        print(f"  {aid}_step150_speed: {summary['speed_step150']:.1f} km/h")
        print(f"  {aid}_step50_route: {summary['route_step50']:.2%}")
        print(f"  {aid}_step100_route: {summary['route_step100']:.2%}")
        print(f"  {aid}_step150_route: {summary['route_step150']:.2%}")
        if summary["first_arrive_step_mean"] is None:
            print(f"  {aid}_first_arrive_step_mean: n/a")
        else:
            print(
                f"  {aid}_first_arrive_step_mean: "
                f"{summary['first_arrive_step_mean']:.1f}"
            )


def evaluate_single_policy(
    policy,
    opponent_policy,
    num_episodes=5,
    num_agents=4,
    render=False,
    seed=0,
):
    """Evaluate one policy against a built-in opponent callable."""
    env = _make_eval_env(num_agents, render, seed)
    ego_id = "agent0"
    results = _empty_agent_stats()
    bev_size = None

    for ep in range(num_episodes):
        obs_dict, _ = env.reset()
        if render and bev_size is None:
            bev_size = _compute_bev_size(env)
        if hasattr(policy, "reset"):
            policy.reset()
        ep_speeds = []
        ep_episode_reward = 0.0
        ep_route_completion = 0.0
        ep_arrive = False
        ep_arrive_step = None
        ep_speed_marks = {}
        ep_route_marks = {}
        last_speed = 0.0
        last_route = 0.0
        steps = 0
        opponent_obs = {k: v for k, v in obs_dict.items() if k != ego_id}
        ego_done = False

        while not ego_done:
            actions = {}
            for aid in list(env.agents.keys()):
                if aid == ego_id:
                    actions[aid] = policy(obs_dict[ego_id])
                else:
                    opp_obs = opponent_obs.get(
                        aid, np.zeros(env.observation_space[aid].shape)
                    )
                    actions[aid] = opponent_policy(opp_obs, aid)

            obs_dict, rewards, terms, truncs, infos = env.step(actions)
            if render:
                _render_bev(env, bev_size)
            opponent_obs = {k: v for k, v in obs_dict.items() if k != ego_id}
            steps += 1

            ego_info = infos.get(ego_id, {})
            last_speed = float(ego_info.get("speed_km_h", 0.0))
            ep_speeds.append(last_speed)
            ep_episode_reward = ego_info.get("episode_reward", ep_episode_reward)
            if ego_info.get("arrive_dest", False) and not ep_arrive:
                ep_arrive = True
                ep_arrive_step = steps

            if ego_id in env.agents:
                try:
                    ep_route_completion = env.agents[ego_id].navigation.route_completion
                except Exception:
                    pass
            last_route = float(ep_route_completion)

            if steps in MILESTONE_STEPS and steps not in ep_speed_marks:
                ep_speed_marks[steps] = last_speed
                ep_route_marks[steps] = last_route

            ego_done = terms.get(ego_id, terms.get("__all__", False)) or truncs.get(
                ego_id, truncs.get("__all__", False)
            )

        _record_missing_milestones(ep_speed_marks, ep_route_marks, last_speed, last_route)

        avg_speed = float(np.mean(ep_speeds)) if ep_speeds else 0.0
        results["rewards"].append(ep_episode_reward)
        results["route_completions"].append(last_route)
        results["speeds"].append(avg_speed)
        for step in MILESTONE_STEPS:
            results["speed_by_step"][step].append(ep_speed_marks[step])
            results["route_by_step"][step].append(ep_route_marks[step])
        if ep_arrive:
            results["arrive_count"] += 1
            results["win_count"] += 1
            results["first_arrive_steps"].append(ep_arrive_step)
        else:
            results["lose_count"] += 1

        print(
            f"  Ep {ep}: reward={ep_episode_reward:.2f}, "
            f"route={last_route:.2%}, "
            f"speed={avg_speed:.1f} km/h, "
            f"arrive={ep_arrive}"
        )

    env.close()
    if render:
        import cv2

        cv2.destroyAllWindows()

    summary = _finalize_agent_stats(results)
    summary["rank"] = 1
    _print_single_summary(summary, num_episodes)
    return summary


def evaluate_single(
    agent_dir,
    num_episodes=5,
    num_agents=4,
    opponent_policy="aggressive",
    render=False,
    seed=0,
):
    """Evaluate one agent directory against built-in opponents."""
    policy = load_policy(agent_dir)
    opp_fn = OPPONENT_POLICIES[opponent_policy]
    return evaluate_single_policy(policy, opp_fn, num_episodes, num_agents, render, seed)


def evaluate_versus_policies(policy_map, policy_labels, num_episodes=5, render=False, seed=0):
    """Race multiple policies against each other."""
    agent_ids = list(policy_map.keys())
    num_agents = len(agent_ids)
    env = _make_eval_env(num_agents, render, seed)
    results = {aid: _empty_agent_stats() for aid in agent_ids}
    bev_size = None

    for ep in range(num_episodes):
        obs_dict, _ = env.reset()
        if render and bev_size is None:
            bev_size = _compute_bev_size(env)
        for policy in policy_map.values():
            if hasattr(policy, "reset"):
                policy.reset()

        ep_speeds = {aid: [] for aid in agent_ids}
        ep_episode_rewards = {aid: 0.0 for aid in agent_ids}
        ep_route_completions = {aid: 0.0 for aid in agent_ids}
        ep_arrive = {aid: False for aid in agent_ids}
        ep_arrive_step = {aid: None for aid in agent_ids}
        ep_speed_marks = {aid: {} for aid in agent_ids}
        ep_route_marks = {aid: {} for aid in agent_ids}
        last_speed = {aid: 0.0 for aid in agent_ids}
        last_route = {aid: 0.0 for aid in agent_ids}
        step = 0
        done_all = False

        while not done_all:
            actions = {}
            for aid in list(env.agents.keys()):
                if aid in policy_map and aid in obs_dict:
                    actions[aid] = policy_map[aid](obs_dict[aid])
                else:
                    actions[aid] = np.array([0.0, 0.0], dtype=np.float32)

            obs_dict, rewards, terms, truncs, infos = env.step(actions)
            if render:
                _render_bev(env, bev_size)
            step += 1

            for aid in agent_ids:
                if aid in infos:
                    info = infos[aid]
                    last_speed[aid] = float(info.get("speed_km_h", 0.0))
                    ep_speeds[aid].append(last_speed[aid])
                    ep_episode_rewards[aid] = info.get(
                        "episode_reward", ep_episode_rewards[aid]
                    )
                    if info.get("arrive_dest", False) and not ep_arrive[aid]:
                        ep_arrive[aid] = True
                        ep_arrive_step[aid] = step

            for aid in agent_ids:
                if aid in env.agents:
                    try:
                        ep_route_completions[aid] = env.agents[aid].navigation.route_completion
                    except Exception:
                        pass
                last_route[aid] = float(ep_route_completions[aid])
                if step in MILESTONE_STEPS and step not in ep_speed_marks[aid]:
                    ep_speed_marks[aid][step] = last_speed[aid]
                    ep_route_marks[aid][step] = last_route[aid]

            done_all = terms.get("__all__", False) or truncs.get("__all__", False)

        arrived_slots = [aid for aid in agent_ids if ep_arrive[aid]]
        if arrived_slots:
            min_step = min(ep_arrive_step[aid] for aid in arrived_slots)
            winners = [aid for aid in arrived_slots if ep_arrive_step[aid] == min_step]
            losers = [aid for aid in agent_ids if aid not in winners]
            for aid in winners:
                results[aid]["win_count"] += 1
            for aid in losers:
                results[aid]["lose_count"] += 1
        else:
            winners = []
            for aid in agent_ids:
                results[aid]["lose_count"] += 1

        for aid in agent_ids:
            _record_missing_milestones(
                ep_speed_marks[aid], ep_route_marks[aid], last_speed[aid], last_route[aid]
            )
            avg_speed = float(np.mean(ep_speeds[aid])) if ep_speeds[aid] else 0.0
            results[aid]["rewards"].append(ep_episode_rewards[aid])
            results[aid]["route_completions"].append(last_route[aid])
            results[aid]["speeds"].append(avg_speed)
            for milestone in MILESTONE_STEPS:
                results[aid]["speed_by_step"][milestone].append(ep_speed_marks[aid][milestone])
                results[aid]["route_by_step"][milestone].append(ep_route_marks[aid][milestone])
            if ep_arrive[aid]:
                results[aid]["arrive_count"] += 1
                results[aid]["first_arrive_steps"].append(ep_arrive_step[aid])

        status_parts = []
        for aid in agent_ids:
            status = (
                f"{aid}: route={last_route[aid]:.2%}, "
                f"speed={results[aid]['speeds'][-1]:.1f} km/h"
            )
            if ep_arrive[aid]:
                status += f" (arrived@step {ep_arrive_step[aid]})"
            status_parts.append(status)
        winner_str = ", ".join(winners) if winners else "none"
        print(f"  Ep {ep}: winner={winner_str} | " + " | ".join(status_parts))

    env.close()
    if render:
        import cv2

        cv2.destroyAllWindows()

    slot_summaries = {aid: _finalize_agent_stats(results[aid]) for aid in agent_ids}
    ranked = sorted(
        agent_ids,
        key=lambda aid: (slot_summaries[aid]["win_count"], slot_summaries[aid]["avg_reward"]),
        reverse=True,
    )

    print(f"\n--- Race Results ({num_episodes} episodes) ---")
    formatted = []
    for rank_idx, aid in enumerate(ranked):
        summary = slot_summaries[aid]
        print(
            f"  #{rank_idx+1} {aid} ({policy_labels[aid]}): "
            f"wins={summary['win_count']}, losses={summary['lose_count']}, "
            f"avg_reward={summary['avg_reward']:.2f}, "
            f"avg_route={summary['avg_route_completion']:.2%}, "
            f"avg_speed={summary['avg_speed']:.1f} km/h, "
            f"arrive={summary['arrive_count']}/{num_episodes}"
        )
        formatted.append(
            {
                "agent_dir": policy_labels[aid],
                "agent_slot": aid,
                "rank": rank_idx + 1,
                **summary,
            }
        )

    _print_versus_step_metrics(agent_ids, slot_summaries)
    return formatted


def evaluate_versus(agent_dirs, num_episodes=5, render=False, seed=0):
    """Race multiple agent directories against each other."""
    policy_map = {}
    policy_labels = {}
    for idx, agent_dir in enumerate(agent_dirs):
        aid = f"agent{idx}"
        policy_map[aid] = load_policy(agent_dir)
        policy_labels[aid] = os.path.basename(agent_dir)
        print(f"  {aid} <- {agent_dir}")
    return evaluate_versus_policies(policy_map, policy_labels, num_episodes, render, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-dirs", type=str, nargs="+", required=True)
    parser.add_argument("--mode", type=str, default="single",
                        choices=["single", "versus"])
    parser.add_argument("--num-episodes", type=int, default=5)
    parser.add_argument("--num-agents", type=int, default=2,
                        help="Total agents (only for single mode)")
    parser.add_argument("--opponent-policy", type=str, default="aggressive")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--map", type=str, default="circuit",
                        choices=list(RACING_MAPS.keys()),
                        help="Racing map variant")
    args = parser.parse_args()

    restore = set_racing_map(args.map)
    try:
        if args.mode == "versus":
            if len(args.agent_dirs) < 2:
                print("Versus mode requires at least 2 agent directories")
                return
            print(f"Racing {len(args.agent_dirs)} agents on '{args.map}':")
            evaluate_versus(args.agent_dirs, args.num_episodes, args.render, args.seed)
        else:
            agent_dir = args.agent_dirs[0]
            print(f"Evaluating {agent_dir} vs {args.opponent_policy} on '{args.map}':")
            evaluate_single(agent_dir, args.num_episodes, args.num_agents,
                             args.opponent_policy, args.render, args.seed)
    finally:
        restore()


if __name__ == "__main__":
    main()
