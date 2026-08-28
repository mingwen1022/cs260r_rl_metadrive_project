# Why The Agent Became Too Conservative

This project ended with an agent that was usually stable, often finished the route, and handled the single-agent task reliably. It did not end with a truly fast racing policy.

The main reason was not a missing architecture trick. It was my optimization target.

## What I Optimized Well

- I reduced obvious crashes and unstable behavior.
- I improved route completion and arrival consistency.
- I removed several silent reward bugs and made the policy much easier to train.
- I built a training pipeline that was easier to inspect and debug than my earlier experiments.

Those were real improvements. They made the project tractable.

## Where The Approach Went Wrong

The reward design and curriculum leaned too far toward safety:

- Penalty blocking made unsafe behavior clearly unprofitable, which was good for stability.
- Near-wall and turn-speed shaping discouraged reckless driving, which was also good early on.
- But those same design choices pushed the policy toward a conservative local optimum where preserving control mattered more than carrying speed.

In practice, the agent learned habits such as:

- braking too early before difficult sections,
- giving up corner-exit speed,
- avoiding borderline but race-winning lines,
- preferring "finish cleanly" over "finish first."

That bias is visible in the later evaluations. Route completion stays relatively high, but pace and overtaking aggression lag behind what a stronger racing policy would need.

## Why Later Fine-Tuning Did Not Fully Fix It

By the time I introduced stronger speed and competitive objectives, the policy already had a stable but cautious behavior pattern. Later phases improved speed somewhat, but they were working against habits created by earlier training.

This is the key RL lesson from the project: once a policy settles into a safe local optimum, fixing the reward is not always enough. The early objective design shapes what later optimization can realistically recover.

## What I Would Change Next

If I continued this project, I would keep the same debugging discipline but change the late-stage optimization target:

- relax safety penalties more aggressively after the agent becomes reliable,
- reward corner-exit pace more directly,
- introduce stronger competitive objectives earlier,
- train against faster and cleaner opponents instead of overly noisy baselines,
- separate "stability curriculum" and "race pace curriculum" more explicitly.

The public version of this repo is therefore best read as a record of a useful tradeoff: I learned how to make the agent finish reliably, but I also learned how easy it is to over-regularize a racing policy until it stops being truly competitive.
