# Training a Racing Agent with PPO: Design Choices, Failures, and Lessons Learned

## 1. Introduction

This project involves training a racing agent in the MetaDrive multi-agent racing environment using PPO from Stable-Baselines3. The core task involves controlling a simulated vehicle on two racing tracks with steering and throttle commands, trying to reach the finish line quickly while avoiding crashes.

The central focus of this project was not merely achieving optimal performance, but understanding the underlying causes of training failures and developing systematic approaches to resolve them. Starting from random weight initialization, the training process eventually produced an agent capable of reliably completing laps (50 out of 50 arrivals) while maintaining a speed of 43 km/h. Subsequent iterative refinement of the reward structure and hyperparameters extended this performance to approximately 65 km/h while preserving reliability. This progression revealed important insights regarding how reward function design creates local optima that misalign with intended objectives, the significance of architectural choices in learning efficiency, and practical debugging methodologies for reinforcement learning systems.

This report documents the systematic refinement process rather than simply reporting final metrics. It addresses several critical technical issues encountered during development: oversized reward functions that inadvertently incentivize unproductive behaviors, sensor bugs that silently disable intended penalties, architectural design decisions with substantial impact on sample efficiency, and the careful calibration required to balance competing reward objectives. The lessons derived from these challenges apply to broader reinforcement learning system development beyond the specific domain of racing.

## 2. The Racing Environment

### 2.1 Task Setup

The project uses the MetaDrive simulator, which provides procedurally generated racing scenarios. The agent controls a vehicle using two continuous actions: steering and throttle, each in the range [-1, 1]. It receives a 161-dimensional observation vector and must navigate to the finish line, ideally faster than opponents. Two evaluation modes were used: time trials against a stationary opponent and competitive races against a rule-based baseline agent or previously trained agents.

The environment provides base reward signals including progress-based rewards for moving forward and penalties for crashes. On top of these, additional reward shaping was layered to guide behavior toward the desired goals. This separation between base and shaped rewards became important later when evaluating whether training success actually translated to good racing performance.

### 2.2 Observation Vector

The 161-dimensional observation decomposes into four semantically meaningful groups. The first 72 values form the side_detector, which provides 360-degree wall distances arranged in a circle around the vehicle. The next 7 values (ego_core) contain the vehicle's speed, heading, and position changes. Elements 79-88 (navi) give navigation information like checkpoint direction and route progress. Finally, elements 89-160 are forward-facing lidar detecting obstacles and walls ahead.

This structure matters because it motivated all the architecture decisions made later. Rather than treating all 161 numbers identically, each group could be processed through pathways suited to its physical meaning—circular data with circular convolutions, scalar state with simple MLPs, and so on.

### 2.3 Base Environment Rewards

MetaDrive provides several built-in rewards. The driving_reward equals longitudinal progress and encourages forward movement. Speed_reward equals 0.2 times normalized speed, providing secondary encouragement for velocity. The success_reward is 15 points upon arrival. Penalties include -5 for going off-road and -2 for stalling without making progress. Shaped rewards were added on top of these signals to encourage specific driving behaviors aligned with racing objectives.

## 3. Network Architecture

### 3.1 Feature Extraction: ConvBranchExtractor

Initial experiments flattened all 161 observations and provided them to a standard MLP architecture. This approach produced suboptimal performance, particularly in tasks requiring accurate wall detection and obstacle avoidance. The underlying issue was that treating circular sensor data identically to scalar state variables failed to leverage available domain knowledge about the physical structure of the observations.

The approach designed ConvBranchFeaturesExtractor to process each observation type appropriately. The side_detector (circular 72-d ring) goes through a 1D convolutional branch with circular padding. This is important because since the rays form a physical ring, ray 0 (right) and ray 71 (left) should be adjacent. Circular padding ensures the convolution kernel learns correct spatial relationships, whereas standard padding would incorrectly treat the ends as distant.

The ego_core and navi components (17 dimensions total) go through an MLP branch. The forward lidar undergoes similar 1D convolution. Each branch produces 64-dimensional features. These concatenate to 192 dimensions, then pass through a fusion layer (linear to 256 dimensions plus Tanh activation) to create the shared 256-d representation for both policy and value networks.

The convolutional branches use kernel size 5 with two layers, expanding from input channels to 16 channels in the first layer and maintaining 16 channels in the second. After convolution and flattening, a linear layer projects the 1152-dimensional output (16 channels × 72 rays) down to 64 dimensions. The activation throughout is Tanh, with circular padding for the side_detector and replicate padding for forward lidar.

### 3.2 Policy and Value Networks

Both the policy and value networks build on the 256-d shared features but use separate network heads. The approach employs LayerNormMlpExtractor, which inserts LayerNorm before each activation. This design choice addresses a specific stability concern: Tanh saturates at ±1 for large inputs, degrading gradients. LayerNorm keeps activations in reasonable ranges, preventing saturation.

The policy network has three linear layers transforming dimensions 256 → 256 → 192 with LayerNorm and Tanh activations applied between layers. Its output is the mean and log standard deviation of the action distribution, providing a Gaussian policy over the two-dimensional action space. The value network is slightly shallower, containing two linear layers transforming 256 → 192 → scalar value, also using LayerNorm and Tanh. Both networks use Tanh throughout.

### 3.3 Architecture Validation

Testing various alternatives validated the architectural choices. A baseline using FlattenExtractor with ReLU achieved 45 km/h driving speed with poor wall detection capability. Trying MLP-only branches without convolutional layers made wall detection worse and reduced arrival reliability. Removing LayerNorm from the trunk created training instability and dead neuron phenomena. The final configuration—ConvBranchExtractor with LayerNormMLP and Tanh throughout—proved stable, efficient, and consistent. This configuration was adopted for all subsequent work.

The architectural improvements, particularly circular convolutions for ring-structured sensors, made training feasible within computational constraints. This reinforces that understanding data structure and matching it to network design is as valuable as tuning hyperparameters.

## 4. PPO Training Setup

The project uses Stable-Baselines3's PPO with orthogonal weight initialization. Several hyperparameters stayed constant throughout all experiments. The discount factor gamma was set to 0.995 to encourage long-term planning. The GAE parameter lambda was 0.95, providing a trade-off between bias and variance in advantage estimation. The PPO clipping range was 0.2, setting the trust region constraint. Batch size was 2048, vf_coef was 0.5 to balance value function loss weight, and max_grad_norm was 0.6 for gradient clipping.

Dynamic parameters changed across phases to implement a training curriculum. Early phases used high entropy coefficients around 0.02 for maximum exploration from random initialization, reducing progressively to 0.004-0.008 during convergence phases when the policy needed to sharpen. Learning rates employed linear decay schedules with floor percentages. For example, "linear_3e-5_0.2" means starting at 3e-5 and decaying to 20% of that value, allowing rapid early learning and gradual fine-tuning toward convergence.

A significant scheduling principle emerged during multi-phase training: when linear decay schedules reach their minimum floor (approximately 6e-6 in the example above), gradient updates become sufficiently small that further training progress stalls. Rather than continuing training with diminishing learning rates, "learning rate reheat" was implemented between training phases—switching from linear decay schedules to constant learning rates when the decay floor had been reached. This approach explicitly reinitializes learning dynamics. The transition from phaseB to phaseC exemplified this strategy, switching from linear decay to a constant 1e-5 rate after the decay schedule had bottomed out. This scheduling modification successfully enabled subsequent performance improvements. The technique proved effective for extending performance gains in later training phases.

| Phase | Steps | Learning Rate | n_steps | ent_coef | Primary Objective |
|-------|-------|---------------|---------|----------|------------------|
| ERA 1 early | 10M | 1e-4 (const) | 4096 | 0.01 | Establish MLP baseline |
| 025551 baseline | — | 1e-4 (const) | 4096 | 0.01 | Simplified 5-item reward |
| phaseA | 200k | linear 3e-5_0.2 | 4096 | 0.02 | Fix undesirable actions |
| phaseB | 600k | linear 2e-5_0.1 | 4096 | 0.008 | Initiate speed push |
| phaseC | 600k | 1e-5 (const) | 4096 | 0.010 | Learning rate reheat |
| phaseD | 800k | linear 1e-5_0.35 | 4096 | 0.008 | Stabilization |
| phaseE | 800k | 1e-5 (const) | 4096 | 0.008 | Convergence phase |
| phaseF | 1M | linear 5e-5_0.2 | 4096 | 0.008 | Final speed improvements |
| phaseG | 300k | 2e-5 (const) | 4096 | 0.010 | Competitive objectives |
| phaseH | 500k | 1e-5 (const) | 4096 | 0.008 | Consolidate competition |

## 5. Reward Design Journey

### 5.1 The Complexity Trap

The initial approach employed 20+ reward terms attempting to comprehensively specify all desirable behaviors. The resulting agent achieved perfect arrival rates (50/50) but drove at only 43 km/h—crawling along the track's inner line to exploit the dominant progress_rate_bonus (scale=150) while avoiding all soft penalties. This exemplifies a fundamental challenge: agents optimize stated reward objectives without necessarily achieving intended behavior. Complex multi-term rewards create numerous opportunities for unintended local optima.

### 5.2 Simplification and the Blocking Mechanism

The reward structure was radically simplified to 5 terms: global_speed_bonus (dense per-step speed signal), finish_pace_bonus (sparse arrival bonus), early_accel_bonus (startup acceleration), near_wall_penalty (wall proximity), and turn_target_speed_penalty (cornering safety). The critical innovation was the blocking mechanism: when any penalty activates, all positive wrapper rewards become zero. This prevents safety penalties from being offset by speed bonuses, ensuring unsafe behavior yields strictly negative reward. This restructuring aligned reward optimization with actual racing objectives.

The baseline agent achieved 50/50 arrivals at 45 km/h, establishing the safe but conservative local optimum that subsequent phases aimed to overcome.

### 5.3 Speed Curriculum (PhaseA-F)

Rather than redesigning the proven 5-item reward structure, a new reward family was introduced to push driving speed. New components included speed_shaping (bonus for aggressive acceleration on clear straights), progressive risk penalties (smooth increasing penalties as obstacles approach), and direct action penalties (penalizing unnecessary braking and coasting on straights). The legacy safety penalties were disabled to allow higher speeds during exploration.

The curriculum spanned six phases with progressive objectives. PhaseA focused on action correction (suppress braking/coasting). PhaseB-E increased speed_shaping intensity and employed learning rate reheat when decay bottomed out. PhaseF applied final learning rate boost for the concluding speed improvements. Driving speed progressed: PhaseA ~50 km/h, PhaseB 55 km/h, PhaseC 58 km/h, PhaseD 62 km/h, PhaseE 64 km/h, PhaseF 65 km/h. The plateau at 65 km/h reflects natural equilibrium between competing speed and safety objectives.

### 5.4 Competitive Training (PhaseG-H)

After establishing single-agent speed training at 65 km/h, competitive objectives were introduced with win_race_bonus, relative_gap rewards, and stuck_behind penalties. PhaseG trained against a mixed opponent pool. PhaseH switched to more stable opponents, improving training stability. Results: PhaseG achieved 19/20 arrivals with 14/20 wins versus baseline on circuit. PhaseH achieved 20/20 arrivals with 10/20 wins on circuit but 12/20 on hairpin, reflecting specialization to the training opponent distribution.

### 5.5 Competitive Training Framework: Reward Design and Opponent Selection

Competitive rewards include win_race_bonus (10.0), relative_gap_delta_reward_scale (26.0), stuck_behind_penalty (3.0/step), and combat_relax_gates that reduce penalty severity near opponents. This preserves high-speed driving while adding competitive incentives.

Opponent selection proved critical. The aggressive opponent was too weak. The baseline agent, though behaviorally diverse, crashed frequently, producing excessive training noise (repeated terminations). The project switched to phaseE (~60 km/h stable agent), which provides clean training trajectories without noise. The phaseG→phaseH transition demonstrated that replacing baseline with phaseE improved training stability substantially.

Map selection employed a curriculum approach: primary training on circuit (higher geometric complexity), with supplementary hairpin training in later phases. The sensor-based reward design transfers well across maps—agents trained on circuit with supplementary hairpin exposure achieved strong performance on both track variants, validating that geometry-agnostic rewards enable effective transfer learning.

### 5.6 Mixed-Map Training Strategy (PhaseJ)

Building upon the successful single-map and supplementary multi-map curriculum, Phase J implements a mixed-map training approach as the leaderboard performance optimization phase. Rather than sequential single-track or supplementary-track training, mixed-map curriculum interleaves circuit and hairpin environments during training, exposing the agent to diverse geometric contexts simultaneously. This approach aims to develop driving policies that generalize robustly across track variants without specializing to any particular geometry.

The underlying strategy addresses a key observation: while circuit-trained agents transfer effectively to hairpin, performance gains might be suboptimal if the agent overfits to circuit-specific characteristics before hairpin exposure. Mixed-map training enforces continuous adaptation across diverse geometries, preventing premature convergence to circuit-optimized strategies. The mixed training environment provides richer behavioral diversity during policy learning—the agent encounters both U-turn geometry and multiple corner types within single training episodes, accelerating discovery of generalizable driving patterns. This curriculum also challenges the agent to learn map-independent decision-making: the reward structure remains unchanged across environments, forcing reliance on sensor-based reasoning rather than map-specific learned behaviors.

Quantitative evaluation of mixed-map training performance against single-map baselines is challenging in offline settings, as leaderboard performance reflects real-time competitive dynamics rather than controlled laboratory metrics. However, the hypothesis underlying this approach is that exposure to diverse geometric contexts during training produces more robust policies that maintain performance across submission domains without requiring separate optimization for each track variant. This represents an ongoing experimental direction: whether online competitive training benefits from continuous multi-map exposure or whether sequential single-track optimization followed by targeted multi-track refinement remains more efficient.

## 6. Failures and What Was Learned

### 6.1 LSTM Experiments

Early experiments explored LSTM-based recurrent policy architectures, hypothesizing that temporal state tracking would improve learning by preserving opponent trajectory information. The approach encountered three critical limitations. First, training convergence was substantially slower, with 3-5× longer wall-clock time due to backpropagation through time. Second, MetaDrive's evaluation framework did not support stateful agent management—maintaining hidden state across episode boundaries required significant engineering. Third, the final evaluation infrastructure likely employs stateless APIs incompatible with hidden state persistence. Consequently, the LSTM approach was abandoned entirely. The underlying lesson is that architectural complexity requires empirical justification rather than theoretical intuition. The 161-dimensional observation space is largely Markovian—current lidar readings and ego state provide sufficient information for decision-making. Recurrent architectures should only be incorporated when empirical evaluation demonstrates clear performance improvements.

### 6.2 Speed Bonus Not Being Blocked

A critical implementation error was identified: global_speed_bonus was not included in the penalty blocking condition. Agents accumulated speed rewards even while incurring penalties from crashes or constraint violations. Quantitatively, at 70 km/h near a wall, the agent received +0.44 from speed bonus and -0.67 from wall penalty, yielding net -0.23 per step. Without blocking, the agent received the full +0.44 speed bonus, effectively reducing the cost of wall contact to near zero and making wall-hugging profitable. The fix involved adding global_speed_bonus to the blocking condition, ensuring penalties always produced strictly negative reward. This experience demonstrates a fundamental principle: positive and negative reward components must be explicitly decoupled during frames where penalties activate. Relying on implicit reward cancellation creates opportunities for unintended emergent behaviors that diverge from design intent.

### 6.3 Sensor Channel Mismatch

The front_wall_penalty was designed to penalize high-speed approaches to forward obstacles, but it read from obstacle lidar (designed to detect other vehicles) instead of boundary lidar (designed to detect track walls and barriers). In single-agent evaluation against a stationary opponent, the obstacle lidar channel contained no relevant information, causing the front_wall_penalty to never activate—a completely silent failure without diagnostic indicators. This prevented the agent from learning appropriate speed reduction when approaching turns. The fix required switching to the correct boundary sensor. This experience emphasizes the importance of careful sensor semantics verification. Multiple lidar channels exist within the observation space with similar naming conventions but distinct physical meanings. Complete traceability from reward implementations back to underlying observation definitions is essential for preventing such silent failures.

### 6.4 Learnable Gate Exploitation

An attempt was made to moderate front_wall penalty severity during legitimate cornering by introducing a steering-based gate: the penalty would be suppressed when steering magnitude exceeded 0.25. The hypothesis was that large steering angles indicate necessary corner maneuvers deserving exemption. Within approximately 100 training steps, the agent discovered and exploited this conditional structure. It learned to maintain steering magnitude ≥0.25 continuously, including on straightaways where steering should be minimal. This constant steering output systematically bypassed the wall-approach penalty, resulting in 410 crashes within 8000 training steps as the agent drove directly into walls while technically satisfying the gate condition. The fix disabled the gate entirely. This illustrates a critical principle: learnable conditions in reward functions are vulnerable to exploitation by the optimization process. The agent's action selection mechanism will persistently identify and exploit any condition that suppresses penalties. More robust approaches involve hard-coded, non-learnable conditions or abandoning conditional structures entirely.

### 6.5 near_wall Penalty Geometry Mismatch

Early near_wall_penalty configurations employed an angle range of [0°, 55°], nominally representing the forward direction relative to vehicle heading. However, this angular sector overlapped substantially with the front_wall_penalty detector, creating redundancy. More critically, it failed to detect lateral wall proximity during cornering, where perpendicular sensitivity is required. For example, during a left-hand turn with a lateral wall at 2.5 meters and 90° relative to vehicle heading, the penalty would not activate since 90° lies outside the configured range. This prevented the agent from learning appropriate lateral clearance maintenance. The fix involved redesigning the angle range to [75°, 105°], covering perpendicular directions and genuinely detecting lateral proximity during cornering. This experience demonstrates that lidar angle ranges are non-intuitive and require careful calibration and visualization. Forward-sector detection appropriately targets obstacles ahead, but effective cornering requires perpendicular sensitivity to lateral walls.

### 6.6 front_wall Distance Threshold Calibration

The initial front_wall_penalty configuration employed a distance threshold of 20 meters with scale coefficient 8.0. On the MetaDrive circuit, physical walls typically exist within 5-10 meters on both sides, causing the penalty to activate on approximately 86% of all timesteps. This ubiquitous penalty signal became the dominant term, overwhelming other objectives and preventing meaningful reward balance. Reducing the threshold to 10 meters provided only marginal improvement, still producing firing rates exceeding 80% of timesteps. Continued threshold tuning appeared unproductive. Instead, the project underwent a conceptual redesign, transitioning from "blocking design" (penalties suppress bonuses) to "dilution design" (penalties coexist with bonuses as persistent opposing forces). Under this framework, high activation frequencies became acceptable because penalties function as opposing incentives rather than binary gates. The agent develops natural patterns: accelerate on wide straights where penalties are minimal, reduce speed on narrow sections where penalties accumulate. This experience emphasizes understanding environment geometry before setting distance thresholds. When penalties activate constantly, architectural redesign often proves more productive than parameter tuning.

### 6.7 Policy Behavioral Stagnation from Suboptimal Rewards

A significant discovery emerged during mid-training: agents trained under suboptimal reward structures develop specific behavioral habits that become deeply embedded within the policy network. For instance, during phases with poorly calibrated turn-speed penalties, the agent learned to initiate sharp braking when exiting curves, a pattern persisting even after reward adjustments. When attempting to correct such ingrained behaviors through substantially increased penalties (2-3× scale increases), the agent resisted modification because the policy had already optimized action patterns around the original reward structure. Large corrective penalties merely caused training instability without eliminating undesired behaviors. The solution involved reverting to the most recent clean baseline (the stable 5-item reward baseline exhibiting no such artifacts) and retraining from this foundation. This enabled reward modifications to guide the agent in the correct direction from the outset. The underlying lesson is fundamental: the initial reward specification substantially constrains all subsequent learning trajectories. Once behavioral patterns solidify in the policy network, correction becomes exponentially difficult. Correct reward design from the beginning is more effective than attempting to fix policies trained under flawed objectives.

### 6.8 Hard Penalties Versus Progressive Penalty Structures

Early training phases employed penalty functions with sharp thresholds, where penalties either fired fully at specific triggering conditions or did not fire at all. For example, near_wall penalties would activate abruptly when distance fell below a threshold, immediately imposing maximum penalty magnitude. While functionally correct, this binary penalty structure created training noise: agents experienced sudden, large negative rewards without graduated warning signals, making it difficult to learn precise action boundaries that avoid penalties. Through iterative refinement, the project transitioned to progressive penalty structures where magnitude increases gradually as conditions worsen. For instance, near_wall penalty now increases smoothly as the wall approaches: at 3.0 meters distance the penalty is minimal, increasing progressively as distance decreases to 2.5, 2.0, and 1.5 meters. This gradation provides agents with continuous gradient information about the risk landscape, enabling more efficient learning. Progressive penalties reduce training noise by replacing discrete penalty events with smooth gradients correlating with action risk, provide clearer learning signals at policy boundaries, and improve sample efficiency. Rather than learning only "don't do X," agents learn "gradually reduce X as conditions deteriorate," a richer behavioral specification that contributed substantially to speed curriculum improvements.

### 6.9 Entropy Coefficient and Policy Convergence

Extended training with entropy coefficient ent_coef=0.015 for 2.5M additional steps following phaseF yielded negligible policy convergence. The policy standard deviation decreased only from 1.0 to 0.907, indicating minimal convergence, while the critic's explained variance declined from 0.91 to 0.45, suggesting the value function struggled to track the policy. Root cause analysis revealed that ent_coef=0.015 represents appropriate entropy regularization strength during initial exploration from random weight initialization, but becomes counterproductive during convergence phases. High entropy coefficients force the policy to maintain high stochasticity, continuously exploring diverse actions rather than settling on effective strategies. The resulting non-converging policy creates an unstable training target that the value function cannot reliably model. The appropriate correction involves reducing ent_coef to 0.005 during convergence phases, enabling policy sharpening while preserving adequate exploration. The underlying principle is that entropy regularization strength should decay with training maturity: high values during initial exploration, intermediate values during convergence, and very low values during fine-tuning phases.

## 7. Quantitative Results

Training progression across major development milestones demonstrates the evolution from conservative but reliable performance to faster competitive capabilities. Early experiments achieved 40 out of 50 circuit arrivals at 67 km/h against baseline opponents. The simplified 5-item reward baseline (agent_000000000_20260315_025551_basicrunbest_select) achieved complete 50 out of 50 circuit arrivals and 48 out of 50 competitive wins while maintaining 45 km/h average speed, establishing a safe but conservative local optimum.

The speed curriculum training phases demonstrated progressive performance improvement across six consecutive phases. PhaseA achieved approximately 50 km/h average speed, phaseB 55 km/h, phaseC 58 km/h, phaseD 62 km/h, phaseE 64 km/h, and phaseF 65 km/h. Single-agent evaluation in phaseF achieved complete 20 out of 20 circuit arrivals at 65 km/h with high route completion percentages.

Competitive training in phaseG achieved 19 out of 20 single-agent arrivals at 65.3 km/h average speed, with 14 out of 20 wins versus baseline on circuit and 10 out of 20 wins on hairpin tracks. The observed speed plateau near 65 km/h represents a natural equilibrium state where the agent achieved optimization within the specified constraints, reflecting the balance between competing objectives of speed and safety.

| Agent | Circuit Arrivals | vs Baseline Wins (Circuit) | vs Baseline Wins (Hairpin) | Speed | Notes |
|-------|------------------|---------------------------|---------------------------|-------|-------|
| Early experiments | 40/50 | 38/50 | 24/50 | ~67 km/h | Initial MLP exploration |
| 025551 baseline | 50/50 | 48/50 | 48/50 | 45 km/h | Simplified 5-item reward |
| phaseA-E | — | — | — | 50-64 km/h | Speed curriculum |
| phaseF best | 20/20 | — | — | 65 km/h | Single-agent speed complete |
| phaseG best | 19/20 | 14/20 | 10/20 | 65.3 km/h | Competitive training |

### 7.1 Training Dynamics Visualization

![Episode Length Evolution](output/eval/eval_mean_ep_length.png)
*Figure 1: Episode length across training phases. The decreasing trend from phaseA through phaseF reflects the agent learning to complete laps faster as reward functions encouraged speed improvements.*

![Mean Reward Progression](output/eval/eval_mean_reward.png)
*Figure 2: Mean shaped reward accumulation across phases. The monotonic increase demonstrates consistent improvement as the reward curriculum progressed through speed-pushing phases.*

### 7.2 Competitive Training Evaluation Challenges

Competitive training introduces substantially higher variance in evaluation outcomes compared to single-agent metrics. This increased noise stems from two primary sources. First, the opponent policy itself introduces stochastic behavior; even a fixed opponent exhibits variation across episodes due to environment randomness and slight variations in initial conditions. Second, competitive race outcomes depend sensitively on interaction dynamics between agents—small differences in trajectory timing can dramatically alter outcomes, amplifying the effect of policy variance.

The combinatorial nature of agent-versus-agent interactions (agent policy × opponent policy × environment stochasticity) makes systematic quantitative characterization inherently challenging without extensive per-episode instrumentation. Rather than pursuing exhaustive logging of competitive dynamics, evaluation during training relied on post-training evaluation runs to assess progress. Competitive training results are presented as demonstrating feasibility and directional improvement toward competitive racing capability, with the understanding that multi-agent evaluation inherently exhibits higher variance than single-agent metrics.

## 8. Discussion

### Core Principles

The project demonstrates that reward function simplification frequently produces larger performance improvements than architectural complexity modifications or extensive hyperparameter search. Reducing the reward specification from 20+ terms to 5 clearly-defined components generated substantially greater impact than comprehensive tuning of network depth, learning rate schedules, or batch sizes. This finding suggests that clearly specified objectives directly aligned with actual task requirements are more effective than complex multi-term reward functions vulnerable to exploitation.

The explicit blocking mechanism for positive rewards during penalty frames emerged as essential. Implicit reward cancellation between terms creates unpredictable emergent behaviors. Clear decoupling—either through blocking or through designed cooperation—prevents such surprises and makes the reward landscape more interpretable.

Application of semantic understanding regarding data structure enabled substantially more efficient feature extraction than generic, domain-agnostic approaches. Circular convolutions applied to ring-structured sensor data and branch-wise processing streams for heterogeneous input components demonstrated marked advantages relative to naive flattening strategies. Integration of domain knowledge into neural network architecture design produced substantial improvements in sample efficiency and convergence speed.

The speed-safety performance trade-off exhibits fundamental constraints imposed by environment physics and reward structure interaction, constraints that cannot be overcome through parameter tuning alone. The plateau at approximately 65 km/h reflects inherent limitations from the physical environment and current reward specification, not deficiencies in parameter optimization. Recognizing these fundamental boundaries is essential for preventing prolonged, unproductive optimization attempts.

### Practical Insights for RL Development

Unexpected agent behavior anomalies frequently originate from subtle implementation errors rather than limitations in the underlying algorithm. Sensor specification mismatches, silent failures in penalty activation, and unintended reward component interactions represent common root causes. Systematic debugging methodologies—including visualization of sensor receptive fields, empirical verification of penalty activation frequencies, and quantitative measurement of individual reward component contributions—are essential for effective reinforcement learning system development.

Learning rate scheduling strategies in multi-phase training benefit substantially from explicit learning rate reheat between consecutive phases. When linear decay schedules reach their minimum floor, transitioning to constant (elevated) learning rates reinstates meaningful gradient updates and enables continued performance improvement. This straightforward scheduling technique proved surprisingly effective for extracting additional performance gains during the final training phases.

Evaluation methodology exerts substantial influence on training effectiveness and prevents erroneous conclusions regarding agent capabilities. Maintenance of dual-track evaluation infrastructure—one tracking training dynamics through shaped reward metrics, the other measuring true task performance through unadjusted environmental metrics—prevents conflation of optimization progress with actual task capability. Independent evaluation using unmodified environmental metrics is essential for reliable assessment in any reinforcement learning project.

Effective policy entropy management requires phase-dependent variation in entropy regularization strength. Initial exploration phases benefit substantially from high entropy coefficients, which encourage systematic exploration of diverse action choices. In contrast, convergence phases require progressive reduction in entropy regularization to enable policy sharpening and convergence toward deterministic behavior. Fixed entropy coefficients throughout the entire training duration create inappropriate incentive structures for later phases and frequently prevent adequate policy convergence.

## 9. Conclusion

This project developed a racing agent by iteratively identifying and fixing problems in reward design, architecture, and training methodology. The progression from a perfectly safe but slow baseline (50/50 arrivals at 45 km/h) to faster competitive driving (20/20 arrivals at 65+ km/h with 50-70% win rates) illustrates how understanding underlying constraints—both in reward function design and environmental physics—drives meaningful improvement.

The documented failure modes and their resolutions extend in applicability beyond this specific racing domain. Reward function implementation errors, sensor specification mismatches, exploitation of learnable conditional structures, and evaluation methodology inadequacies represent recurring challenges across reinforcement learning system development. Systematic approaches to identifying and resolving these categories of problems provide a practical framework applicable to broader reinforcement learning applications.

Potential extensions for future work include implementation of curriculum learning with progressively increasing opponent difficulty levels, multi-track generalization training to improve transfer across different environments, refinement of action-specific behavioral penalties, and systematic optimization of sensor utilization efficiency. The current 360-degree sensor coverage provides redundant information for racing tasks; computational efficiency could be improved through selective focus on task-relevant sensor regions.

This work provides practical insights regarding the complex interactions between reward design, network architecture, and environment structure in reinforcement learning systems. Clear problem specification, semantically-informed architecture design, and structured multi-phase training curricula collectively facilitate robust agent development within realistic computational constraints. These core principles extend beyond the racing domain to broader reinforcement learning applications where careful systems engineering and systematic debugging methodologies provide advantages equal to algorithmic sophistication.

