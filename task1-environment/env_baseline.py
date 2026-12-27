"""
env_baseline.py - Environment exploration and baselines for MountainCar-v0 (Task 1)
===================================================================================
Public API:
    make_env(render_mode=None)                      -> the environment used by the team
    describe_env(env)                               -> dict of the environment's facts
    run_episode(env, policy, rng, reset_seed)       -> (total_reward, success, trajectory)
    evaluate_policy(env, policy, n, seed)           -> pandas.DataFrame, one row per episode
    simulate_random(n, max_steps, seed)             -> steps to the flag of n random agents

Three policies that do NOT learn:
    random_policy        : uniform random action           <- the official baseline
    always_right_policy  : full throttle to the right      <- shows the engine is too weak
    momentum_policy      : push in the direction of motion <- hand-written reference

`evaluate_policy` resets the environment with seed, seed+1, ... exactly like
`evaluate_greedy` in Task 3, so both agents start from the same positions and their
scores can be compared directly.

Run `python env_baseline.py` to regenerate every file in results/ and figures/.
"""
from pathlib import Path
import json
import sys

import gymnasium as gym
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "task3-qlearning"))
from qagent import make_discretizer  # noqa: E402  (same buckets as the agent)

ENV_ID = "MountainCar-v0"
LEFT, NOTHING, RIGHT = 0, 1, 2

# Evaluation protocol shared with Task 4: 500 episodes per seed, reset seeds 1000 + seed
SEEDS = (42, 123, 7)
N_EPISODES = 500
EVAL_OFFSET = 1000
BINS = (12, 12)


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def make_env(render_mode=None):
    """Create MountainCar-v0 with its default settings (200-step limit)."""
    return gym.make(ENV_ID, render_mode=render_mode)


def describe_env(env):
    """Read the environment's characteristics from the environment itself."""
    raw = env.unwrapped
    return {
        "gymnasium_version": gym.__version__,
        "position_min": float(raw.min_position),
        "position_max": float(raw.max_position),
        "velocity_max": float(raw.max_speed),
        "n_actions": int(env.action_space.n),
        "goal_position": float(raw.goal_position),
        "force": float(raw.force),
        "gravity": float(raw.gravity),
        "max_episode_steps": int(env.spec.max_episode_steps),
        "reward_threshold": float(env.spec.reward_threshold),
    }


# --------------------------------------------------------------------------- #
# Policies: policy(obs, rng) -> action
# --------------------------------------------------------------------------- #
def random_policy(obs, rng):
    """Uniform random action. Ignores the observation: this agent learns nothing."""
    return int(rng.integers(0, 3))


def always_right_policy(obs, rng):
    """Naive idea: the flag is on the right, so always push right."""
    return RIGHT


def momentum_policy(obs, rng):
    """Push in the direction the car is already moving (right when it is at rest)."""
    return RIGHT if obs[1] >= 0 else LEFT


POLICIES = {
    "random": random_policy,
    "always_right": always_right_policy,
    "momentum": momentum_policy,
}


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def run_episode(env, policy, rng, reset_seed):
    """Play one episode.

    Returns the total reward, whether the flag was reached, and the trajectory as an
    array of shape (steps + 1, 2) holding [position, velocity].
    """
    obs, _ = env.reset(seed=int(reset_seed))
    trajectory = [obs]
    total_reward, terminated, truncated = 0.0, False, False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, _ = env.step(policy(obs, rng))
        trajectory.append(obs)
        total_reward += reward
    # terminated = flag reached; truncated alone = cut by the 200-step limit
    return total_reward, terminated, np.array(trajectory)


def evaluate_policy(env, policy, n=N_EPISODES, seed=1042, visits=None):
    """Play n episodes and return one row per episode.

    visits : optional integer array (e.g. 12 x 12), incremented in place with the
             discretized states visited by the policy.
    """
    rng = np.random.default_rng(seed)
    discretize = make_discretizer(env.observation_space.low,
                                  env.observation_space.high, BINS)
    rows = []
    for episode in range(n):
        reward, success, traj = run_episode(env, policy, rng, seed + episode)
        if visits is not None:
            for obs in traj:
                visits[discretize(obs)] += 1
        rows.append({
            "seed": seed, "episode": episode, "reward": reward, "success": success,
            "steps": len(traj) - 1, "start_position": float(traj[0, 0]),
            "max_position": float(traj[:, 0].max()),
        })
    return pd.DataFrame(rows)


def physics_step(position, velocity, action):
    """MountainCar's equations of motion (vectorized copy of Gymnasium's step).

    The tests check that it matches the real environment.
    """
    velocity = velocity + (action - 1) * 0.001 - 0.0025 * np.cos(3 * position)
    velocity = np.clip(velocity, -0.07, 0.07)
    position = np.clip(position + velocity, -1.2, 0.6)
    velocity = np.where((position == -1.2) & (velocity < 0), 0.0, velocity)
    return position, velocity


def simulate_random(n, max_steps, seed=0):
    """Simulate n random agents in parallel for up to max_steps.

    Returns the number of steps each one needed to reach the flag (NaN if it never did).
    Used to measure events too rare to be seen with a few hundred Gymnasium episodes.
    """
    rng = np.random.default_rng(seed)
    position, velocity = rng.uniform(-0.6, -0.4, n), np.zeros(n)
    index, steps_to_flag = np.arange(n), np.full(n, np.nan)
    for step in range(1, max_steps + 1):
        position, velocity = physics_step(position, velocity,
                                          rng.integers(0, 3, len(index)))
        done = (position >= 0.5) & (velocity >= 0)
        if done.any():
            steps_to_flag[index[done]] = step
            index, position, velocity = index[~done], position[~done], velocity[~done]
            if not len(index):
                break
    return steps_to_flag


def summarize(df):
    """Summary of one policy; std_between_seeds is the spread of the per-seed means."""
    per_seed = df.groupby("seed")["reward"].mean()
    return {
        "episodes": len(df),
        "mean_reward": df["reward"].mean(),
        "std_between_episodes": df["reward"].std(ddof=0),
        "std_between_seeds": per_seed.std(ddof=0),
        "best_reward": df["reward"].max(),
        "worst_reward": df["reward"].min(),
        "success_rate_%": 100 * df["success"].mean(),
        "mean_max_position": df["max_position"].mean(),
        "best_max_position": df["max_position"].max(),
    }


# --------------------------------------------------------------------------- #
# Full experiment
# --------------------------------------------------------------------------- #
def run_all(verbose=True):
    """Run the whole Task 1 protocol and write results/. Returns everything computed."""
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    env = make_env()

    frames, summary, visits = [], {}, {}
    for name, policy in POLICIES.items():
        visits[name] = np.zeros(BINS, dtype=int)
        df = pd.concat([evaluate_policy(env, policy, N_EPISODES, EVAL_OFFSET + s,
                                        visits[name]) for s in SEEDS])
        df.insert(0, "policy", name)
        frames.append(df)
        summary[name] = summarize(df)
        summary[name]["cells_visited_%"] = 100 * np.mean(visits[name] > 0)
    episodes = pd.concat(frames, ignore_index=True)
    summary = pd.DataFrame(summary).T

    within_limit = simulate_random(100_000, 200, seed=0)
    no_limit = simulate_random(1_000, 2_000_000, seed=1)
    rare = {
        "episodes_200_steps": len(within_limit),
        "successes_200_steps": int(np.isfinite(within_limit).sum()),
        "episodes_no_limit": len(no_limit),
        "successes_no_limit": int(np.isfinite(no_limit).sum()),
        "median_steps_no_limit": float(np.median(no_limit)),
        "mean_steps_no_limit": float(np.mean(no_limit)),
    }

    episodes.to_csv(results / "baseline_episodes.csv", index=False)
    summary.round(3).to_csv(results / "baseline_summary.csv", index_label="policy")
    np.savetxt(results / "random_visits_12x12.csv", visits["random"], fmt="%d",
               delimiter=",")
    facts = {"environment": describe_env(env), "random_agent_extra": rare}
    (results / "environment_facts.json").write_text(json.dumps(facts, indent=2))
    env.close()
    if verbose:
        print(json.dumps(facts, indent=2))
        print(summary.round(2).T.to_string())
    return episodes, summary, visits, facts


if __name__ == "__main__":
    data = run_all()
    from make_figures import make_all
    make_all(*data)
    print("Results written to results/ and figures/")
