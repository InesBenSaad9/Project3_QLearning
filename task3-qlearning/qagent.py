"""
qagent.py - Tabular Q-Learning agent for MountainCar-v0 (Task 3)
================================================================
Public API (shared with the team):
    make_discretizer(low, high, bins)          -> discretize(obs) -> tuple of ints
    train(env, n_episodes, alpha, gamma, eps_start, eps_min, eps_decay, bins, seed,
          schedule="exponential", decay=100, Q_init=None)   -> (Q, rewards)
    evaluate_greedy(env, Q, bins, n, seed)     -> list of episode rewards (epsilon = 0)

Two decay schedules are available:
    "exponential": epsilon_t = max(eps_min, eps_start * eps_decay**t), alpha constant.
    "log"        : epsilon_t = max(eps_min, min(1, 1 - log10((t+1)/decay))), and the
                   same form for alpha_t with `alpha` used as its minimum value.
                   (Our interpretation of the paper's "decay rate"; the paper does not
                   give the formula, so this is a hypothesis.)
"""
import numpy as np


# --------------------------------------------------------------------------- #
# Discretization
# --------------------------------------------------------------------------- #
def make_discretizer(low, high, bins=(12, 12)):
    """Return a function mapping a continuous observation to a tuple of bin indices.

    Each variable is split into `bins[i]` equal-width buckets between low[i] and
    high[i]. Indices are clipped so that values on the upper bound stay in the table.
    """
    low, high, bins = np.asarray(low), np.asarray(high), np.asarray(bins)

    def discretize(obs):
        ratio = (obs - low) / (high - low)           # 0..1 for each variable
        idx = (ratio * bins).astype(int)             # bucket index
        return tuple(int(i) for i in np.clip(idx, 0, bins - 1))

    return discretize


# --------------------------------------------------------------------------- #
# Agent building blocks
# --------------------------------------------------------------------------- #
def q_learning_update(Q, state, action, reward, next_state, alpha, gamma, terminated):
    """In-place Q-Learning update:  Q(s,a) += alpha * (target - Q(s,a)).

    target = r                          if the episode really ended (flag reached)
           = r + gamma * max_a' Q(s',a') otherwise (also after a 200-step timeout)
    """
    current_q = Q[state + (action,)]
    target = reward if terminated else reward + gamma * np.max(Q[next_state])
    Q[state + (action,)] = current_q + alpha * (target - current_q)
    return Q


def choose_action(Q, state, epsilon, rng):
    """Epsilon-greedy action; ties between equal Q-values are broken at random."""
    if rng.random() < epsilon:
        return int(rng.integers(0, Q.shape[-1]))
    q_values = Q[state]
    best_actions = np.flatnonzero(q_values == np.max(q_values))
    return int(rng.choice(best_actions))


def log_schedule(t, minimum, decay):
    """Log decay: stays at 1 until t+1 = decay, then falls to `minimum`."""
    return max(minimum, min(1.0, 1.0 - np.log10((t + 1) / decay)))


def exponential_schedule(t, start, minimum, rate):
    """Exponential decay: start * rate**t, floored at `minimum`."""
    return max(minimum, start * rate ** t)


# --------------------------------------------------------------------------- #
# Training and evaluation
# --------------------------------------------------------------------------- #
def train(env, n_episodes, alpha, gamma, eps_start, eps_min, eps_decay, bins, seed,
          schedule="exponential", decay=100, Q_init=None):
    """Train a tabular Q-Learning agent and return (Q, rewards_per_episode).

    Parameters
    ----------
    alpha : constant learning rate ("exponential") or its minimum value ("log").
    eps_start, eps_min, eps_decay : exponential epsilon schedule (eps_start is
        ignored by the "log" schedule, which always starts at 1).
    schedule : "exponential" or "log".
    decay : divisor of the log schedule (paper's "decay rate", e.g. 100 or 10).
    Q_init : optional Q-table to continue training from (copied, not modified).
    """
    if schedule not in ("exponential", "log"):
        raise ValueError("schedule must be 'exponential' or 'log'")

    rng = np.random.default_rng(seed)
    discretize = make_discretizer(env.observation_space.low,
                                  env.observation_space.high, bins)
    if Q_init is None:
        Q = np.zeros((*bins, env.action_space.n))
    else:
        Q = Q_init.copy()
    rewards = []

    for episode in range(n_episodes):
        if schedule == "exponential":
            epsilon = exponential_schedule(episode, eps_start, eps_min, eps_decay)
            alpha_t = alpha
        else:
            epsilon = log_schedule(episode, eps_min, decay)
            alpha_t = log_schedule(episode, alpha, decay)

        obs, _ = env.reset(seed=seed if episode == 0 else None)
        state = discretize(obs)
        total_reward, terminated, truncated = 0.0, False, False

        while not (terminated or truncated):
            action = choose_action(Q, state, epsilon, rng)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_state = discretize(next_obs)
            q_learning_update(Q, state, action, reward, next_state,
                              alpha_t, gamma, terminated)
            state = next_state
            total_reward += reward

        rewards.append(total_reward)

    return Q, rewards


def evaluate_greedy(env, Q, bins, n=100, seed=123):
    """Run n greedy episodes (epsilon = 0) and return the list of total rewards."""
    rng = np.random.default_rng(seed)
    discretize = make_discretizer(env.observation_space.low,
                                  env.observation_space.high, bins)
    scores = []
    for episode in range(n):
        obs, _ = env.reset(seed=seed + episode)
        state = discretize(obs)
        total_reward, terminated, truncated = 0.0, False, False
        while not (terminated or truncated):
            action = choose_action(Q, state, 0.0, rng)
            obs, reward, terminated, truncated, _ = env.step(action)
            state = discretize(obs)
            total_reward += reward
        scores.append(total_reward)
    return scores
