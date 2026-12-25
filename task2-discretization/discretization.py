"""
discretization.py  --  Task 2: state discretization for MountainCar-v0

Usage (from another file or notebook):
    from discretization import make_discretizer
    discretize = make_discretizer(n_bins=12)
    state = discretize(obs)        # -> (position_bin, velocity_bin)
    q_value = Q[state][action]     # Q has shape (n_bins, n_bins, 3)
"""
import numpy as np

# MountainCar-v0 observation bounds: [position, velocity]
LOW = np.array([-1.2, -0.07])
HIGH = np.array([0.6, 0.07])


def make_discretizer(n_bins, low=LOW, high=HIGH):
    """Return a function discretize(obs) -> tuple (position_bin, velocity_bin).

    Each variable is split into `n_bins` equal-width intervals.
    Indices are clipped to [0, n_bins - 1] so the upper bound stays valid.
    """
    low = np.asarray(low)
    high = np.asarray(high)

    def discretize(obs):
        ratio = (np.asarray(obs) - low) / (high - low)   # scale to [0, 1]
        idx = (ratio * n_bins).astype(int)               # bucket number
        return tuple(int(i) for i in np.clip(idx, 0, n_bins - 1))

    return discretize


if __name__ == "__main__":
    d = make_discretizer(12)
    assert d(LOW) == (0, 0)
    assert d(HIGH) == (11, 11)
    assert d([0.2314, 0.0100]) == d([0.2399, 0.0105])
    print("discretization.py: all tests passed")