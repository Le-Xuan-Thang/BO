import numpy as np


def random_sampling(n_samples, lb, ub, seed=None):
    """
    Draw n_samples points uniformly at random inside the box [lb, ub].
    Returns X with shape (n_samples, d), where d = len(lb).
    Same seed -> same points, so runs can be repeated.
    """
    d = len(lb)
    rng = np.random.default_rng(seed)
    # this is equal to X = lb + u * (ub - lb), with u uniform in [0, 1]
    X = rng.uniform(low=lb, high=ub, size=(n_samples, d))
    return X
