import numpy as np


def random_sampling(n_samples, lb, ub):
    d = len(lb)
    # TODO (fix): d is being used as the seed. Add a seed argument
    #   random_sampling(n_samples, lb, ub, seed), use default_rng(seed),
    #   then pass seed from main.py.
    rng = np.random.default_rng(d)
    # this equal to X = lb + rng*(ub-lb)
    X = rng.uniform(low=lb, high=ub, size=(n_samples, d))
    return X
