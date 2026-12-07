"""
Check examples/compare.py against independent references.

1. The closed-form Expected Improvement against Monte Carlo sampling.
2. Our BO against the `bayesian-optimization` library.
3. Our PSO against the `pyswarms` library.

Run:
  uv run --with bayesian-optimization --with pyswarms python examples/verify.py
"""

import contextlib
import os
import tempfile

import numpy as np
from bayes_opt import BayesianOptimization, acquisition
from scipy.stats import norm

# pyswarms writes report.log into the current directory: keep it out of the project
with contextlib.chdir(tempfile.mkdtemp()):
    from pyswarms.single import GlobalBestPSO

import compare


def check_expected_improvement(n_samples=2_000_000):
    # EI is by definition E[max(f_best - f, 0)] with f ~ N(mu, sigma^2)
    rng = np.random.default_rng(0)
    print("1. Expected Improvement: formula vs Monte Carlo")
    for mu, sigma, best in [(0.0, 1.0, 0.5), (1.0, 0.5, 0.2), (-1.0, 2.0, -0.5)]:
        z = (best - mu) / sigma
        formula = (best - mu) * norm.cdf(z) + sigma * norm.pdf(z)
        sampled = np.maximum(best - rng.normal(mu, sigma, n_samples), 0).mean()
        print(f"   formula {formula:.4f}   Monte Carlo {sampled:.4f}")


def library_bo(d, seed):
    f = compare.Objective(compare.BUDGET)
    optimizer = BayesianOptimization(
        f=lambda **kw: -f(np.array(list(kw.values()))),  # the library maximizes
        pbounds={f"x{i}": (compare.LB, compare.UB) for i in range(d)},
        acquisition_function=acquisition.ExpectedImprovement(xi=0.0),
        random_state=seed,
        verbose=0,
    )
    optimizer.maximize(init_points=compare.N_INIT, n_iter=compare.BUDGET - compare.N_INIT)
    return f.history[-1]


def library_pso(d, seed, n=10):
    np.random.seed(seed)  # pyswarms uses the global NumPy generator
    optimizer = GlobalBestPSO(
        n_particles=n,
        dimensions=d,
        options={"w": 0.7, "c1": 1.5, "c2": 1.5},
        bounds=(np.full(d, compare.LB), np.full(d, compare.UB)),
    )
    cost, _ = optimizer.optimize(
        lambda X: np.sum(X**2, axis=1), iters=compare.BUDGET // n, verbose=False
    )
    return cost


def ours(algo, d, seed):
    return compare.run(algo, d, seed)[-1]


if __name__ == "__main__":
    check_expected_improvement()
    os.chdir(tempfile.mkdtemp())  # for report.log, see above
    pairs = [
        ("2. BO", compare.bayesian_optimization, library_bo),
        ("3. PSO", compare.pso, library_pso),
    ]
    for title, algo, library in pairs:
        print(f"\n{title}: median best after {compare.BUDGET} calls, 10 seeds")
        print(f"   {'d':>3s}{'ours':>12s}{'library':>12s}")
        for d in compare.DIMS:
            a = np.median([ours(algo, d, s) for s in compare.SEEDS])
            b = np.median([library(d, s) for s in compare.SEEDS])
            print(f"   {d:3d}{a:12.2e}{b:12.2e}", flush=True)
