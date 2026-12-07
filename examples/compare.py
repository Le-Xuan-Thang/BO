"""
Compare Bayesian Optimization, Gradient Descent, PSO and Random Search on sum(x^2).

REFERENCE code, independent of the exercises in src/.
The GP comes from scikit-learn so that it does not give away src/gp.py.

Run:  uv run python examples/compare.py
"""

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern

warnings.filterwarnings("ignore", category=ConvergenceWarning)

LB, UB = -100.0, 100.0
BUDGET = 100  # allowed objective calls
N_INIT = 10
DIMS = [2, 5, 10, 30]
SEEDS = range(10)


class BudgetExhausted(Exception):
    pass


class Objective:
    """sum(x^2) with a call counter. All algorithms are counted the same way."""

    def __init__(self, budget):
        self.budget = budget
        self.history = []  # best-so-far after each call

    def __call__(self, x):
        if len(self.history) >= self.budget:
            raise BudgetExhausted
        y = float(np.sum(x**2))
        self.history.append(min(y, self.history[-1]) if self.history else y)
        return y


def random_search(f, d, rng):
    while True:
        f(rng.uniform(LB, UB, d))


def gradient_descent(f, d, rng, lr=0.2, h=1e-4):
    # Black box: no gradient -> finite differences, d + 1 calls per step
    x = rng.uniform(LB, UB, d)
    while True:
        y = f(x)
        grad = np.array([(f(x + h * e) - y) / h for e in np.eye(d)])
        x = np.clip(x - lr * grad, LB, UB)


def pso(f, d, rng, n=10, w=0.7, c1=1.5, c2=1.5):
    x = rng.uniform(LB, UB, (n, d))
    v = rng.uniform(-(UB - LB), UB - LB, (n, d)) * 0.1
    pbest = x.copy()
    pcost = np.array([f(p) for p in x])
    while True:
        g = pbest[np.argmin(pcost)]
        v = w * v + c1 * rng.random((n, d)) * (pbest - x) + c2 * rng.random((n, d)) * (g - x)
        x = np.clip(x + v, LB, UB)
        for i in range(n):
            y = f(x[i])
            if y < pcost[i]:
                pcost[i], pbest[i] = y, x[i]


def bayesian_optimization(f, d, rng, xi=0.0):
    to_x = lambda u: LB + u * (UB - LB)  # [0, 1] -> original space
    U = rng.random((N_INIT, d))
    y = np.array([f(to_x(u)) for u in U])
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(0.5, (1e-2, 1e2), nu=2.5)

    while True:
        gp = GaussianProcessRegressor(kernel, alpha=1e-6, normalize_y=True).fit(U, y)
        # Candidates: half uniform, half around the best point (matters for large d)
        local = U[np.argmin(y)] + rng.normal(0, 0.05, (2000, d))
        cand = np.vstack([rng.random((2000, d)), np.clip(local, 0, 1)])
        mu, sigma = gp.predict(cand, return_std=True)
        sigma = np.maximum(sigma, 1e-12)
        # xi is in units of std(y). Try xi=0.01 to see BO stall early
        imp = y.min() - mu - xi * y.std()
        ei = imp * norm.cdf(imp / sigma) + sigma * norm.pdf(imp / sigma)
        u_next = cand[np.argmax(ei)]
        U = np.vstack([U, u_next])
        y = np.append(y, f(to_x(u_next)))


ALGOS = {
    "Bayesian Optimization": bayesian_optimization,
    "Gradient Descent": gradient_descent,
    "PSO": pso,
    "Random Search": random_search,
}


def run(algo, d, seed):
    f = Objective(BUDGET)
    try:
        algo(f, d, np.random.default_rng(seed))
    except BudgetExhausted:
        pass
    return np.array(f.history)


if __name__ == "__main__":
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for d, ax in zip(DIMS, axes.ravel()):
        print(f"\nd = {d}   (median best after N calls, {len(SEEDS)} seeds)")
        print(f"{'':24s}{'N=20':>12s}{'N=50':>12s}{'N=100':>12s}")
        for name, algo in ALGOS.items():
            med = np.median([run(algo, d, s) for s in SEEDS], axis=0)
            print(f"{name:24s}{med[19]:12.2e}{med[49]:12.2e}{med[99]:12.2e}")
            ax.semilogy(np.arange(1, BUDGET + 1), med, label=name)
        ax.set(title=f"d = {d}", xlabel="f(x) evaluations", ylabel="best f(x)")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "docs" / "convergence.png"
    fig.savefig(out, dpi=130)
    print("\nSaved", out)
