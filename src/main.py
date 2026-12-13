import matplotlib.pyplot as plt
import numpy as np

from acquisition import propose_next_point
from benchmarks import sphere
from gp import GaussianProcess
from sampling import random_sampling

# ==========================================================================
# Step 1: Problem definition
# ==========================================================================
# Minimize the sphere function f(x) = sum(x^2) in d dimensions,
# inside the box [-100, 100]^d. The true answer is x = 0, f = 0.
# Tip: set d = 2 (or 1) to debug and plot, then go up to 30.
objective = sphere
d = 30
bounds_prob = np.array([-100, 100])

lb = np.full(d, bounds_prob[0])
ub = np.full(d, bounds_prob[1])

# ==========================================================================
# Step 2: Algorithm configuration, initial sampling and evaluation
# ==========================================================================
n_pop = 10  # number of random points before BO starts
max_fe = 100  # total budget of objective calls ("function evaluations")
tol = 1e-6  # stop early if best_cost < tol
seed = 42

rng = np.random.default_rng(seed)

# initial sampling
X = random_sampling(n_pop, lb, ub, seed=seed)
assert X.shape == (n_pop, d), "please check the X"

# initial evaluation (each call is "expensive")
Y = np.array([objective(x) for x in X])
assert Y.shape == (n_pop,), "please check the Y"

# the best solution so far
best_idx = np.argmin(Y)
best_solution = X[best_idx, :]
best_cost = Y[best_idx]
print(f"initial best of {n_pop} random points: {best_cost:.4e}")

# Gaussian Process hyperparameters (fixed here; Step 5 explains how to learn them)
length_scale = 1.0
signal_variance = 1.0
noise_variance = 1e-6

# ==========================================================================
# Step 3: Bayesian Optimization loop
# ==========================================================================
history = [best_cost] * n_pop  # best_cost after each objective call
n_fe = n_pop  # objective calls so far

while n_fe < max_fe:
    # ----------------------------------------------------------------------
    # Step 3.1: Normalize X to [0, 1]  (Y is standardized inside GP.fit)
    #   Why: length_scale = 1.0 only makes sense if the inputs are ~ [0, 1].
    # ----------------------------------------------------------------------
    X_norm = (X - lb) / (ub - lb)

    # ----------------------------------------------------------------------
    # Step 3.2: Fit the GP on (X_norm, Y)  -> the cheap "surrogate" of f
    # ----------------------------------------------------------------------
    gp = GaussianProcess(length_scale, signal_variance, noise_variance).fit(X_norm, Y)

    # ----------------------------------------------------------------------
    # Step 3.3: Find the next point with the acquisition (in [0, 1] space)
    # ----------------------------------------------------------------------
    x_next_norm = propose_next_point(gp, best_cost, np.zeros(d), np.ones(d), rng=rng)

    # ----------------------------------------------------------------------
    # Step 3.4: Map x_next back to the original space: x = lb + x_norm * (ub - lb)
    # ----------------------------------------------------------------------
    x_next = lb + x_next_norm * (ub - lb)

    # ----------------------------------------------------------------------
    # Step 3.5: Call the real objective (the only "expensive" step)
    # ----------------------------------------------------------------------
    y_next = objective(x_next)
    n_fe += 1

    # ----------------------------------------------------------------------
    # Step 3.6: Append the new data to X, Y
    # ----------------------------------------------------------------------
    X = np.vstack([X, x_next])
    Y = np.append(Y, y_next)

    # ----------------------------------------------------------------------
    # Step 3.7: Update best_solution, best_cost if y_next is better
    # ----------------------------------------------------------------------
    if y_next < best_cost:
        best_cost = y_next
        best_solution = x_next
    history.append(best_cost)

    # ----------------------------------------------------------------------
    # Step 3.8: Log and check the stopping condition
    # ----------------------------------------------------------------------
    print(f"FE {n_fe:4d} | y = {y_next:.4e} | best = {best_cost:.4e}")
    if best_cost < tol:
        break

# ==========================================================================
# Step 4: Results
# ==========================================================================
print("\nBO best cost    :", f"{best_cost:.4e}")
print("BO best solution:", np.round(best_solution, 2))

# Compare: random search with the same budget. Is BO better?
X_rs = random_sampling(max_fe, lb, ub, seed=seed + 1)
Y_rs = np.array([objective(x) for x in X_rs])
history_rs = np.minimum.accumulate(Y_rs)
print("Random search   :", f"{history_rs[-1]:.4e}")

plt.semilogy(range(1, len(history) + 1), history, label="Bayesian Optimization")
plt.semilogy(range(1, len(history_rs) + 1), history_rs, label="Random search")
plt.axvline(n_pop, color="gray", ls=":", label="end of initial sampling")
plt.xlabel("FE (objective calls)")
plt.ylabel("best cost so far")
plt.title(f"Sphere, d = {d}")
plt.legend()
plt.show()

# ==========================================================================
# Step 5 (advanced, once everything works)
# ==========================================================================
# - Optimize length_scale, signal_variance with the log marginal likelihood:
#     log p(y|X) = -0.5 * y.T @ alpha - sum(log(diag(L))) - n/2 * log(2*pi)
#   -> use scipy.optimize.minimize on log(length_scale) (keeps it positive)
# - Replace random search in propose_next_point with multi-start L-BFGS-B
# - Try the Matern 5/2 kernel and the LCB, PI acquisitions, then compare
