import os

import numpy as np

from benchmarks import sphere
from kernels import kernel_matrix
from sampling import random_sampling

# Problem definition
# call sphere() function
# we can define boundary
# how many dimension we want, let set d=30
objective = sphere
d = 30
bounds_prob = np.array([-100, 100])

lb = np.full(d, bounds_prob[0])
ub = np.full(d, bounds_prob[1])

bounds = np.column_stack((lb, ub))

# Step 2: Algorithm configure, initial sampling and evaluation
n_pop = 10
max_fe = 100
tol = 1e-6
seed = 42

# create x
# initial sampling
X = random_sampling(n_pop, lb, ub)
assert X.shape == (n_pop, d), "please check the X"
print(X.shape)
# initial evaluation

Y = np.array([objective(x) for x in X])
assert Y.shape == (n_pop,), "please check the Y"
# the best solution
best_idx = np.argmin(Y)
best_solution = X[best_idx, :]
print(best_solution)
best_cost = Y[best_idx]
print(best_cost)

# Gaussian Process hyperparameters
length_scale = 1.0
signal_variance = 1.0
noise_variance = 1e-6

# Normalize input variables
X_norm = (X - lb) / (ub - lb)

# Calculate covariance matrix
K = kernel_matrix(X_norm, X_norm, length_scale, signal_variance)

print("Covariance matrix:")
print(K)

print("K shape:", K.shape)

# ==========================================================================
# Step 3: Bayesian Optimization loop
# ==========================================================================
# Tips before running:
#   - Set d = 2 (or 1) to debug and plot, only then go up to 30.
#   - Fix the TODOs in kernels.py and sampling.py first.
#
# from gp import GaussianProcess
# from acquisition import propose_next_point
#
# history = [best_cost]      # best_cost per iteration, for the convergence plot
# n_fe = n_pop               # objective calls so far (n_pop used in Step 2)
#
# while n_fe < max_fe:
#
#     # ----------------------------------------------------------------------
#     # Step 3.1: Normalize X to [0, 1]  (Y is standardized inside GP.fit)
#     # ----------------------------------------------------------------------
#     # TODO: X_norm = ...
#
#     # ----------------------------------------------------------------------
#     # Step 3.2: Fit the GP on (X_norm, Y)
#     # ----------------------------------------------------------------------
#     # TODO: gp = GaussianProcess(length_scale, signal_variance, noise_variance).fit(...)
#
#     # ----------------------------------------------------------------------
#     # Step 3.3: Find the next point with the acquisition (in [0, 1] space)
#     #   lb = np.zeros(d), ub = np.ones(d)
#     # ----------------------------------------------------------------------
#     # TODO: x_next_norm = propose_next_point(gp, best_cost, ...)
#
#     # ----------------------------------------------------------------------
#     # Step 3.4: Map x_next back to the original space: x = lb + x_norm * (ub - lb)
#     # ----------------------------------------------------------------------
#     # TODO: x_next = ...
#
#     # ----------------------------------------------------------------------
#     # Step 3.5: Call the real objective (the only "expensive" step)
#     # ----------------------------------------------------------------------
#     # TODO: y_next = objective(x_next)
#     # TODO: n_fe += 1
#
#     # ----------------------------------------------------------------------
#     # Step 3.6: Append the new data to X, Y
#     #   Hint: np.vstack, np.append
#     # ----------------------------------------------------------------------
#     # TODO
#
#     # ----------------------------------------------------------------------
#     # Step 3.7: Update best_solution, best_cost if y_next is better
#     # ----------------------------------------------------------------------
#     # TODO
#
#     # ----------------------------------------------------------------------
#     # Step 3.8: Log and check the stopping condition
#     #   print(f"FE {n_fe:4d} | y = {y_next:.4e} | best = {best_cost:.4e}")
#     #   if best_cost < tol: break
#     # ----------------------------------------------------------------------
#     # TODO
#
# ==========================================================================
# Step 4: Results
# ==========================================================================
# TODO: print best_solution, best_cost
# TODO: plot the convergence curve: plt.semilogy(history), xlabel "FE", ylabel "best cost"
# TODO (compare): run random search with the same max_fe -> is BO better?
#
# ==========================================================================
# Step 5 (advanced, once everything works)
# ==========================================================================
# - Optimize length_scale, signal_variance with the log marginal likelihood:
#     log p(y|X) = -0.5 * y.T @ alpha - sum(log(diag(L))) - n/2 * log(2*pi)
#   -> use scipy.optimize.minimize on log(length_scale) (keeps it positive)
# - Replace random search in propose_next_point with multi-start L-BFGS-B
# - Try the Matern 5/2 kernel and the LCB, PI acquisitions, then compare
