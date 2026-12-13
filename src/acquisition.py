"""
Acquisition function - "which point should we try next?"

It balances:
    - exploitation: try where mu is low (the GP believes it is good)
    - exploration : try where sigma is large (the GP does not know yet)

This is a MINIMIZATION problem (sphere), so "good" = small value.
"""

import numpy as np
from scipy.stats import norm


def expected_improvement(mu, sigma, f_best, xi=0.01):
    """
    Expected Improvement (EI) for minimization.

    mu, sigma : (m,) output of GP.predict
    f_best    : best (smallest) value found so far
    xi        : exploration parameter (larger -> more exploration)

    Formula:
        improvement = f_best - mu - xi
        z  = improvement / sigma
        EI = improvement * Phi(z) + sigma * phi(z)
    where Phi = norm.cdf, phi = norm.pdf
    """
    # ----------------------------------------------------------------------
    # Step 1: Compute improvement = f_best - mu - xi
    # ----------------------------------------------------------------------
    improvement = f_best - mu - xi

    # ----------------------------------------------------------------------
    # Step 2: Avoid dividing by 0: sigma = np.maximum(sigma, 1e-12)
    # ----------------------------------------------------------------------
    sigma = np.maximum(sigma, 1e-12)

    # ----------------------------------------------------------------------
    # Step 3: z = improvement / sigma
    # ----------------------------------------------------------------------
    z = improvement / sigma

    # ----------------------------------------------------------------------
    # Step 4: EI = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    # ----------------------------------------------------------------------
    ei = improvement * norm.cdf(z) + sigma * norm.pdf(z)

    # ----------------------------------------------------------------------
    # Step 5: EI must not be negative -> np.maximum(ei, 0.0)
    # ----------------------------------------------------------------------
    ei = np.maximum(ei, 0.0)
    return ei


def lower_confidence_bound(mu, sigma, kappa=2.0):
    """
    (Extra exercise) LCB for minimization: LCB = mu - kappa * sigma
    We pick the point with the SMALLEST LCB.
    To reuse the "pick the LARGEST acquisition" code, return -LCB.
    """
    return -(mu - kappa * sigma)


def propose_next_point(gp, f_best, lb, ub, n_candidates=10000, rng=None):
    """
    Find the next x by maximizing the acquisition function.

    Simplest way (do this first): random search on the acquisition
      -> the acquisition is cheap, so trying thousands of points is fine.
    Advanced way (later): scipy.optimize.minimize(-EI) from many starts (L-BFGS-B).

    Note: lb, ub are the bounds of the SPACE THE GP WORKS IN.
    If the GP is trained on X_norm in [0, 1], then lb = 0, ub = 1.
    """
    # ----------------------------------------------------------------------
    # Step 1: Generate n_candidates random points in [lb, ub]
    #   Hint: rng.uniform(lb, ub, size=(n_candidates, d))
    # ----------------------------------------------------------------------
    if rng is None:
        rng = np.random.default_rng()
    d = len(lb)
    candidates = rng.uniform(lb, ub, size=(n_candidates, d))

    # ----------------------------------------------------------------------
    # Step 2: Predict mu, sigma at the candidates with the GP
    # ----------------------------------------------------------------------
    mu, sigma = gp.predict(candidates)

    # ----------------------------------------------------------------------
    # Step 3: Compute EI for all candidates
    # ----------------------------------------------------------------------
    ei = expected_improvement(mu, sigma, f_best)

    # ----------------------------------------------------------------------
    # Step 4: Pick the candidate with the largest EI (np.argmax), return (d,)
    # ----------------------------------------------------------------------
    x_next = candidates[np.argmax(ei)]
    return x_next


if __name__ == "__main__":
    # Quick test: EI must be large where mu is low OR sigma is large
    mu = np.array([0.0, 0.0, 1.0])
    sigma = np.array([0.1, 1.0, 0.1])
    ei = expected_improvement(mu, sigma, f_best=0.5)
    print("EI:", ei)
    # Think: which point has the largest EI? Why?
    # Answer: point 1. Same mu as point 0, but much larger sigma, so there is a
    # real chance its true value is far below f_best. Point 2 has mu above f_best
    # and a small sigma, so it almost surely will not improve.
    assert ei[1] > ei[0] > ei[2]
    print("acquisition.py: all checks passed")
