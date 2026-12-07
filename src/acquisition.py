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
    # TODO

    # ----------------------------------------------------------------------
    # Step 2: Avoid dividing by 0: sigma = np.maximum(sigma, 1e-12)
    # ----------------------------------------------------------------------
    # TODO

    # ----------------------------------------------------------------------
    # Step 3: z = improvement / sigma
    # ----------------------------------------------------------------------
    # TODO

    # ----------------------------------------------------------------------
    # Step 4: EI = improvement * norm.cdf(z) + sigma * norm.pdf(z)
    # ----------------------------------------------------------------------
    # TODO

    # ----------------------------------------------------------------------
    # Step 5: EI must not be negative -> np.maximum(ei, 0.0)
    # ----------------------------------------------------------------------
    # return ei
    raise NotImplementedError


def lower_confidence_bound(mu, sigma, kappa=2.0):
    """
    (Extra exercise) LCB for minimization: LCB = mu - kappa * sigma
    We pick the point with the SMALLEST LCB.
    To reuse the "pick the LARGEST acquisition" code, return -LCB.
    """
    # TODO: return -(mu - kappa * sigma)
    raise NotImplementedError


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
    # TODO

    # ----------------------------------------------------------------------
    # Step 2: Predict mu, sigma at the candidates with the GP
    # ----------------------------------------------------------------------
    # TODO

    # ----------------------------------------------------------------------
    # Step 3: Compute EI for all candidates
    # ----------------------------------------------------------------------
    # TODO

    # ----------------------------------------------------------------------
    # Step 4: Pick the candidate with the largest EI (np.argmax), return (d,)
    # ----------------------------------------------------------------------
    # return x_next
    raise NotImplementedError


if __name__ == "__main__":
    # Quick test: EI must be large where mu is low OR sigma is large
    mu = np.array([0.0, 0.0, 1.0])
    sigma = np.array([0.1, 1.0, 0.1])
    ei = expected_improvement(mu, sigma, f_best=0.5)
    print("EI:", ei)
    # Think: which point has the largest EI? Why?
    assert ei[1] > ei[0] > ei[2]
