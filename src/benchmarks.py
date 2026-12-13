import numpy as np


def sphere(x):
    """
    Sphere function: f(x) = x_1^2 + ... + x_d^2.
    Minimum f = 0 at x = (0, ..., 0). Usual search box: [-100, 100]^d.
    """
    y = np.sum(x**2)
    return y
