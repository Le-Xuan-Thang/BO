import numpy as np
from scipy.spatial.distance import cdist

# Step 1: RBF Kernel function


def rbf_kernel(x1, x2, length_scale=1.0, signal_variance=1.0):

    # Step 1: calculate squared Euclidean distance
    dist_sq = np.sum((x1 - x2) ** 2)

    # Step 2: covariance
    covariance = signal_variance * np.exp(-dist_sq / (2 * (length_scale**2)))
    return covariance


def kernel_matrix(X1, X2, length_scale=1.0, signal_variance=1.0):
    """
    Covariance between every row of X1 (n1, d) and every row of X2 (n2, d).
    Returns K (n1, n2) with K[i, j] = rbf_kernel(X1[i], X2[j]).
    """
    # Step 1: squared Euclidean distance of all pairs at once, shape (n1, n2).
    #   Same result as two for loops calling rbf_kernel, but much faster.
    dist_sq = cdist(X1, X2, "sqeuclidean")

    # Step 2: apply the RBF formula element-wise
    K = signal_variance * np.exp(-dist_sq / (2 * length_scale**2))
    return K


if __name__ == "__main__":

    X = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0]])

    K = kernel_matrix(X, X)

    print("Covariance matrix:")
    print(K)

    assert K.shape == (3, 3)
    assert np.allclose(K, K.T)
    assert np.allclose(np.diag(K), 1.0)

    # the fast version must agree with the slow, one-pair-at-a-time version
    K_loop = np.array([[rbf_kernel(a, b) for b in X] for a in X])
    assert np.allclose(K, K_loop)
    print("kernels.py: all checks passed")
