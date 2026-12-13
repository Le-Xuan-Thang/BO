"""
Gaussian Process (GP) - the surrogate model of BO.

Idea: instead of calling the (expensive) objective, use the GP to predict at any point x*:
    - mean  mu(x*)     : predicted value
    - std   sigma(x*)  : uncertainty (the farther from observed data, the larger)

Reference: Rasmussen & Williams, "Gaussian Processes for Machine Learning",
Chapter 2, Algorithm 2.1 (page 19) -> exactly the steps below.
"""

import numpy as np
from scipy.linalg import solve_triangular

from kernels import kernel_matrix


class GaussianProcess:
    def __init__(self, length_scale=1.0, signal_variance=1.0, noise_variance=1e-6):
        self.length_scale = length_scale
        self.signal_variance = signal_variance
        self.noise_variance = noise_variance

        # computed in fit()
        self.X_train = None
        self.y_train = None
        self.y_mean = None
        self.y_std = None
        self.L = None  # Cholesky factor of K
        self.alpha = None  # alpha = K^-1 y

    def fit(self, X, y):
        """
        Train the GP on data X (n, d) and y (n,).
        """
        # ------------------------------------------------------------------
        # Step 1: Store the training data
        # ------------------------------------------------------------------
        self.X_train = X

        # ------------------------------------------------------------------
        # Step 2: Standardize y to mean 0, std 1
        #   Why: the GP prior assumes f ~ N(0, signal_variance). If y ~ 1e5
        #   while signal_variance = 1, the model will be very poor.
        #   y_norm = (y - mean) / std
        #   Hint: add 1e-12 to std to avoid dividing by 0.
        # ------------------------------------------------------------------
        self.y_mean = np.mean(y)
        self.y_std = np.std(y) + 1e-12
        self.y_train = (y - self.y_mean) / self.y_std

        # ------------------------------------------------------------------
        # Step 3: Compute the covariance matrix K (n, n) of the training points
        #   Use kernel_matrix(X, X, self.length_scale, self.signal_variance)
        # ------------------------------------------------------------------
        K = kernel_matrix(X, X, self.length_scale, self.signal_variance)

        # ------------------------------------------------------------------
        # Step 4: Add noise to the diagonal: K = K + noise_variance * I
        #   Why: (1) models observation noise
        #        (2) keeps K positive definite -> Cholesky does not fail
        #   Hint: np.eye(n)
        # ------------------------------------------------------------------
        n = X.shape[0]
        K = K + self.noise_variance * np.eye(n)

        # ------------------------------------------------------------------
        # Step 5: Cholesky decomposition: K = L @ L.T
        #   Hint: np.linalg.cholesky(K)
        #   Why Cholesky instead of np.linalg.inv: faster and numerically stabler.
        # ------------------------------------------------------------------
        self.L = np.linalg.cholesky(K)

        # ------------------------------------------------------------------
        # Step 6: Compute alpha = K^-1 y = L.T \ (L \ y)
        #   Hint: from scipy.linalg import solve_triangular
        #     tmp        = solve_triangular(L,   y,   lower=True)
        #     self.alpha = solve_triangular(L.T, tmp, lower=False)
        # ------------------------------------------------------------------
        tmp = solve_triangular(self.L, self.y_train, lower=True)
        self.alpha = solve_triangular(self.L.T, tmp, lower=False)

        return self

    def predict(self, X_star):
        """
        Predict at new points X_star (m, d).
        Returns: mu (m,), sigma (m,)  -- in the ORIGINAL scale of y.
        """
        # ------------------------------------------------------------------
        # Step 1: Covariance between training and new points: K_s (n, m)
        #   K_s = kernel_matrix(self.X_train, X_star, ...)
        # ------------------------------------------------------------------
        K_s = kernel_matrix(self.X_train, X_star, self.length_scale, self.signal_variance)

        # ------------------------------------------------------------------
        # Step 2: Posterior mean: mu = K_s.T @ alpha       -> shape (m,)
        # ------------------------------------------------------------------
        mu = K_s.T @ self.alpha

        # ------------------------------------------------------------------
        # Step 3: Posterior variance:
        #   v   = L \ K_s                     (solve_triangular, lower=True)
        #   var = k(x*, x*) - sum(v**2, axis=0)
        #   For RBF: k(x*, x*) = signal_variance  (the distance is 0)
        # ------------------------------------------------------------------
        v = solve_triangular(self.L, K_s, lower=True)
        var = self.signal_variance - np.sum(v**2, axis=0)

        # ------------------------------------------------------------------
        # Step 4: Clip negative var caused by round-off: np.maximum(var, 1e-12)
        #   sigma = sqrt(var)
        # ------------------------------------------------------------------
        sigma = np.sqrt(np.maximum(var, 1e-12))

        # ------------------------------------------------------------------
        # Step 5: Convert back to the original scale (y was standardized in fit)
        #   mu    = mu * y_std + y_mean
        #   sigma = sigma * y_std
        # ------------------------------------------------------------------
        mu = mu * self.y_std + self.y_mean
        sigma = sigma * self.y_std

        return mu, sigma


if __name__ == "__main__":
    # ----------------------------------------------------------------------
    # 1D test: learn sin(x) and compare with sklearn to check your code
    # ----------------------------------------------------------------------
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 10, size=(8, 1))
    y = np.sin(X).ravel()
    X_test = np.linspace(0, 10, 200).reshape(-1, 1)

    gp = GaussianProcess(length_scale=1.0, signal_variance=1.0, noise_variance=1e-6)
    gp.fit(X, y)
    mu, sigma = gp.predict(X_test)

    # Check 1: at training points, mean ~ y and sigma ~ 0
    mu_train, sigma_train = gp.predict(X)
    assert np.allclose(mu_train, y, atol=1e-3), "mean at training points must be ~ y"
    assert np.all(sigma_train < 1e-2), "sigma at training points must be ~ 0"

    # Check 2: compare with sklearn
    # Note: sklearn uses normalize_y=True to match Step 2 of fit()
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel

    sk_kernel = ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed")
    sk_gp = GaussianProcessRegressor(
        kernel=sk_kernel, alpha=1e-6, normalize_y=True, optimizer=None
    )
    sk_gp.fit(X, y)
    sk_mu, sk_sigma = sk_gp.predict(X_test, return_std=True)
    print("max |mu - sk_mu|       =", np.max(np.abs(mu - sk_mu)))
    print("max |sigma - sk_sigma| =", np.max(np.abs(sigma - sk_sigma)))

    assert np.max(np.abs(mu - sk_mu)) < 1e-6 and np.max(np.abs(sigma - sk_sigma)) < 1e-6
    print("gp.py: all checks passed")

    # Check 3: plot
    # Observe: sigma grows where there is no data.
    import matplotlib.pyplot as plt

    x = X_test.ravel()
    plt.plot(x, np.sin(x), "k--", label="true f(x) = sin(x)")
    plt.plot(x, mu, "C0", label="GP mean mu(x)")
    plt.fill_between(x, mu - 2 * sigma, mu + 2 * sigma, color="C0", alpha=0.2, label="mu ± 2 sigma")
    plt.scatter(X.ravel(), y, c="C3", zorder=3, label="observed points")
    plt.legend()
    plt.title("GP fit on 8 points of sin(x)")
    plt.show()
