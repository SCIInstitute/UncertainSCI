"""Pure posterior distributions of Gaussian processes."""

import equinox as eqx
import jax
import jax.numpy as jnp

# Import members directly whose names would otherwise be clobbered.
from .kernel import CovarianceFactor, Kernel
from .mean import Mean


class Posterior(eqx.Module):
    """The posterior of a Gaussian process given (possibly fantasized) training data.

    This is an immutable, JAX-traceable snapshot of a conditioned Gaussian process.
    It may be passed into JIT-compiled functions such as acquisition functions (see
    :mod:`UncertainSCI.gp.acquisition`).

    Attributes:
        mu (mean.Mean):
            Prior mean function.
        k (kernel.Kernel):
            Prior covariance kernel.
        train_x (jax.Array):
            Training coordinates of shape ``(n, d)``.
        train_y (jax.Array):
            Training values of shape ``(n, c)``.
        train_cov_factor (kernel.CovarianceFactor):
            Factorization of the noisy training covariance.
    """

    mu: Mean
    k: Kernel
    train_x: jax.Array
    train_y: jax.Array
    train_cov_factor: CovarianceFactor

    @property
    def dim(self) -> int:
        """Dimension of the domain."""
        return self.k.dim

    @property
    def cdim(self) -> int:
        """Dimension of the codomain."""
        return self.k.cdim

    def mean(self, x: jax.Array) -> jax.Array:
        """Evaluates the posterior mean at ``x`` of shape ``(n, d)``.

        Returns:
            jax.Array:
                Array of shape ``(n, c)``.
        """
        d = (self.train_y - self.mu(self.train_x)).reshape(-1)
        correction = self.k(x, self.train_x) @ self.train_cov_factor.solve(d)
        return self.mu(x) + correction.reshape((-1, self.cdim))

    def covariance(self, u: jax.Array, v: jax.Array) -> jax.Array:
        """Evaluates the posterior covariance at ``(u, v)``.

        Returns:
            jax.Array:
                Array of shape ``(nu * c, nv * c)``.
        """
        return (
            self.k(u, v) -
            self.k(u, self.train_x) @ self.train_cov_factor.solve(self.k(self.train_x, v))
        )

    def variance(self, x: jax.Array) -> jax.Array:
        """Evaluates the marginal posterior variance at ``x`` of shape ``(n, d)``.

        Returns:
            jax.Array:
                Array of shape ``(n, c)``.
        """
        return jnp.diag(self.covariance(x, x)).reshape((-1, self.cdim))
