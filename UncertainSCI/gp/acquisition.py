"""Acquisition functions for adaptive sampling of Gaussian processes.

An acquisition function scores a candidate coordinate ``x`` under a Gaussian process
:class:`~UncertainSCI.gp.posterior.Posterior`; higher scores are better.
:meth:`UncertainSCI.gp.GaussianProcess.get_sample_point` maximizes an acquisition
function to select new sample coordinates.

Acquisition functions are :class:`equinox.Module` instances, so their hyperparameters
are pytree leaves and they may be passed directly into JIT-compiled code.

See `Garnett, Bayesian Optimization (2023) <https://bayesoptbook.com>`_ for a
comprehensive treatment.
"""

import abc
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.stats.norm as norm
import numpy.typing as npt

from .posterior import Posterior


# Floor applied to posterior variances before taking square roots, guarding against
# small negative variances from round-off (which would otherwise give NaN gradients).
MIN_VARIANCE = 1e-12

# Below this z-score, log_h uses an asymptotic series rather than the Mills ratio.
_LOG_H_ASYMPTOTIC_THRESHOLD = -7.0


class AcquisitionFunction(eqx.Module, metaclass=abc.ABCMeta):
    """Acquisition function base class.

    Subclasses implement :meth:`__call__`, and may override :meth:`prepare` to bind
    constants that depend on the observed data.

    Attributes:
        log_scale (bool):
            Whether scores are logarithms of a positive quantity (class attribute).
            Convergence tests then compare absolute changes in score, which are
            relative changes in that quantity.
    """

    log_scale: ClassVar[bool] = False

    def prepare(self, posterior: Posterior) -> 'AcquisitionFunction':
        """Binds data-dependent constants (e.g., the incumbent best value).

        Called once per :meth:`~UncertainSCI.gp.GaussianProcess.get_sample_point` call
        with the posterior given the *real* observations, before any fantasized
        observations are added for batch selection.

        Args:
            posterior (Posterior):
                Posterior given the observed data.

        Returns:
            AcquisitionFunction:
                An acquisition function ready to be evaluated.
        """
        return self

    @abc.abstractmethod
    def __call__(self, x: jax.Array, posterior: Posterior) -> jax.Array:
        """Evaluates the acquisition function.

        Args:
            x (jax.Array):
                Candidate coordinate of shape ``(1, d)``.
            posterior (Posterior):
                Posterior under which to evaluate the candidate.

        Returns:
            jax.Array:
                Scalar score; higher is better.
        """
        raise NotImplementedError


class MaximumVariance(AcquisitionFunction):
    r"""Maximum posterior variance sampling.

    Scores a candidate by its total posterior variance,
    :math:`\operatorname{tr} \operatorname{Cov}[f(x) \mid \mathcal{D}]`, i.e., the sum
    of posterior variances across output channels.  This targets surrogate accuracy
    rather than optimization, and does not depend on observed values.
    """

    def __call__(self, x: jax.Array, posterior: Posterior) -> jax.Array:
        return jnp.trace(posterior.covariance(x, x))


class _ScalarizedAcquisition(AcquisitionFunction):
    """Base class for acquisition functions of a scalar objective.

    For vector-valued Gaussian processes (``cdim > 1``), the objective is the linear
    scalarization :math:`w^\\top f(x)` for ``weights`` :math:`w`.
    """

    maximize: bool = eqx.field(static=True)
    weights: jax.Array | None

    def _validate(self, cdim: int):
        if self.weights is None:
            if cdim != 1:
                raise ValueError(
                    f'{type(self).__name__} requires weights for vector-valued '
                    f'Gaussian processes (cdim = {cdim}).'
                )
        elif self.weights.shape != (cdim,):
            raise ValueError(f'weights must have shape ({cdim},).')

    @property
    def _sign(self) -> float:
        return 1.0 if self.maximize else -1.0

    def _scalarize_values(self, y: jax.Array) -> jax.Array:
        """Scalarizes values ``y`` of shape ``(n, c)`` to shape ``(n,)``."""
        if self.weights is None:
            return y[:, 0]
        return y @ self.weights

    def _mean_and_std(self, x: jax.Array, posterior: Posterior) -> tuple[jax.Array, jax.Array]:
        """Posterior mean and standard deviation of the scalar objective at ``x``."""
        self._validate(posterior.cdim)

        m = posterior.mean(x)[0]
        cov = posterior.covariance(x, x)
        if self.weights is None:
            var = cov[0, 0]
        else:
            var = self.weights @ cov @ self.weights
        m = self._scalarize_values(m.reshape((1, -1)))[0]

        return m, jnp.sqrt(jnp.maximum(var, MIN_VARIANCE))


class UpperConfidenceBound(_ScalarizedAcquisition):
    r"""Upper confidence bound (UCB).

    Scores a candidate by

    .. math::

        \pm \mu_n(x) + \sqrt{\beta} \, \sigma_n(x),

    where the sign is ``+`` when maximizing and ``-`` when minimizing (i.e., the lower
    confidence bound of the objective is used to find minima).
    """

    beta: jax.Array

    def __init__(
        self,
        beta: float | jax.Array = 4.0,
        maximize: bool = True,
        weights: jax.Array | npt.NDArray | None = None,
    ):
        """Initializes the upper confidence bound.

        Args:
            beta (float):
                Exploration parameter; larger values favor exploration.  The default
                ``4.0`` weights the posterior standard deviation by ``2``.
            maximize (bool):
                Whether to seek maxima (``True``) or minima (``False``).
            weights (jax.Array or numpy.ndarray, optional):
                Scalarization weights of shape ``(c,)``.  Required if ``c > 1``.
        """
        self.beta = jnp.asarray(beta, dtype=float)
        self.maximize = maximize
        self.weights = None if weights is None else jnp.asarray(weights, dtype=float)

    def prepare(self, posterior: Posterior) -> 'UpperConfidenceBound':
        self._validate(posterior.cdim)
        return self

    def __call__(self, x: jax.Array, posterior: Posterior) -> jax.Array:
        m, std = self._mean_and_std(x, posterior)
        return self._sign * m + jnp.sqrt(self.beta) * std


class _ImprovementAcquisition(_ScalarizedAcquisition):
    """Base class for acquisition functions based on improvement over an incumbent."""

    xi: jax.Array
    f_best: jax.Array | None

    def __init__(
        self,
        xi: float | jax.Array = 0.0,
        maximize: bool = True,
        weights: jax.Array | npt.NDArray | None = None,
        f_best: float | jax.Array | None = None,
    ):
        """Initializes the acquisition function.

        Args:
            xi (float):
                Minimum improvement over the incumbent; larger values favor
                exploration.
            maximize (bool):
                Whether to seek maxima (``True``) or minima (``False``).
            weights (jax.Array or numpy.ndarray, optional):
                Scalarization weights of shape ``(c,)``.  Required if ``c > 1``.
            f_best (float, optional):
                Incumbent best value.  If ``None``, :meth:`prepare` sets it to the
                best observed (scalarized) value.
        """
        self.xi = jnp.asarray(xi, dtype=float)
        self.maximize = maximize
        self.weights = None if weights is None else jnp.asarray(weights, dtype=float)
        self.f_best = None if f_best is None else jnp.asarray(f_best, dtype=float)

    def prepare(self, posterior: Posterior) -> '_ImprovementAcquisition':
        self._validate(posterior.cdim)
        if self.f_best is not None:
            return self

        y = self._scalarize_values(posterior.train_y)
        f_best = jnp.max(y) if self.maximize else jnp.min(y)
        return type(self)(
            xi=self.xi,
            maximize=self.maximize,
            weights=self.weights,
            f_best=f_best,
        )

    def _z_and_std(self, x: jax.Array, posterior: Posterior) -> tuple[jax.Array, jax.Array]:
        """Standardized improvement and standard deviation at ``x``."""
        if self.f_best is None:
            raise ValueError(
                f'{type(self).__name__}.f_best is unset; call prepare() first.'
            )
        m, std = self._mean_and_std(x, posterior)
        return (self._sign * (m - self.f_best) - self.xi) / std, std


class ExpectedImprovement(_ImprovementAcquisition):
    r"""Expected improvement (EI), computed in log space.

    Scores a candidate by the logarithm of

    .. math::

        \mathbb{E}\left[ (f(x) - f^* - \xi)_+ \mid \mathcal{D} \right]
        = \sigma_n(x) \, h(z),
        \qquad
        h(z) = \varphi(z) + z \Phi(z),
        \qquad
        z = \frac{\mu_n(x) - f^* - \xi}{\sigma_n(x)}

    (with signs flipped when minimizing).  Working in log space keeps values and
    gradients finite far from the incumbent, where EI itself underflows to zero; see
    `Ament et al. (2023) <https://doi.org/10.48550/arXiv.2310.20708>`_.
    """

    log_scale: ClassVar[bool] = True

    def __call__(self, x: jax.Array, posterior: Posterior) -> jax.Array:
        z, std = self._z_and_std(x, posterior)
        return jnp.log(std) + log_h(z)


class ProbabilityOfImprovement(_ImprovementAcquisition):
    r"""Probability of improvement (PI), computed in log space.

    Scores a candidate by

    .. math::

        \log \Pr\left[ f(x) > f^* + \xi \mid \mathcal{D} \right] = \log \Phi(z),
        \qquad
        z = \frac{\mu_n(x) - f^* - \xi}{\sigma_n(x)}

    (with signs flipped when minimizing).

    PI is strongly exploitative.  With ``xi = 0`` it can select (nearly) the same
    coordinate repeatedly in batch selection, since shrinking the posterior variance
    where :math:`\mu_n(x) > f^*` only increases PI; prefer ``xi > 0``.
    """

    log_scale: ClassVar[bool] = True

    def __call__(self, x: jax.Array, posterior: Posterior) -> jax.Array:
        z, _ = self._z_and_std(x, posterior)
        return norm.logcdf(z)


def log_h(z: jax.Array) -> jax.Array:
    r"""Numerically stable :math:`\log h(z)` for :math:`h(z) = \varphi(z) + z \Phi(z)`.

    Uses the direct formula for :math:`z > -1`, the Mills ratio
    :math:`\Phi(z) / \varphi(z)` for moderately negative :math:`z`, and an asymptotic
    series for very negative :math:`z`.  Each branch is evaluated at a safe
    placeholder argument where it is not selected, so that unused branches cannot
    produce NaN gradients.
    """
    z = jnp.asarray(z)
    t = _LOG_H_ASYMPTOTIC_THRESHOLD
    is_direct = z > -1.0
    is_tail = z <= t
    is_moderate = ~is_direct & ~is_tail

    # z > -1: no cancellation.
    z1 = jnp.where(is_direct, z, 0.0)
    direct = jnp.log(norm.pdf(z1) + z1 * norm.cdf(z1))

    # t < z <= -1: h(z) = phi(z) * (1 + z * Phi(z) / phi(z)).
    z2 = jnp.where(is_moderate, z, -2.0)
    log_pdf2 = norm.logpdf(z2)
    mills = jnp.exp(norm.logcdf(z2) - log_pdf2)
    moderate = log_pdf2 + jnp.log1p(z2 * mills)

    # z <= t: h(z) ~ phi(z) / z^2 * (1 - 3/z^2 + 15/z^4 - 105/z^6 + ...).
    z3 = jnp.where(is_tail, z, 2.0 * t)
    u = 1.0 / z3 ** 2
    series = 1.0 + u * (-3.0 + u * (15.0 + u * (-105.0 + u * (945.0 - u * 10395.0))))
    tail = norm.logpdf(z3) + jnp.log(u) + jnp.log(series)

    return jnp.where(is_direct, direct, jnp.where(is_moderate, moderate, tail))
