"""Builds Gaussian processes."""

import collections
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np
import numpy.typing as npt
import scipy.spatial as spatial
import optax

from . import acquisition
from . import kernel
from . import mean
from . import posterior  # noqa: F401  (exposes gp.posterior as part of the public API)
from . import vis  # noqa: F401  (exposes gp.vis as part of the public API)

# Import members directly whose parent names would otherwise be clobbered.
from .acquisition import AcquisitionFunction, MaximumVariance
from .posterior import Posterior


DEFAULT_OPTIM = optax.adam
DEFAULT_OPTIM_KWARGS = {
    'learning_rate': 1e-2
}


class GaussianProcess:
    """A Gaussian process emulator.

    Builds a distribution on functions like

    .. math::

        f \\sim \\mathcal{GP}(\\mu, k)

    where :math:`f` is an unknown function, :math:`\\mu` is a mean function and
    :math:`k` is a positive definite covariance kernel.

    See `Gaussian Processes on Wikipedia <https://en.wikipedia.org/wiki/Gaussian_process>`_
    or `Kanagawa et al. (2018) <https://doi.org/10.48550/arXiv.1807.02582>`_ for more
    information.
    """

    dim: int
    cdim: int
    mu: mean.Mean
    k: kernel.Kernel

    nugget: float

    train_x: jax.Array
    train_y: jax.Array
    train_s: jax.Array
    train_cov_factor: kernel.CovarianceFactor

    seed: int
    key: jax.Array

    def __init__(
        self,
        dim: int,
        cdim: int,
        mu: mean.Mean,
        k: kernel.Kernel,
        nugget: float = 1e-3,
        seed: int | None = None
    ) -> None:
        """Initializes the Gaussian process.

        Args:
            dim (int):
                Dimension of the domain of unknown function :math:`f`.
            cdim (int):
                Dimension of the codomain of unknown function :math:`f`.
            mu (mean.Mean):
                Mean function of Gaussian process.
            k (kernel.Kernel):
                Covariance kernel of Gaussian process.
            nugget (float):
                Numerical nugget added in some methods for stability.
            seed (int, optional):
                Seed to initialize JAX PRNG.  Default initialized from
                :func:`numpy.random.randint`.
        """
        if mu.dim != dim:
            raise ValueError
        if k.dim != dim:
            raise ValueError
        if mu.cdim != cdim:
            raise ValueError
        if k.cdim != cdim:
            raise ValueError

        self.dim = dim
        self.cdim = cdim
        self.mu = mu
        self.k = k

        self.nugget = nugget

        if seed is None:
            self.seed = np.random.randint(0x00000000, 0xffffffff)
        else:
            self.seed = seed
        self.key = jax.random.key(self.seed)

    def condition(
        self,
        x: jax.Array | npt.NDArray,
        y: jax.Array | npt.NDArray,
        s: jax.Array | npt.NDArray | float | int
    ):
        """Conditions this Gaussian process on data ``(x, y, s)``.

        Here ``s`` is the variance of the observation pair ``(x, y)``.

        Args:
            x (jax.Array or numpy.ndarray):
                x coordinates.  Must have shape ``(n, d)`` where ``d`` is the dimension
                of the domain.
            y (jax.Array or numpy.ndarray):
                y coordinates.  Must have shape ``(n, c)`` where ``c`` is the dimension
                of the codomain.
            s (jax.Array, numpy.ndarray, float, or int):
                Covariances of ``(x, y)``.  If array-type, must have shape:

                    * ``()``
                    * ``(n, c)``
                    * ``(n * c)``
                    * ``(n * c, n * c)``

                where ``c`` is the dimension of the codomain.
        """
        self.validate_shapes(x, y, s)

        self.train_x = jnp.asarray(x)
        self.train_y = jnp.asarray(y)
        # TODO: Ensure integer inputs have an inexact dtype when traced by JAX.
        self.train_s = jnp.asarray(s)

        self.train_cov_factor = GaussianProcess._get_train_cov_factor(
            (self.mu, self.k),
            self.train_x,
            self.train_y,
            self.train_s
        )

    def add_point(self, x, y, s):
        raise NotImplementedError

    def posterior(self) -> Posterior:  # noqa: F811  (class-scope name; does not shadow gp.posterior submodule)
        """Returns an immutable snapshot of the current posterior.

        The snapshot is JAX-traceable and can be passed to acquisition functions
        (see :mod:`UncertainSCI.gp.acquisition`).
        """
        if not hasattr(self, 'train_x') or not hasattr(self, 'train_cov_factor'):
            raise ValueError('Gaussian process must be conditioned first.')

        return Posterior(
            mu=self.mu,
            k=self.k,
            train_x=self.train_x,
            train_y=self.train_y,
            train_cov_factor=self.train_cov_factor,
        )

    def validate_shapes(
        self,
        x: jax.Array | npt.NDArray,
        y: jax.Array | npt.NDArray,
        s: jax.Array | npt.NDArray | float | int
    ):
        """Validates shapes of arguments to various methods.

        Args:
            x (jax.Array or numpy.ndarray):
                x coordinates.  Must have shape ``(n, d)`` where ``d`` is the dimension
                of the domain.
            y (jax.Array or numpy.ndarray):
                y coordinates.  Must have shape ``(n, c)`` where ``c`` is the dimension
                of the codomain.
            s (jax.Array, numpy.ndarray, float, or int):
                Covariances of ``(x, y)``.  If array-type, must have shape:

                    * ``()``
                    * ``(n, c)``
                    * ``(n * c)``
                    * ``(n * c, n * c)``

                where ``c`` is the dimension of the codomain.
        """
        nx, _ = self.validate_input_shape(x)
        ny, _ = self.validate_output_shape(y)

        if nx != ny:
            raise ValueError

        s_shape = jnp.shape(s)
        if s_shape == ():
            return
        elif s_shape not in {
            (ny, self.cdim),
            (ny * self.cdim,),
            (ny * self.cdim, ny * self.cdim),
        }:
            raise ValueError

    def validate_input_shape(self, x: jax.Array | npt.NDArray) -> tuple[int, int]:
        """Validates shapes of input-type arguments to various methods (e.g., x values).

        Args:
            x (jax.Array or numpy.ndarray):
                x coordinates.  Must have shape ``(n, d)`` where ``d`` is the dimension
                of the domain.

        Returns:
            tuple[int, int]:
                A tuple of sizes like ``(n, d)``.
        """
        if x.ndim != 2:
            raise ValueError

        n, d = x.shape
        if x.shape[1] != self.dim:
            raise ValueError

        return n, d

    def validate_output_shape(self, y: jax.Array | npt.NDArray) -> tuple[int, int]:
        """Validates shapes of output-type arguments to various methods (e.g., y values).

        Args:
            y (jax.Array or numpy.ndarray):
                y coordinates.  Must have shape ``(n, c)`` where ``c`` is the dimension
                of the codomain.

        Returns:
            tuple[int, int]:
                A tuple of sizes like ``(n, c)``.
        """
        if y.ndim != 2:
            raise ValueError

        n, c = y.shape
        if c != self.cdim:
            raise ValueError

        return n, c

    def get_train_cov_factor(
        self,
        x: jax.Array | npt.NDArray,
        y: jax.Array | npt.NDArray,
        s: jax.Array | npt.NDArray | float | int
    ) -> kernel.CovarianceFactor:
        """Gets the training covariance factor associated with the data ``(x, y, s)``.

        Args:
            x (jax.Array or numpy.ndarray):
                x coordinates.  Must have shape ``(n, d)`` where ``d`` is the dimension
                of the domain.
            y (jax.Array or numpy.ndarray):
                y coordinates.  Must have shape ``(n, c)`` where ``c`` is the dimension
                of the codomain.
            s (jax.Array, numpy.ndarray, float, or int):
                Covariances of ``(x, y)``.  If array-type, must have shape:

                    * ``()``
                    * ``(n, c)``
                    * ``(n * c)``
                    * ``(n * c, n * c)``

                where ``c`` is the dimension of the codomain.
        """
        self.validate_shapes(x, y, s)

        x = jnp.asarray(x)
        y = jnp.asarray(y)
        # TODO: Ensure integer inputs have an inexact dtype when traced by JAX.
        s = jnp.asarray(s)

        return GaussianProcess._get_train_cov_factor((self.mu, self.k), x, y, s)

    # TODO: We may want to change the args for this function, but it's nice to maintain the same
    # signature as other core/mathematical routines.
    @staticmethod
    @jax.jit
    def _get_train_cov_factor(
        p: tuple[mean.Mean, kernel.Kernel],
        x: jax.Array,
        y: jax.Array,
        s: jax.Array
    ) -> kernel.CovarianceFactor:
        _, k = p
        return k.covariance_factor(x, s)

    def tune(
        self,
        n: int = 1000,
        optim=DEFAULT_OPTIM,
        optim_kwargs: dict = DEFAULT_OPTIM_KWARGS,
    ) -> jax.Array:
        """Tunes the mean and kernel hyperparameters by minimizing the hyperparameter loss.

        Args:
            n (int):
                Number of steps to take in optimization.
            optim (callable):
                Optax or Optax-style optimizer.
            optim_kwargs (dict):
                kwargs for ``optim``.

        Returns:
            jax.Array:
                The loss at each optimization step.
        """
        optim = optim(**optim_kwargs)
        optim_state = optim.init(eqx.filter((self.mu, self.k), eqx.is_inexact_array))

        losses = []
        for i in range(n):
            optim_state, (self.mu, self.k), loss = GaussianProcess._step_hyperparameters(
                optim,
                optim_state,
                (self.mu, self.k),
                self.train_x,
                self.train_y,
                self.train_s
            )
            losses.append(loss)

        self.train_cov_factor = GaussianProcess._get_train_cov_factor(
            (self.mu, self.k),
            self.train_x,
            self.train_y,
            self.train_s
        )

        return jnp.asarray(losses)

    @staticmethod
    @jax.jit(static_argnames=('optim',))
    def _step_hyperparameters(
        optim,
        optim_state,
        p: tuple[mean.Mean, kernel.Kernel],
        x: jax.Array,
        y: jax.Array,
        s: jax.Array
    ) -> tuple[jax.Array, tuple[mean.Mean, kernel.Kernel], jax.Array]:
        loss, grads = eqx.filter_value_and_grad(GaussianProcess._loss_hyperparameters)(p, x, y, s)
        updates, optim_state = optim.update(grads, optim_state, p)
        p = eqx.apply_updates(p, updates)
        return optim_state, p, loss

    def loss_hyperparameters(
        self,
        x: jax.Array | npt.NDArray,
        y: jax.Array | npt.NDArray,
        s: jax.Array | npt.NDArray | float | int
    ) -> jax.Array:
        """Computes the loss of the Gaussian process' prior given data ``(x, y, s)``.

        This is the negative log marginal likelihood of the Gaussian process given data
        ``(x, y, s)``, discarding constants.

        Args:
            x (jax.Array or numpy.ndarray):
                x coordinates.  Must have shape ``(n, d)`` where ``d`` is the dimension
                of the domain.
            y (jax.Array or numpy.ndarray):
                y coordinates.  Must have shape ``(n, c)`` where ``c`` is the dimension
                of the codomain.
            s (jax.Array, numpy.ndarray, float, or int):
                Covariances of ``(x, y)``.  If array-type, must have shape:

                    * ``()``
                    * ``(n, c)``
                    * ``(n * c)``
                    * ``(n * c, n * c)``

                where ``c`` is the dimension of the codomain.
        """
        self.validate_shapes(x, y, s)

        x = jnp.asarray(x)
        y = jnp.asarray(y)
        # TODO: Ensure integer inputs have an inexact dtype when traced by JAX.
        s = jnp.asarray(s)

        return GaussianProcess._loss_hyperparameters((self.mu, self.k), x, y, s)

    @staticmethod
    @jax.jit
    def _loss_hyperparameters(
        p: tuple[mean.Mean, kernel.Kernel],
        x: jax.Array,
        y: jax.Array,
        s: jax.Array
    ) -> jax.Array:
        mu, k = p
        d = (y - mu(x)).reshape(-1)
        cov_factor = GaussianProcess._get_train_cov_factor((mu, k), x, y, s)
        return (
            d.T @ cov_factor.solve(d) / 2 +
            cov_factor.log_sqrt_det()
        )

    @staticmethod
    def _make_domain_predicate(
        dim: int,
        hull: spatial.ConvexHull | None,
        ranges: jax.Array | npt.NDArray | None,
        inside_domain: Callable[[jax.Array], bool | jax.Array] | None,
        tol: float,
    ) -> Callable[[jax.Array], bool | jax.Array]:
        """Returns the domain inclusion predicate for :meth:`get_sample_point`.

        Validates the mutually exclusive domain specifications of
        :meth:`get_sample_point` and returns the corresponding inclusion
        predicate.
        """
        domain_specs = (hull, ranges, inside_domain)
        if sum(spec is not None for spec in domain_specs) != 1:
            raise ValueError(
                'Supply exactly one of hull, ranges, or inside_domain.'
            )

        if inside_domain is not None:
            domain_contains = inside_domain
        elif hull is not None:
            equations = jnp.asarray(hull.equations)

            def domain_contains(x_cand: jax.Array) -> jax.Array:
                return jnp.all(
                    x_cand @ equations[:, :-1].T + equations[:, -1] <= tol
                )
        else:
            ranges = jnp.asarray(ranges)
            if ranges.shape != (2, dim):
                raise ValueError(
                    f'ranges must have shape (2, {dim}).'
                )

            def domain_contains(x_cand: jax.Array) -> jax.Array:
                return jnp.all(
                    (x_cand >= ranges[0] - tol) &
                    (x_cand <= ranges[1] + tol)
                )

        return domain_contains

    def get_sample_point(
        self,
        x: jax.Array | npt.NDArray,
        hull: spatial.ConvexHull | None = None,
        ranges: jax.Array | npt.NDArray | None = None,
        tol: float = 1e-6,
        n: int = 1000,
        optim=DEFAULT_OPTIM,
        optim_kwargs: dict = DEFAULT_OPTIM_KWARGS,
        inside_domain: Callable[[jax.Array], bool | jax.Array] | None = None,
        acquisition: acquisition.AcquisitionFunction | None = None,
        q: int = 1,
        fantasy_noise: float | jax.Array | None = None,
        rtol: float | None = 1e-2,
        atol: float = 1e-8,
        window: int = 10,
    ) -> jax.Array:
        """Selects ``q`` sample coordinates by maximizing an acquisition function.

        For each of the ``q`` coordinates, the acquisition function is evaluated at
        every in-domain starting coordinate in ``x``.  The best of them is then
        refined by gradient-based optimization, and the best in-domain iterate is
        kept.  Optimization stops when it converges, when a step leaves the domain,
        or after ``n`` steps, whichever comes first.

        Optimization converges when the best acquisition value found so far improves
        by at most ``rtol * |best| + atol`` over the last ``window`` steps.  For
        acquisition functions whose scores are logarithms (``log_scale``, e.g.
        expected improvement), the improvement is instead compared with
        ``rtol + atol``, which bounds the relative improvement of the underlying
        quantity.

        When ``q > 1``, coordinates are selected greedily with the *Kriging Believer*
        heuristic.  After each selection the posterior is conditioned on a fantasized
        observation at that coordinate.  Its value is the current posterior mean and
        its variance is ``fantasy_noise``.  The fantasized observations are local to
        this call and this Gaussian process is not modified.

        Args:
            x (jax.Array or numpy.ndarray):
                Starting coordinate(s) for optimization: either a single coordinate
                of shape ``(d,)``, or candidates of shape ``(m, d)``.  Candidates
                outside the domain are ignored.
            hull (scipy.spatial.ConvexHull, optional):
                Convex hull of coordinate domain. Mutually exclusive with
                ``ranges`` and ``inside_domain``.
            ranges (jax.Array or numpy.ndarray, optional):
                Array of shape (2, dim) containing the lower and upper corners
                of the coordinate domain. Mutually exclusive with ``hull`` and
                ``inside_domain``.
            tol (float):
                Tolerance of the inclusion criterion constructed from ``hull``
                or ``ranges``.
            n (int):
                Maximum number of optimization steps per selected coordinate.
            optim (callable):
                Optax or Optax-style optimizer.
            optim_kwargs (dict):
                kwargs for ``optim``.
            inside_domain (callable, optional):
                Predicate that accepts a candidate array of shape ``(1, dim)``
                and returns whether it is in the coordinate domain. Mutually
                exclusive with ``hull`` and ``ranges``.
            acquisition (acquisition.AcquisitionFunction, optional):
                Acquisition function to maximize.  Default
                :class:`~UncertainSCI.gp.acquisition.MaximumVariance`.
            q (int):
                Number of coordinates to select, default ``1``.
            fantasy_noise (float, optional):
                Observation variance of fantasized observations when ``q > 1``.
                Default is the mean observation variance of the training data,
                floored at ``nugget``.
            rtol (float or None):
                Relative tolerance of the convergence criterion, default ``1e-2``.
                If ``None``, optimization always takes ``n`` steps (unless a step
                leaves the domain).
            atol (float):
                Absolute tolerance of the convergence criterion, default ``1e-8``.
            window (int):
                Number of steps over which improvement is measured, default ``10``.

        Returns:
            jax.Array:
                Selected coordinates of shape ``(q, d)``.
        """
        if not hasattr(self, 'train_x') or not hasattr(self, 'train_cov_factor'):
            raise ValueError('Gaussian process must be conditioned before sampling.')
        if q < 1:
            raise ValueError('q must be positive.')
        GaussianProcess._validate_convergence_args(rtol, atol, window)

        domain_contains = GaussianProcess._make_domain_predicate(
            self.dim, hull, ranges, inside_domain, tol
        )
        starts = self._validate_starts(x, domain_contains)

        if fantasy_noise is None:
            fantasy_noise = self._fantasy_noise()
        fantasy_noise = jnp.asarray(fantasy_noise, dtype=float)
        if fantasy_noise.ndim != 0:
            raise ValueError('fantasy_noise must be a scalar.')

        post = self.posterior()
        if acquisition is None:
            acquisition = MaximumVariance()
        acquisition = acquisition.prepare(post)

        optim = optim(**optim_kwargs)

        fantasy_x, fantasy_y, fantasy_s = self.train_x, self.train_y, self.train_s
        points = []
        for i in range(q):
            scores = GaussianProcess._score_candidates(acquisition, post, starts)
            x_start = starts[jnp.argmax(scores)].reshape((1, self.dim))
            x_star = GaussianProcess._maximize_acquisition(
                optim, acquisition, post, x_start, n, domain_contains, rtol, atol, window
            )
            points.append(x_star)

            if i == q - 1:
                break

            # Kriging Believer: observe the posterior mean, which leaves the posterior
            # mean unchanged and shrinks the posterior variance near x_star.
            fantasy_s = GaussianProcess._augment_noise(
                fantasy_s, fantasy_x.shape[0], self.cdim, fantasy_noise
            )
            fantasy_y = jnp.concatenate((fantasy_y, post.mean(x_star)))
            fantasy_x = jnp.concatenate((fantasy_x, x_star))
            post = Posterior(
                mu=self.mu,
                k=self.k,
                train_x=fantasy_x,
                train_y=fantasy_y,
                train_cov_factor=GaussianProcess._get_train_cov_factor(
                    (self.mu, self.k), fantasy_x, fantasy_y, fantasy_s
                ),
            )

        return jnp.concatenate(points)

    def _validate_starts(
        self,
        x: jax.Array | npt.NDArray,
        domain_contains: Callable[[jax.Array], bool | jax.Array],
    ) -> jax.Array:
        """Validates starting coordinates and returns those inside the domain as ``(m, d)``."""
        x = jnp.asarray(x)
        if not jnp.issubdtype(x.dtype, jnp.inexact):
            x = x.astype(jnp.float32)

        if x.ndim == 1:
            if x.shape != (self.dim,):
                raise ValueError
            x = x.reshape((1, self.dim))
        elif x.ndim != 2 or x.shape[1] != self.dim:
            raise ValueError

        inside = [bool(domain_contains(x[i:i + 1])) for i in range(x.shape[0])]
        if not any(inside):
            raise ValueError('No starting coordinate is inside the domain.')

        return x[np.asarray(inside)]

    def _fantasy_noise(self) -> jax.Array:
        """Returns the mean observation variance of the training data, floored at ``nugget``."""
        s = jnp.asarray(self.train_s, dtype=float)
        size = self.train_x.shape[0] * self.cdim
        if s.shape == (size, size):
            s = jnp.diag(s)
        return jnp.maximum(jnp.mean(s), self.nugget)

    @staticmethod
    def _augment_noise(
        s: jax.Array,
        n: int,
        cdim: int,
        s_new: jax.Array,
    ) -> jax.Array:
        """Appends isotropic noise ``s_new`` of one new observation to noise ``s`` of ``n``.

        Scalar noise stays scalar when ``s_new == s``, preserving structured
        factorizations such as :class:`~UncertainSCI.gp.kernel.KroneckerScalarNoiseFactor`.
        """
        size = n * cdim
        if s.ndim == 0:
            if bool(s == s_new):
                return s
            return jnp.concatenate((jnp.full(size, s), jnp.full(cdim, s_new)))
        if s.shape == (size, size):
            return jax.scipy.linalg.block_diag(s, s_new * jnp.eye(cdim))
        return jnp.concatenate((s.reshape(-1), jnp.full(cdim, s_new)))

    @staticmethod
    def _maximize_acquisition(
        optim,
        acq: AcquisitionFunction,
        post: Posterior,
        x: jax.Array,
        n: int,
        domain_contains: Callable[[jax.Array], bool | jax.Array],
        rtol: float | None = None,
        atol: float = 0.0,
        window: int = 1,
    ) -> jax.Array:
        """Maximizes ``acq`` from ``x``, returning the best in-domain iterate.

        See :meth:`get_sample_point` for the stopping criteria.
        """
        optim_state = optim.init(x)
        best_x, best_value = x, -jnp.inf
        history = collections.deque(maxlen=window + 1)  # Best values so far.

        for _ in range(n):
            optim_state, x_cand, value = GaussianProcess._step_sample_point(
                optim,
                optim_state,
                acq,
                post,
                x
            )
            if value > best_value:  # value is the acquisition at x, not x_cand.
                best_x, best_value = x, value

            history.append(float(best_value))
            if rtol is not None and GaussianProcess._has_converged(
                history, rtol, atol, acq.log_scale
            ):
                break

            if not domain_contains(x_cand):
                break
            x = x_cand
        else:
            # The final iterate has not been scored yet.
            value = GaussianProcess._score_candidates(acq, post, x)[0]
            if value > best_value:
                best_x = x

        return best_x

    @staticmethod
    def _validate_convergence_args(rtol: float | None, atol: float, window: int):
        """Validates the convergence arguments of :meth:`get_sample_point`."""
        if rtol is not None and not rtol >= 0:
            raise ValueError('rtol must be None or nonnegative.')
        if not atol >= 0:
            raise ValueError('atol must be nonnegative.')
        if window < 1:
            raise ValueError('window must be positive.')

    @staticmethod
    def _has_converged(
        history: collections.deque,
        rtol: float,
        atol: float,
        log_scale: bool,
    ) -> bool:
        """Tests whether the best value improved by at most a tolerance over a window.

        Args:
            history (collections.deque):
                Best values found so far, oldest first, with ``maxlen`` one more than
                the window length.
            rtol (float):
                Relative tolerance.  For ``log_scale`` values, absolute differences
                of logarithms are relative changes, so ``rtol`` is not scaled.
            atol (float):
                Absolute tolerance.
            log_scale (bool):
                Whether the values are logarithms.

        Returns:
            bool:
                ``False`` until the history is full; afterwards, whether
                ``history[-1] - history[0] <= rtol * scale + atol``.
        """
        if len(history) < history.maxlen:
            return False

        gain = history[-1] - history[0]
        scale = 1.0 if log_scale else abs(history[-1])
        return gain <= rtol * scale + atol

    @staticmethod
    @eqx.filter_jit
    def _score_candidates(
        acq: AcquisitionFunction,
        post: Posterior,
        x: jax.Array
    ) -> jax.Array:
        return jax.vmap(lambda xi: acq(xi.reshape((1, -1)), post))(x)

    @staticmethod
    @eqx.filter_jit
    def _step_sample_point(
        optim,
        optim_state,
        acq: AcquisitionFunction,
        post: Posterior,
        x: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        def loss_fn(x):
            return -acq(x, post)

        loss, grads = jax.value_and_grad(loss_fn)(x)
        updates, optim_state = optim.update(grads, optim_state, x)
        x = eqx.apply_updates(x, updates)
        return optim_state, x, -loss

    def prior_mean(self, x):
        """Evaluates the prior mean at ``x``.

        Args:
            x (jax.Array or numpy.ndarray):
                x coordinates.  Must have shape ``(n, d)`` where ``d`` is the dimension
                of the domain.
        """
        self.validate_input_shape(x)
        return self.mu(x)

    def prior_covariance(self, u, v):
        """Evaluates the prior covariance as :math:`k(\\texttt{u}, \\texttt{v})`.

        Args:
            u (jax.Array or numpy.ndarray):
                u coordinates.  Must have shape ``(nu, d)`` where ``d`` is the
                dimension of the domain.
            v (jax.Array or numpy.ndarray):
                v coordinates.  Must have shape ``(nv, d)`` where ``d`` is the
                dimension of the domain.
        """
        self.validate_input_shape(u)
        self.validate_input_shape(v)
        return self.k(u, v)

    def prior_realization(self, x: jax.Array | npt.NDArray, p: int = 1) -> jax.Array:
        """Produces ``p`` realizations of the prior at locations ``x``.

        Args:
            x (jax.Array or numpy.ndarray):
                x coordinates.  Must have shape ``(n, d)`` where ``d`` is the dimension
                of the domain.
            p (int, optional):
                Number of realizations to generate, default ``1``.

        Returns:
            jax.Array:
                Array of shape ``(n, c, p)`` where the first dimension corresponds to
                sampling coordinate, the second dimension corresponds to the output
                channel, and the third dimension stores the number of realizations.
        """
        self.key, key = jax.random.split(self.key)
        n, _ = self.validate_input_shape(x)

        L = jnp.linalg.cholesky(
            self.prior_covariance(x, x) + self.nugget * jnp.eye(n * self.cdim)
        )
        return (
            self.prior_mean(x).reshape(n, self.cdim, 1) +
            (L @ jax.random.normal(key, (n * self.cdim, p))).reshape(n, self.cdim, p)
        )

    def posterior_mean(self, x) -> jax.Array:
        """Evaluates the posterior mean at ``x``.

        Args:
            x (jax.Array or numpy.ndarray):
                x coordinates.  Must have shape ``(n, d)`` where ``d`` is the dimension
                of the domain.
        """
        self.validate_input_shape(x)
        return self.posterior().mean(x)

    def posterior_covariance(self, u, v) -> jax.Array:
        """Evaluates the posterior covariance at ``(u, v)``.

        Args:
            u (jax.Array or numpy.ndarray):
                u coordinates.  Must have shape ``(nu, d)`` where ``d`` is the
                dimension of the domain.
            v (jax.Array or numpy.ndarray):
                v coordinates.  Must have shape ``(nv, d)`` where ``d`` is the
                dimension of the domain.
        """
        self.validate_input_shape(u)
        self.validate_input_shape(v)
        return self.posterior().covariance(u, v)

    def posterior_realization(self, x: jax.Array | npt.NDArray, p: int = 1) -> jax.Array:
        """Produces ``p`` realizations of the posterior at locations ``x``.

        Args:
            x (jax.Array or numpy.ndarray):
                x coordinates.  Must have shape ``(n, d)`` where ``d`` is the dimension
                of the domain.
            p (int, optional):
                Number of realizations to generate, default ``1``.

        Returns:
            jax.Array:
                Array of shape ``(n, c, p)`` where the first dimension corresponds to
                sampling coordinate, the second dimension corresponds to the output
                channel, and the third dimension stores the number of realizations.
        """
        self.key, key = jax.random.split(self.key)
        n, _ = self.validate_input_shape(x)

        L = jnp.linalg.cholesky(
            self.posterior_covariance(x, x) + self.nugget * jnp.eye(n * self.cdim)
        )
        return (
            self.posterior_mean(x).reshape(n, self.cdim, 1) +
            (L @ jax.random.normal(key, (n * self.cdim, p))).reshape(n, self.cdim, p)
        )
