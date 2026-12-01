import collections
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import scipy.stats

import UncertainSCI.gp as gp


def _scalar_gp(D=1.0):
    """Builds a 1-d, scalar-valued, zero-mean Gaussian process."""
    mu = gp.mean.Affine(
        dim=1,
        cdim=1,
        a=jnp.zeros((1, 1)),
        b=0.0,
        a_is_static=True,
        b_is_static=True,
    )
    k = gp.kernel.Gaussian(dim=1, cdim=1, D=D * jnp.eye(1), D_is_static=True)
    return gp.GaussianProcess(dim=1, cdim=1, mu=mu, k=k, seed=0)


def _kronecker_gp():
    """Builds a 1-d, 2-channel, zero-mean Gaussian process with a Kronecker kernel."""
    mu = gp.mean.Affine(
        dim=1,
        cdim=2,
        a=jnp.zeros((2, 1)),
        b=jnp.zeros(2),
        a_is_static=True,
        b_is_static=True,
    )
    base = gp.kernel.Gaussian(dim=1, cdim=1, D=jnp.eye(1), D_is_static=True)
    k = gp.kernel.Kronecker(
        dim=1,
        cdim=2,
        k=base,
        C=jnp.array([[2.0, 0.3], [0.3, 1.5]]),
        C_is_static=True,
    )
    return gp.GaussianProcess(dim=1, cdim=2, mu=mu, k=k, seed=0)


class GaussianProcessTestCase(unittest.TestCase):
    """Performs basic tests for Gaussian process routines."""

    def setUp(self):
        self.longMessage = True

    def test_gaussian_kernel_uses_full_metric(self):
        """Tests that the Gaussian distance includes off-diagonal metric entries."""
        k = gp.kernel.Gaussian(
            dim=2,
            cdim=1,
            D=jnp.array([[2.0, 0.5], [0.5, 1.0]]),
            D_is_static=True,
        )
        x = jnp.array([[1.0, 1.0], [1.0, -1.0]])
        y = jnp.array([[0.0, 0.0]])
        expected = jnp.exp(-jnp.array([[4.0], [2.0]]))

        self.assertTrue(jnp.allclose(k(x, y), expected))

    def test_get_sample_point_optimizes_posterior_variance(self):
        """Tests posterior-variance sampling over an interval."""
        mu = gp.mean.Affine(
            dim=1,
            cdim=1,
            a=jnp.zeros((1, 1)),
            b=0.0,
            a_is_static=True,
            b_is_static=True,
        )
        k = gp.kernel.Gaussian(
            dim=1,
            cdim=1,
            D=jnp.eye(1),
            D_is_static=True,
        )
        g = gp.GaussianProcess(dim=1, cdim=1, mu=mu, k=k, seed=0)
        g.condition(
            jnp.array([[0.0]]),
            jnp.array([[0.0]]),
            1e-8,
        )

        x_start = jnp.array([0.25])
        x_sample = g.get_sample_point(
            x_start,
            ranges=jnp.array([[0.0], [2.0]]),
            n=100,
            optim_kwargs={'learning_rate': 0.05},
        )

        x_start = x_start.reshape((1, 1))
        start_variance = g.posterior_covariance(x_start, x_start)[0, 0]
        sample_variance = g.posterior_covariance(x_sample, x_sample)[0, 0]

        self.assertEqual(x_sample.shape, (1, 1))
        self.assertGreaterEqual(float(x_sample[0, 0]), 1.5)
        self.assertLessEqual(float(x_sample[0, 0]), 2.0 + 1e-6)
        self.assertGreater(float(sample_variance), float(start_variance))

    def test_get_sample_point_accepts_domain_predicate(self):
        """Tests posterior-variance sampling with a custom domain predicate."""
        mu = gp.mean.Affine(
            dim=1,
            cdim=1,
            a=jnp.zeros((1, 1)),
            b=0.0,
            a_is_static=True,
            b_is_static=True,
        )
        k = gp.kernel.Gaussian(
            dim=1,
            cdim=1,
            D=jnp.eye(1),
            D_is_static=True,
        )
        g = gp.GaussianProcess(dim=1, cdim=1, mu=mu, k=k, seed=0)
        g.condition(jnp.array([[0.0]]), jnp.array([[0.0]]), 1e-8)

        shapes = []

        def inside_domain(x):
            shapes.append(x.shape)
            return jnp.all((x >= 0.0) & (x <= 0.75))

        x_sample = g.get_sample_point(
            jnp.array([0.25]),
            inside_domain=inside_domain,
            n=100,
            optim_kwargs={'learning_rate': 0.05},
        )

        self.assertTrue(shapes)
        self.assertTrue(all(shape == (1, 1) for shape in shapes))
        self.assertGreater(float(x_sample[0, 0]), 0.25)
        self.assertLessEqual(float(x_sample[0, 0]), 0.75)

    def test_get_sample_point_requires_one_domain_specification(self):
        """Tests that domain specifications are mutually exclusive."""
        mu = gp.mean.Affine(
            dim=1,
            cdim=1,
            a=jnp.zeros((1, 1)),
            b=0.0,
            a_is_static=True,
            b_is_static=True,
        )
        k = gp.kernel.Gaussian(
            dim=1,
            cdim=1,
            D=jnp.eye(1),
            D_is_static=True,
        )
        g = gp.GaussianProcess(dim=1, cdim=1, mu=mu, k=k, seed=0)
        g.condition(jnp.array([[0.0]]), jnp.array([[0.0]]), 1e-8)

        with self.assertRaisesRegex(ValueError, 'exactly one'):
            g.get_sample_point(jnp.array([0.25]), n=1)
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            g.get_sample_point(
                jnp.array([0.25]),
                ranges=jnp.array([[0.0], [1.0]]),
                inside_domain=lambda x: True,
                n=1,
            )

    def test_batch_max_variance_selects_distinct_points_without_mutation(self):
        """Tests that batch selection returns distinct in-domain points and leaves the GP unchanged."""
        g = _scalar_gp()
        g.condition(jnp.array([[0.0]]), jnp.array([[0.0]]), 1e-8)
        train_x, train_s, factor = g.train_x, g.train_s, g.train_cov_factor

        x_sample = g.get_sample_point(
            jnp.linspace(0.0, 2.0, 9).reshape((-1, 1)),
            ranges=jnp.array([[0.0], [2.0]]),
            q=2,
            n=100,
            optim_kwargs={'learning_rate': 0.05},
        )

        self.assertEqual(x_sample.shape, (2, 1))
        self.assertTrue(jnp.all((x_sample >= 0.0) & (x_sample <= 2.0 + 1e-6)))
        self.assertGreater(float(jnp.abs(x_sample[0, 0] - x_sample[1, 0])), 0.5)
        self.assertIs(g.train_x, train_x)
        self.assertIs(g.train_s, train_s)
        self.assertIs(g.train_cov_factor, factor)

    def test_batch_max_variance_matches_sequential_conditioning(self):
        """Tests that greedy max-variance batches match conditioning on any observed value."""
        candidates = jnp.linspace(0.0, 2.0, 9).reshape((-1, 1))
        kwargs = {
            'ranges': jnp.array([[0.0], [2.0]]),
            'n': 50,
            'optim_kwargs': {'learning_rate': 0.02},
        }

        g = _scalar_gp()
        g.condition(jnp.array([[0.0], [0.6]]), jnp.array([[0.0], [1.0]]), 1e-2)
        batch = g.get_sample_point(candidates, q=2, **kwargs)

        first = g.get_sample_point(candidates, **kwargs)
        g.condition(
            jnp.concatenate((g.train_x, first)),
            jnp.array([[0.0], [1.0], [123.0]]),  # Arbitrary observed value.
            1e-2,
        )
        second = g.get_sample_point(candidates, **kwargs)

        self.assertTrue(jnp.allclose(batch[0], first[0], atol=1e-5))
        self.assertTrue(jnp.allclose(batch[1], second[0], atol=1e-4))

    def test_get_sample_point_ignores_out_of_domain_candidates(self):
        """Tests candidate filtering and validation of starting coordinates and q."""
        g = _scalar_gp()
        g.condition(jnp.array([[0.0]]), jnp.array([[0.0]]), 1e-8)
        ranges = jnp.array([[0.0], [1.0]])

        x_sample = g.get_sample_point(
            jnp.array([[5.0], [0.5], [-3.0]]), ranges=ranges, n=0
        )
        self.assertTrue(jnp.allclose(x_sample, jnp.array([[0.5]])))

        with self.assertRaisesRegex(ValueError, 'inside the domain'):
            g.get_sample_point(jnp.array([[5.0], [-3.0]]), ranges=ranges, n=1)
        with self.assertRaisesRegex(ValueError, 'q must be positive'):
            g.get_sample_point(jnp.array([0.5]), ranges=ranges, n=1, q=0)

    def _count_steps(self, g, **kwargs):
        """Runs get_sample_point, returning the selected point and the number of optimizer steps."""
        with mock.patch.object(
            gp.GaussianProcess,
            '_step_sample_point',
            wraps=gp.GaussianProcess._step_sample_point,
        ) as step:
            x_sample = g.get_sample_point(**kwargs)
        return x_sample, step.call_count

    def test_get_sample_point_stops_at_convergence(self):
        """Tests that optimization stops once posterior variance plateaus, and that rtol=None does not."""
        g = _scalar_gp()
        g.condition(jnp.array([[0.0]]), jnp.array([[0.0]]), 1e-8)
        kwargs = {
            'x': jnp.array([0.25]),
            'ranges': jnp.array([[0.0], [20.0]]),
            'optim_kwargs': {'learning_rate': 0.05},
        }

        # Posterior variance 1 - exp(-2 x^2) approaches its supremum 1 without attaining it.
        x_sample, steps = self._count_steps(g, n=5000, **kwargs)
        self.assertLess(steps, 200)
        self.assertGreater(float(g.posterior_covariance(x_sample, x_sample)[0, 0]), 0.98)

        _, steps = self._count_steps(g, n=300, rtol=None, **kwargs)
        self.assertEqual(steps, 300)

    def test_scalar_objective_acquisitions_converge(self):
        """Tests that UCB and EI converge early to the same point as a long optimization."""
        g = _scalar_gp(D=4.0)
        x_train = jnp.array([[0.0], [1.0], [2.0]])
        g.condition(x_train, jnp.sin(3.0 * x_train), 1e-4)
        kwargs = {
            'x': jnp.array([0.6]),
            'ranges': jnp.array([[0.0], [2.0]]),
            'n': 1000,
            'optim_kwargs': {'learning_rate': 0.01},
        }

        for acq in (gp.acquisition.UpperConfidenceBound(), gp.acquisition.ExpectedImprovement()):
            x_converged, steps = self._count_steps(g, acquisition=acq, **kwargs)
            x_long, _ = self._count_steps(g, acquisition=acq, rtol=None, **kwargs)
            self.assertLess(steps, 100)
            self.assertAlmostEqual(float(x_converged[0, 0]), float(x_long[0, 0]), delta=0.01)

    def test_has_converged_window_semantics(self):
        """Tests the windowed improvement criterion directly."""
        def converged(values, rtol=1e-2, atol=0.0, log_scale=False, window=3):
            history = collections.deque(values, maxlen=window + 1)
            return gp.GaussianProcess._has_converged(history, rtol, atol, log_scale)

        self.assertFalse(converged([1.0, 1.0, 1.0]))  # Window not yet full.
        self.assertTrue(converged([10.0, 10.0, 10.05, 10.09]))  # 0.9% gain.
        self.assertFalse(converged([10.0, 10.0, 10.05, 10.11]))  # 1.1% gain.
        self.assertTrue(converged([-10.0, -10.0, -9.95, -9.91]))  # Relative to |best|.

        # Log-scale values compare absolute differences (relative changes of exp(value)).
        self.assertTrue(converged([-50.0, -50.0, -49.995, -49.991], log_scale=True))
        self.assertFalse(converged([-50.0, -50.0, -49.98, -49.95], log_scale=True))  # ~5% gain in exp.
        self.assertTrue(converged([-50.0, -50.0, -49.98, -49.95]))  # 0.1% gain if not log-scale.

        # Values near zero rely on atol.
        self.assertFalse(converged([0.0, 0.0, 1e-9, 2e-9]))
        self.assertTrue(converged([0.0, 0.0, 1e-9, 2e-9], atol=1e-8))

        # Nothing converges while the best value is still -inf.
        self.assertFalse(converged([-np.inf, -np.inf, -np.inf, -np.inf]))
        self.assertFalse(converged([-np.inf, 1.0, 1.0, 1.0]))

    def test_get_sample_point_validates_convergence_arguments(self):
        """Tests validation of rtol, atol, and window."""
        g = _scalar_gp()
        g.condition(jnp.array([[0.0]]), jnp.array([[0.0]]), 1e-8)
        kwargs = {'x': jnp.array([0.5]), 'ranges': jnp.array([[0.0], [1.0]]), 'n': 1}

        for bad, message in (
            ({'rtol': -1.0}, 'rtol'),
            ({'rtol': float('nan')}, 'rtol'),
            ({'atol': -1.0}, 'atol'),
            ({'window': 0}, 'window'),
        ):
            with self.assertRaisesRegex(ValueError, message):
                g.get_sample_point(**kwargs, **bad)

    def test_upper_confidence_bound_without_exploration_follows_mean(self):
        """Tests that UCB with beta = 0 finds extrema of the posterior mean."""
        g = _scalar_gp(D=4.0)
        x_train = jnp.array([[0.0], [0.5], [1.0], [1.5], [2.0]])
        g.condition(x_train, jnp.sin(3.0 * x_train), 1e-4)

        x_grid = jnp.linspace(0.0, 2.0, 2001).reshape((-1, 1))
        mean = g.posterior_mean(x_grid)[:, 0]
        for maximize, best in ((True, jnp.argmax(mean)), (False, jnp.argmin(mean))):
            x_sample = g.get_sample_point(
                x_grid[::100],
                ranges=jnp.array([[0.0], [2.0]]),
                acquisition=gp.acquisition.UpperConfidenceBound(beta=0.0, maximize=maximize),
                n=200,
                optim_kwargs={'learning_rate': 0.01},
            )
            self.assertAlmostEqual(float(x_sample[0, 0]), float(x_grid[best, 0]), delta=0.02)

    def test_log_h_is_accurate_with_finite_gradients(self):
        """Tests the stable log h(z) = log(phi(z) + z Phi(z)) used by expected improvement."""
        z = np.linspace(-30.0, 5.0, 3501)
        expected = np.log(scipy.stats.norm.pdf(z) + z * scipy.stats.norm.cdf(z))
        actual = np.asarray(gp.acquisition.log_h(jnp.asarray(z, dtype=jnp.float32)))
        self.assertLess(np.max(np.abs(actual - expected)), 1e-3)

        # d/dz log h(z) = Phi(z) / h(z), including at branch boundaries.
        z = np.array([-30.0, -7.0, -1.0, 0.0, 3.0])
        expected = scipy.stats.norm.cdf(z) / (scipy.stats.norm.pdf(z) + z * scipy.stats.norm.cdf(z))
        actual = jax.vmap(jax.grad(gp.acquisition.log_h))(jnp.asarray(z, dtype=jnp.float32))
        self.assertTrue(np.allclose(actual, expected, rtol=1e-3))

        far = jax.vmap(jax.grad(gp.acquisition.log_h))(jnp.array([-1e4, -1e3, 1e3, 1e4]))
        self.assertTrue(jnp.all(jnp.isfinite(far)))

    def test_improvement_acquisitions_prepare_and_stay_finite(self):
        """Tests incumbent selection and finite log-space values far from the incumbent."""
        g = _scalar_gp(D=4.0)
        g.condition(jnp.array([[0.0], [1.0]]), jnp.array([[-1.0], [2.0]]), 1e-4)
        post = g.posterior()
        x_far = jnp.array([[0.0]])  # Posterior mean -1 << incumbent 2, with tiny variance.

        for cls in (gp.acquisition.ExpectedImprovement, gp.acquisition.ProbabilityOfImprovement):
            with self.assertRaisesRegex(ValueError, 'prepare'):
                cls()(x_far, post)

            self.assertEqual(float(cls().prepare(post).f_best), 2.0)
            self.assertEqual(float(cls(maximize=False).prepare(post).f_best), -1.0)
            self.assertEqual(float(cls(f_best=5.0).prepare(post).f_best), 5.0)

            acq = cls().prepare(post)
            value, grad = jax.value_and_grad(lambda x: acq(x, post))(x_far)
            self.assertTrue(jnp.isfinite(value))
            self.assertTrue(jnp.all(jnp.isfinite(grad)))

            x_sample = g.get_sample_point(
                jnp.linspace(0.0, 2.0, 9).reshape((-1, 1)),
                ranges=jnp.array([[0.0], [2.0]]),
                acquisition=cls(xi=0.05),
                q=2,
                n=50,
            )
            self.assertEqual(x_sample.shape, (2, 1))
            self.assertTrue(jnp.all(jnp.isfinite(x_sample)))

    def test_vector_outputs_require_weights_for_scalar_objectives(self):
        """Tests scalarization of vector-valued Gaussian processes."""
        g = _kronecker_gp()
        g.condition(
            jnp.array([[0.0], [1.0]]),
            jnp.array([[0.0, 1.0], [1.0, 0.0]]),
            1e-2,
        )
        kwargs = {'ranges': jnp.array([[0.0], [2.0]]), 'n': 10, 'q': 2}
        candidates = jnp.linspace(0.0, 2.0, 5).reshape((-1, 1))

        with self.assertRaisesRegex(ValueError, 'weights'):
            g.get_sample_point(candidates, acquisition=gp.acquisition.ExpectedImprovement(), **kwargs)
        with self.assertRaisesRegex(ValueError, 'shape'):
            g.get_sample_point(
                candidates,
                acquisition=gp.acquisition.UpperConfidenceBound(weights=jnp.ones(3)),
                **kwargs,
            )

        for acq in (
            gp.acquisition.MaximumVariance(),
            gp.acquisition.UpperConfidenceBound(weights=jnp.array([1.0, -1.0])),
            gp.acquisition.ExpectedImprovement(weights=jnp.array([0.5, 0.5])),
        ):
            x_sample = g.get_sample_point(candidates, acquisition=acq, **kwargs)
            self.assertEqual(x_sample.shape, (2, 1))

    def test_fantasy_noise_preserves_noise_structure(self):
        """Tests fantasy noise defaults and augmentation of every noise representation."""
        g = _kronecker_gp()
        x = jnp.array([[0.0], [1.0]])
        y = jnp.zeros((2, 2))

        # Scalar noise at or above the nugget stays scalar, keeping the Kronecker solve.
        g.condition(x, y, 1e-2)
        s_new = g._fantasy_noise()
        s = gp.GaussianProcess._augment_noise(g.train_s, 2, 2, s_new)
        self.assertEqual(s.shape, ())
        self.assertIsInstance(
            g.k.covariance_factor(jnp.concatenate((x, x[:1] + 0.5)), s),
            gp.kernel.KroneckerScalarNoiseFactor,
        )

        # Scalar noise below the nugget is floored and expanded.
        g.condition(x, y, 1e-8)
        s_new = g._fantasy_noise()
        self.assertAlmostEqual(float(s_new), g.nugget)
        s = gp.GaussianProcess._augment_noise(g.train_s, 2, 2, s_new)
        self.assertTrue(jnp.allclose(s, jnp.array([1e-8] * 4 + [g.nugget] * 2)))

        # Per-observation, flat, and full-matrix noise.
        s_obs = jnp.array([[1e-2, 2e-2], [3e-2, 4e-2]])
        for s_train in (s_obs, s_obs.reshape(-1), jnp.diag(s_obs.reshape(-1))):
            g.condition(x, y, s_train)
            s_new = g._fantasy_noise()
            self.assertAlmostEqual(float(s_new), 2.5e-2, places=6)
            s = gp.GaussianProcess._augment_noise(g.train_s, 2, 2, s_new)
            self.assertTrue(
                jnp.allclose(
                    gp.kernel.noise_as_matrix(s, 6, 3, 2),
                    jnp.diag(jnp.array([1e-2, 2e-2, 3e-2, 4e-2, 2.5e-2, 2.5e-2])),
                )
            )

    def test_kronecker_scalar_noise_factor_matches_dense_solve(self):
        """Tests Kronecker structured solves with scalar observation noise."""
        x = jnp.array([[0.0], [0.5], [1.0]])
        base = gp.kernel.Gaussian(
            dim=1,
            cdim=1,
            D=jnp.eye(1),
            D_is_static=True,
        )
        c = jnp.array([[2.0, 0.3], [0.3, 1.5]])
        k = gp.kernel.Kronecker(
            dim=1,
            cdim=2,
            k=base,
            C=c,
            C_is_static=True,
        )

        s = 1e-4
        factor = k.covariance_factor(x, s)
        dense_covariance = k(x, x) + s * jnp.eye(x.shape[0] * k.cdim)
        rhs = jnp.arange(x.shape[0] * k.cdim, dtype=float)

        dense_cholesky = jnp.linalg.cholesky(dense_covariance)
        dense_log_sqrt_det = jnp.sum(jnp.log(jnp.diag(dense_cholesky)))

        self.assertIsInstance(factor, gp.kernel.KroneckerScalarNoiseFactor)
        self.assertTrue(
            jnp.allclose(
                factor.solve(rhs),
                jnp.linalg.solve(dense_covariance, rhs),
                rtol=1e-4,
                atol=1e-4,
            )
        )
        self.assertAlmostEqual(
            float(factor.log_sqrt_det()),
            float(dense_log_sqrt_det),
            places=4,
        )

    def test_kronecker_posterior_handles_vector_outputs(self):
        """Tests posterior calculations for vector-valued Kronecker kernels."""
        mu = gp.mean.Affine(
            dim=1,
            cdim=2,
            a=jnp.zeros((2, 1)),
            b=jnp.zeros(2),
            a_is_static=True,
            b_is_static=True,
        )
        base = gp.kernel.Gaussian(
            dim=1,
            cdim=1,
            D=jnp.eye(1),
            D_is_static=True,
        )
        c = jnp.array([[2.0, 0.3], [0.3, 1.5]])
        k = gp.kernel.Kronecker(
            dim=1,
            cdim=2,
            k=base,
            C=c,
            C_is_static=True,
        )
        g = gp.GaussianProcess(dim=1, cdim=2, mu=mu, k=k, seed=0)
        x_train = jnp.array([[0.0], [0.5], [1.0]])
        y_train = jnp.array([[0.0, 1.0], [0.5, -0.5], [1.0, 0.25]])
        x_test = jnp.array([[0.25], [0.75]])

        g.condition(x_train, y_train, 1e-4)

        dense_covariance = k(x_train, x_train) + 1e-4 * jnp.eye(
            x_train.shape[0] * k.cdim
        )
        expected_mean = (
            k(x_test, x_train) @
            jnp.linalg.solve(dense_covariance, y_train.reshape(-1))
        ).reshape((x_test.shape[0], k.cdim))
        expected_covariance = (
            k(x_test, x_test) -
            k(x_test, x_train) @
            jnp.linalg.solve(dense_covariance, k(x_train, x_test))
        )

        self.assertIsInstance(g.train_cov_factor, gp.kernel.KroneckerScalarNoiseFactor)
        self.assertEqual(g.posterior_mean(x_test).shape, (2, 2))
        self.assertEqual(g.posterior_covariance(x_test, x_test).shape, (4, 4))
        self.assertTrue(
            jnp.allclose(g.posterior_mean(x_test), expected_mean, atol=1e-4)
        )
        self.assertTrue(
            jnp.allclose(
                g.posterior_covariance(x_test, x_test),
                expected_covariance,
                atol=1e-4,
            )
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
