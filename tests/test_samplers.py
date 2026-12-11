"""Tests of rnnbayes.samplers: exact posteriors (Bayesian linear regression, a double well, an ill-conditioned Gaussian
with preconditioning) and a short chain on a network.

Statistical tolerances are 5 standard errors of the batch means (5 batches), so a correct sampler fails with
probability well below 1e-4 per check; the seeds are fixed, so the outcome is deterministic.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rnnbayes import network, samplers, tasks
from rnnbayes.config import Config


def _regression():
    """E(w) = β/2 |y - X w|^2 + |w|^2/2: Gaussian posterior with covariance (β X^T X + I)^{-1}, mean β C X^T y.
    Split into a pytree of two arrays, to exercise the tree code."""
    rng = np.random.default_rng(0)
    X, y, β = rng.standard_normal((12, 3)), rng.standard_normal(12), 2.0
    covariance = np.linalg.inv(β * X.T @ X + np.eye(3))
    mean = β * covariance @ X.T @ y

    def energy(x):
        w = jnp.concatenate([x["a"], x["b"]])
        return β / 2 * jnp.sum((y - X @ w) ** 2) + jnp.sum(w ** 2) / 2

    return jax.value_and_grad(energy), {"a": jnp.zeros(2), "b": jnp.zeros(1)}, mean, covariance


def _batch_check(samples: np.ndarray, expected: np.ndarray):
    """|mean of samples - expected| < 5 standard errors from 5 batch means (one entry per column)."""
    batches = np.array([b.mean(axis=0) for b in np.array_split(samples, 5)])
    error = batches.std(axis=0, ddof=1) / np.sqrt(5)
    assert np.all(np.abs(samples.mean(axis=0) - expected) < 5 * error + 1e-3), (samples.mean(axis=0), expected, error)


@pytest.mark.parametrize("sampler", ["mala", "hmc"])
def test_gaussian_posterior_of_a_linear_regression(sampler):
    """Mean and covariance of the samples agree with the exact Gaussian posterior."""
    energy_and_gradient, x0, mean, covariance = _regression()
    record = lambda x: jnp.concatenate([x["a"], x["b"]])
    if sampler == "mala":
        chain = samplers.run_mala(energy_and_gradient, x0, jax.random.PRNGKey(1), 30000, record, record_every=5,
                                  step_size=0.05)
    else:
        chain = samplers.run_hmc(energy_and_gradient, x0, jax.random.PRNGKey(1), 6000, record, record_every=1,
                                 n_leapfrog=5)

    w = np.array(chain.records)
    _batch_check(w, mean)
    centred = w - mean
    products = np.stack([centred[:, i] * centred[:, j] for i in range(3) for j in range(3)], axis=1)
    _batch_check(products, covariance.ravel())
    assert 0.4 < chain.acceptance < 0.9


@pytest.mark.parametrize("sampler", ["mala", "hmc"])
def test_double_well_against_quadrature(sampler):
    """E(x) = 2 (x^2 - 1)^2, a bimodal law: E[x^2] and E[x^4] from the chain vs quadrature on a fine grid."""
    energy_and_gradient = jax.value_and_grad(lambda x: 2 * jnp.sum((x ** 2 - 1) ** 2))
    grid = np.linspace(-4, 4, 200001)
    weights = np.exp(-2 * (grid ** 2 - 1) ** 2)
    weights /= weights.sum()
    exact = np.array([np.sum(weights * grid ** 2), np.sum(weights * grid ** 4)])
    record = lambda x: jnp.stack([x[0] ** 2, x[0] ** 4])
    if sampler == "mala":
        chain = samplers.run_mala(energy_and_gradient, jnp.zeros(1), jax.random.PRNGKey(2), 60000, record,
                                  record_every=5, step_size=0.1)
    else:
        chain = samplers.run_hmc(energy_and_gradient, jnp.zeros(1), jax.random.PRNGKey(2), 12000, record,
                                 record_every=1, n_leapfrog=8)

    _batch_check(np.array(chain.records), exact)


def test_map_start_reaches_the_posterior_mean_of_a_regression():
    """For a Gaussian posterior the mode is the mean; Adam from 0 reaches it to 1e-6 (stated, not tuned: lr 3e-2)."""
    energy_and_gradient, x0, mean, _ = _regression()
    x = samplers.map_start(energy_and_gradient, x0, n_steps=4000, learning_rate=3e-2)
    np.testing.assert_allclose(np.concatenate([x["a"], x["b"]]), mean, atol=1e-6)


def _ill_conditioned_gaussian():
    """E(x) = x^T H x / 2 in 5 dimensions, H with eigenvalues 1..1e4 in a random basis (condition number 1e4)."""
    rng = np.random.default_rng(7)
    basis, _ = np.linalg.qr(rng.standard_normal((5, 5)))
    H = basis @ np.diag(np.logspace(0, 4, 5)) @ basis.T
    return jax.value_and_grad(lambda x: x @ jnp.array(H) @ x / 2), H


@pytest.mark.parametrize("make", ["dense", "hessian"])
def test_the_preconditioners_are_inverse_pairs_with_covariance_H_inverse(make):
    """to_u(to_x(u)) = u, and the linear map L = ∂x/∂u has L L^T = C = H^{-1}."""
    _, H = _ill_conditioned_gaussian()
    if make == "dense":
        preconditioner = samplers.dense_preconditioner(jnp.array(np.linalg.inv(H)))
    else:
        preconditioner = samplers.hessian_preconditioner(jnp.array(H))

    u = jnp.array(np.random.default_rng(8).standard_normal(5))
    np.testing.assert_allclose(preconditioner.to_u(preconditioner.to_x(u)), u, rtol=1e-10, atol=1e-12)
    L = jax.jacfwd(preconditioner.to_x)(u)
    np.testing.assert_allclose(L @ L.T, np.linalg.inv(H), rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("sampler", ["mala", "hmc"])
def test_a_hessian_preconditioner_samples_an_ill_conditioned_gaussian(sampler):
    """With C = H^{-1} the whitened target is N(0, I): exact moments (covariance H^{-1}, entries 1e-4..1) and a step
    size of order one in u, where the unpreconditioned chain would need η ~ 1/λ_max(H) = 1e-4."""
    energy_and_gradient, H = _ill_conditioned_gaussian()
    covariance = np.linalg.inv(H)
    preconditioner = samplers.hessian_preconditioner(jnp.array(H))
    x0 = jnp.zeros(5)
    if sampler == "mala":
        chain = samplers.run_mala(energy_and_gradient, x0, jax.random.PRNGKey(9), 6000, lambda x: x, record_every=2,
                                  step_size=0.5, preconditioner=preconditioner)
    else:
        chain = samplers.run_hmc(energy_and_gradient, x0, jax.random.PRNGKey(9), 3000, lambda x: x, record_every=1,
                                 step_size=0.5, n_leapfrog=3, preconditioner=preconditioner)

    x = np.array(chain.records)
    # Whitened coordinates have unit variance, so the moment checks are on equal footing across the 1e4 spread.
    u = x @ np.linalg.cholesky(H)
    _batch_check(u, np.zeros(5))
    products = np.stack([u[:, i] * u[:, j] for i in range(5) for j in range(5)], axis=1)
    _batch_check(products, np.eye(5).ravel())
    assert chain.step_size > 0.1 and chain.final.shape == (5,)


def test_a_diagonal_preconditioner_on_a_pytree():
    """Scales = posterior standard deviations, given as a pytree like the state: exact mean and variances."""
    energy_and_gradient, x0, mean, covariance = _regression()
    σ = np.sqrt(np.diag(covariance))
    preconditioner = samplers.diagonal_preconditioner({"a": jnp.array(σ[:2]), "b": jnp.array(σ[2:])})
    record = lambda x: jnp.concatenate([x["a"], x["b"]])
    chain = samplers.run_mala(energy_and_gradient, x0, jax.random.PRNGKey(10), 20000, record, record_every=4,
                              step_size=0.3, preconditioner=preconditioner)
    w = np.array(chain.records)
    _batch_check(w, mean)
    _batch_check((w - mean) ** 2, np.diag(covariance))
    assert set(chain.final) == {"a", "b"}


def test_same_key_same_chain_and_the_burn_in_is_not_recorded():
    energy_and_gradient, x0, _, _ = _regression()
    run = lambda: samplers.run_mala(energy_and_gradient, x0, jax.random.PRNGKey(4), 600, lambda x: x["a"],
                                    record_every=7, burn_in=100, adapt_every=50)
    first, second = run(), run()
    assert np.array_equal(first.records, second.records) and first.step_size == second.step_size
    assert first.records.shape == (len(range(0, 500, 7)), 2)


@pytest.mark.parametrize("sampler", ["mala", "hmc"])
def test_a_short_chain_on_a_network(sampler):
    """Full-network posterior of a small erf network: the chain runs on Weights, records are finite, the training
    error falls from its prior value, and proposals are accepted."""
    config = Config(N=8, P=6, T=3, units="erf", task="seq")
    data = tasks.make_data(config)
    energy_and_gradient = lambda w: network.energy_and_gradient(w, data.ξ, data.y, config)
    x0 = network.prior_weights(jax.random.PRNGKey(5), config.N, config.input_dimension)
    training_error = lambda w: jnp.mean((network.outputs(w, data.ξ, config) - data.y) ** 2)
    run = samplers.run_mala if sampler == "mala" else samplers.run_hmc
    chain = run(energy_and_gradient, x0, jax.random.PRNGKey(6), 3000, training_error)
    assert np.all(np.isfinite(chain.records))
    assert np.mean(chain.records) < training_error(x0)
    assert 0.3 < chain.acceptance < 1.0                    # the chain moves (3000 steps are too few to settle η)


def test_chains_run_together_are_the_chains_run_alone():
    """run_hmc_chains from two starts and keys gives the chains run_hmc gives from each, on a small erf network:
    the same frozen step sizes, and records equal to rounding over a short run (1e-8; the vectorized arithmetic may
    differ in the last bits, which only a long run would amplify through the Metropolis test)."""
    config = Config(N=8, P=6, T=3, units="erf", task="seq")
    data = tasks.make_data(config)
    energy_and_gradient = jax.jit(lambda w: network.energy_and_gradient(w, data.ξ, data.y, config))
    x0s = [network.prior_weights(jax.random.PRNGKey(k), config.N, config.input_dimension) for k in (5, 7)]
    keys = [jax.random.PRNGKey(6), jax.random.PRNGKey(8)]
    record = lambda w: jnp.mean((network.outputs(w, data.ξ, config) - data.y) ** 2)
    settings = dict(n_steps=300, record=record, record_every=10, step_size=1e-2, n_leapfrog=5, adapt_every=20)
    together = samplers.run_hmc_chains(energy_and_gradient, x0s, keys, **settings)
    for chain, x0, key in zip(together, x0s, keys):
        alone = samplers.run_hmc(energy_and_gradient, x0, key, **settings)
        assert np.isclose(chain.step_size, alone.step_size, rtol=1e-8)
        np.testing.assert_allclose(chain.records, alone.records, rtol=1e-8)
        assert chain.acceptance == alone.acceptance


def test_chains_run_together_sample_the_regression_posterior():
    """Four chains run together, pooled: mean of the exact Gaussian posterior (5 standard errors of batch means)."""
    energy_and_gradient, x0, mean, _ = _regression()
    chains = samplers.run_hmc_chains(energy_and_gradient, [x0] * 4, list(jax.random.split(jax.random.PRNGKey(3), 4)),
                                     3000, lambda x: jnp.concatenate([x["a"], x["b"]]), record_every=1, n_leapfrog=5)
    for chain in chains:
        _batch_check(np.array(chain.records), mean)
        assert 0.4 < chain.acceptance < 0.9
