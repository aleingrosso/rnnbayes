"""Tests of rnnbayes.network: paper identities of the dynamics and the energy, the gradient against finite differences.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rnnbayes import network
from rnnbayes.config import Config
from rnnbayes.network import Weights


def _small_problem(units: str = "lin", N: int = 12, N0: int = 7, P: int = 5, T: int = 4, seed: int = 0):
    """A config, weights from the prior, inputs ξ = x / sqrt(N0) and random targets."""
    config = Config(N=N, N0=N0, P=P, T=T, g=0.9, units=units)
    weights = network.prior_weights(jax.random.PRNGKey(seed), N, N0)
    rng = np.random.default_rng(seed)
    ξ = jnp.array(rng.standard_normal((P, T, N0)) / np.sqrt(N0))
    y = jnp.array(rng.standard_normal((P, T)))
    return config, weights, ξ, y


# ---------------------------------------------------------------- identities

def test_prior_weights_shapes_and_key():
    weights = network.prior_weights(jax.random.PRNGKey(3), 10, 6)
    assert (weights.J.shape, weights.U.shape, weights.V.shape) == ((10, 10), (10, 6), (10,))
    again = network.prior_weights(jax.random.PRNGKey(3), 10, 6)
    assert all(np.array_equal(w, w_again) for w, w_again in zip(weights, again))


def test_units():
    """erf(sqrt(π) h/2) has slope 1 at 0 like lin and saturates at +-1; relu is max(h, 0)."""
    h = jnp.linspace(-3.0, 3.0, 13)
    assert np.array_equal(network.φ(h, "lin"), h)
    assert np.isclose(jax.grad(lambda x: network.φ(x, "erf"))(0.0), 1.0, rtol=1e-14)
    assert abs(network.φ(jnp.array(10.0), "erf") - 1.0) < 1e-12
    assert np.array_equal(network.φ(h, "relu"), np.maximum(h, 0.0))
    with pytest.raises(ValueError, match="units must be one of"):
        network.φ(h, "tanh")


def test_first_step_and_single_pulse():
    """h(1) = U ξ(1) from h(0) = 0; for a linear network and a single pulse, h(t) = A^{t-1} U ξ(1) (PRX Sec. II, eq:euler)."""
    config, weights, ξ, _ = _small_problem("lin")
    ξ = ξ.at[:, 1:, :].set(0.0)
    h = network.activities(weights, ξ, config)
    A = network.propagator(weights.J, config)
    h1 = ξ[:, 0] @ weights.U.T
    for t in range(1, config.T + 1):
        np.testing.assert_allclose(h[:, t - 1], h1 @ np.linalg.matrix_power(A, t - 1).T, rtol=1e-12, atol=1e-13)


def test_linear_outputs_are_back_propagated_readouts():
    """y(t) = sum_{s<=t} w_{t-s} . U ξ(s) / sqrt(N), with w_k = (A^T)^k V (PRX Sec. III, eq:ydirect)."""
    config, weights, ξ, _ = _small_problem("lin")
    w = network.backward_readouts(weights, config)
    projections = ξ @ weights.U.T                                     # (P, T, N): U ξ(s)
    expected = np.zeros((config.P, config.T))
    for t in range(config.T):
        for s in range(t + 1):
            expected[:, t] += projections[:, s] @ w[t - s] / np.sqrt(config.N)
    np.testing.assert_allclose(network.outputs(weights, ξ, config), expected, rtol=1e-12, atol=1e-13)


def test_energy_at_a_perfect_fit_is_the_weight_norm():
    config, weights, ξ, _ = _small_problem("erf")
    y = network.outputs(weights, ξ, config)
    norm = sum(float(jnp.sum(w ** 2)) for w in weights)
    assert np.isclose(network.energy(weights, ξ, y, config), norm / 2, rtol=1e-13)


@pytest.mark.parametrize("units", ["lin", "erf", "relu"])
def test_gradient_matches_finite_differences(units):
    """Directional derivative of E along a random direction, central differences with step 1e-5 (error ~ 1e-10)."""
    config, weights, ξ, y = _small_problem(units)
    _, gradient = network.energy_and_gradient(weights, ξ, y, config)
    keys = jax.random.split(jax.random.PRNGKey(9), 3)
    direction = Weights(*(jax.random.normal(k, w.shape) for k, w in zip(keys, weights)))
    step = 1e-5
    shifted = lambda sign: Weights(*(w + sign * step * d for w, d in zip(weights, direction)))
    numerical = (network.energy(shifted(+1), ξ, y, config) - network.energy(shifted(-1), ξ, y, config)) / (2 * step)
    analytic = sum(jnp.sum(g * d) for g, d in zip(gradient, direction))
    assert abs(numerical - analytic) < 1e-6 * abs(analytic)


def test_activity_cost_gradient_matches_finite_differences():
    """With κ > 0 the energy gains κ sum |h|^2; same finite-difference check as above."""
    config, weights, ξ, y = _small_problem("erf")
    config = dataclasses.replace(config, κ=0.3)
    _, gradient = network.energy_and_gradient(weights, ξ, y, config)
    direction = Weights(*(jnp.ones_like(w) for w in weights))
    step = 1e-5
    shifted = lambda sign: Weights(*(w + sign * step * d for w, d in zip(weights, direction)))
    numerical = (network.energy(shifted(+1), ξ, y, config) - network.energy(shifted(-1), ξ, y, config)) / (2 * step)
    analytic = sum(jnp.sum(g * d) for g, d in zip(gradient, direction))
    assert abs(numerical - analytic) < 1e-6 * abs(analytic)


def test_several_readouts_are_independent_columns():
    """With V (N, D), output d and readout w_k[:, d] are those of the network with V[:, d] alone."""
    config, weights, ξ, _ = _small_problem("erf")
    several = weights._replace(V=network.prior_weights(jax.random.PRNGKey(5), config.N, config.input_dimension, D=3).V)
    y, w = network.outputs(several, ξ, config), network.backward_readouts(several, config)
    assert y.shape == (config.P, config.T, 3) and w.shape == (config.T, config.N, 3)
    for d in range(3):
        single = several._replace(V=several.V[:, d])
        np.testing.assert_allclose(y[..., d], network.outputs(single, ξ, config), rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(w[..., d], network.backward_readouts(single, config), rtol=1e-13, atol=1e-14)


def test_jit_with_static_config_gives_the_same_numbers():
    config, weights, ξ, y = _small_problem("erf")
    jitted = jax.jit(network.energy_and_gradient, static_argnames="config")
    value, gradient = network.energy_and_gradient(weights, ξ, y, config)
    value_jit, gradient_jit = jitted(weights, ξ, y, config=config)
    assert np.isclose(value, value_jit, rtol=1e-12)
    for g, g_jit in zip(gradient, gradient_jit):
        np.testing.assert_allclose(g, g_jit, rtol=1e-10, atol=1e-12)


def test_energy_with_the_last_step_observed():
    """observed = "last" (sequential MNIST, PRX App. D.1): only t = T enters the likelihood term,
    E_last = E_all - β/2 sum_{μ, t < T} (y - y*)^2 (1e-12)."""
    config, weights, ξ, y = _small_problem()
    last = dataclasses.replace(config, observed="last")
    residual = network.outputs(weights, ξ, config) - y
    E_all, E_last = network.energy(weights, ξ, y, config), network.energy(weights, ξ, y, last)
    expected = E_all - config.β / 2 * jnp.sum(residual[:, :-1] ** 2)
    assert np.isclose(E_last, expected, rtol=1e-12)
