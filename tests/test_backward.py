"""Tests of rnnbayes.backward: the Arnoldi coordinates, R = -𝒜(Q(θ)), the exact prior.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rnnbayes import backward, network
from rnnbayes.config import Config


def _random_θ(T: int, seed: int = 0, scale: float = 0.3) -> jnp.ndarray:
    return scale * jax.random.normal(jax.random.PRNGKey(seed), (backward.n_θ(T),))


# ---------------------------------------------------------------- identities

def test_hessenberg_structure():
    T = 5
    θ = _random_θ(T)
    h = backward.hessenberg(θ, T)
    assert backward.n_θ(T) == 15
    assert np.all(np.tril(h, k=-2) == 0) and np.all(h[:, T - 1] == 0)
    np.testing.assert_allclose(np.diag(h, k=-1), np.exp(θ[1:T]), rtol=1e-15)


@pytest.mark.parametrize("g", [1.0, 0.9, 0.5])
def test_theta_zero_is_the_untrained_backward_covariance(g):
    """Q(0) = Q_0 solves Q = Σ_0(Q) (Sec. III B, eq:K0; App. A.4, eq:freeSC), and R(0) = -𝒜(Q_0) = 0."""
    config = Config(T=5, g=g)
    Q_b = backward.backward_covariance(jnp.zeros(backward.n_θ(5)), config)
    np.testing.assert_allclose(backward._Σ_0(Q_b, config), Q_b, rtol=1e-13, atol=1e-15)
    assert backward.rate(jnp.zeros(15), 5) == 0.0
    assert abs(backward.covariance_cost(Q_b, config)) < 1e-10


@pytest.mark.parametrize("g", [1.0, 0.9, 0.5])
@pytest.mark.parametrize("T", [4, 5])
def test_rate_equals_the_cost_of_the_backward_covariance(g, T):
    """R(θ) = -𝒜(Q(θ)), Sec. III B, eq:costA and App. A.5. Tolerance 1e-15 cond(Q): 𝒜 in Q coordinates loses digits
    in proportion to the conditioning of Q (as in tests/test_math.py)."""
    config = Config(T=T, g=g)
    for seed in range(3):
        θ = _random_θ(T, seed)
        Q = backward.backward_covariance(θ, config)
        tolerance = 1e-15 * np.linalg.cond(Q) + 1e-14
        assert abs(backward.rate(θ, T) - backward.covariance_cost(Q, config)) < tolerance


def test_backward_covariance_of_a_network_from_its_arnoldi_coordinates():
    """backward_covariance(θ(J, V)) = w w^T / N with w_k = (A^T)^k V from network.backward_readouts (Sec. III, eq:ydirect; Sec. III A, eq:Qdef)."""
    config = Config(N=30, T=5, g=0.9)
    weights = network.prior_weights(jax.random.PRNGKey(1), 30, 30)
    w = network.backward_readouts(weights, config)
    θ = backward.θ_from_network(weights, config)
    np.testing.assert_allclose(backward.backward_covariance(θ, config), w @ w.T / 30, rtol=1e-12, atol=1e-14)


def test_arnoldi_refuses_several_readouts():
    weights = network.prior_weights(jax.random.PRNGKey(1), 10, 10, D=2)
    with pytest.raises(ValueError, match="single readout"):
        backward.θ_from_network(weights, Config(N=10, T=3))


def test_exact_prior_tends_to_the_rate():
    """-log p_N / N = R + sum_j ((j+1)/N) log s_j + constant (App. A.5)."""
    N, T = 40, 4
    differences = []
    for seed in range(4):
        θ = _random_θ(T, seed)
        correction = jnp.sum((jnp.arange(T - 1) + 1) / N * θ[1:T])
        differences.append(backward.neg_log_prior(θ, N, T) / N - backward.rate(θ, T) - correction)
    assert np.ptp(differences) < 1e-13


def test_prior_draws_have_the_chi_square_moments():
    """E v2 = 1, E N s_j^2 = N - j - 1, E N η^2 = 1; 4000 draws, 5 standard errors."""
    N, T, n = 20, 4, 4000
    thetas = jax.vmap(lambda key: backward.sample_prior_θ(key, N, T))(jax.random.split(jax.random.PRNGKey(0), n))
    v2, s2, η = np.exp(thetas[:, 0]), np.exp(2 * thetas[:, 1:T]), thetas[:, T:]
    assert abs(v2.mean() - 1) < 5 * np.sqrt(2 / N / n)
    for j in range(T - 1):
        assert abs(N * s2[:, j].mean() - (N - j - 1)) < 5 * np.sqrt(2 * (N - j - 1) / n)
    assert abs(N * np.mean(η ** 2) - 1) < 5 * np.sqrt(2 / η.size)


def test_arnoldi_of_prior_networks_has_the_same_law():
    """θ of networks drawn from the prior: E N s_j^2 = N - j - 1 (not N - j), 1000 networks, 5 standard errors."""
    N, n = 20, 1000
    config = Config(N=N, T=4)
    draw = lambda key: backward.θ_from_network(network.prior_weights(key, N, N), config)
    thetas = jax.vmap(draw)(jax.random.split(jax.random.PRNGKey(2), n))
    s2 = np.exp(2 * thetas[:, 1:4])
    for j in range(3):
        assert abs(N * s2[:, j].mean() - (N - j - 1)) < 5 * np.sqrt(2 * (N - j - 1) / n)


def test_backward_covariance_and_rate_are_differentiable_under_jit():
    config = Config(T=4, g=0.9)
    objective = jax.jit(jax.grad(lambda θ: backward.rate(θ, 4) + jnp.sum(backward.backward_covariance(θ, config))))
    assert np.all(np.isfinite(objective(_random_θ(4))))


# ---------------------------------------------------- the gain-free backward covariance of the Gaussian equivalence

def test_gain_free_covariance_of_a_network():
    """gain_free_covariance(θ(J, V)) = v v^T / N with v_k = (J^T / sqrt(N))^k V (a basis of the code, not used in the paper); Q_v(0) = I."""
    N, T = 30, 5
    config = Config(N=N, T=T, g=0.9)
    weights = network.prior_weights(jax.random.PRNGKey(4), N, N)
    v = [weights.V]
    for _ in range(T - 1):
        v.append(weights.J.T @ v[-1] / np.sqrt(N))

    v = jnp.stack(v)
    θ = backward.θ_from_network(weights, config)
    np.testing.assert_allclose(backward.gain_free_covariance(θ, T), v @ v.T / N, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(backward.gain_free_covariance(jnp.zeros(backward.n_θ(T)), T), np.eye(T), atol=1e-15)


@pytest.mark.parametrize("g", [1.0, 0.5])
def test_backward_covariance_is_the_binomial_transform_of_the_gain_free_covariance(g):
    """Q_w = B Q_v B^T with B_kj = binom(k, j) a^(k-j) g_tilde^j, since w_k = (a + g_tilde J^T/sqrt(N))^k V (not in the paper; at θ = 0, App. B.3, eq:app-K0binom)."""
    from math import comb
    config = Config(T=5, g=g)
    θ = _random_θ(5, 3)
    B = np.array([[comb(k, j) * config.a ** (k - j) * config.g_tilde ** j if j <= k else 0.0 for j in range(5)]
                  for k in range(5)])
    np.testing.assert_allclose(backward.backward_covariance(θ, config), B @ backward.gain_free_covariance(θ, 5) @ B.T, rtol=1e-13,
                               atol=1e-15)


def test_covariance_factor():
    """Q = R R^T with R lower triangular, R_kk = sqrt(v2) g_tilde^k s_0..s_{k-1} (the Cholesky factor; App. A.5)."""
    config = Config(T=5, g=0.9)
    θ = _random_θ(5, 6)
    R = backward.covariance_factor(θ, config)
    np.testing.assert_allclose(R @ R.T, backward.backward_covariance(θ, config), rtol=1e-14, atol=1e-16)
    assert np.all(np.triu(R, k=1) == 0)
    diagonal = np.exp(θ[0] / 2) * config.g_tilde ** np.arange(5) * np.concatenate([[1.0], np.cumprod(np.exp(θ[1:5]))])
    np.testing.assert_allclose(np.diag(R), diagonal, rtol=1e-13)


# ---------------------------------------------------------------- networks given θ

@pytest.mark.parametrize("T", [3, 5])
def test_network_given_theta_has_the_prescribed_readouts(T):
    """The Krylov vectors v_k = (J^T / sqrt(N))^k V of a network drawn given θ have the Gram matrix N Q_v(θ)
    (Q_v = gain_free_covariance), and Arnoldi gives back θ; same algebra, so 1e-10 relative."""
    N = 40
    θ = _random_θ(T, seed=3)
    J, V = backward.network_given_θ(θ, jax.random.PRNGKey(4), N, T)
    krylov = [V]
    for _ in range(T - 1):
        krylov.append(J.T @ krylov[-1] / np.sqrt(N))
    krylov = jnp.stack(krylov)                                                    # (T, N)
    Q_v = backward.gain_free_covariance(θ, T)
    np.testing.assert_allclose(krylov @ krylov.T, N * Q_v, rtol=1e-10, atol=1e-10 * N * np.max(np.abs(Q_v)))
    weights = network.Weights(J=J, U=jnp.zeros((N, 1)), V=V)
    np.testing.assert_allclose(backward.θ_from_network(weights, Config(N=N, T=T)), θ, rtol=1e-10, atol=1e-10)


def test_networks_given_prior_theta_are_prior_networks():
    """θ drawn from the prior, then the network given θ: a draw of the prior, so the entries of J and V have mean 0
    and variance 1. 200 networks of N = 30 (180000 entries of J, all independent under the prior): 5 standard errors."""
    N, T, n = 30, 4, 200
    keys = jax.random.split(jax.random.PRNGKey(7), 2 * n)
    draw = lambda key_θ, key_net: backward.network_given_θ(backward.sample_prior_θ(key_θ, N, T), key_net, N, T)
    J, V = jax.vmap(draw)(keys[:n], keys[n:])
    assert abs(np.mean(J)) < 5 / np.sqrt(J.size)
    assert abs(np.mean(J ** 2) - 1) < 5 * np.sqrt(2 / J.size)
    assert abs(np.mean(V ** 2) - 1) < 5 * np.sqrt(2 / V.size)
