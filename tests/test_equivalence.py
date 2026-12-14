"""Tests of rnnbayes.equivalence: prior reproduction, the linear limit, the closed-form moments, the equivalent network.
"""
from math import comb

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rnnbayes import backward, equivalence, network, tasks
from rnnbayes.config import Config
from rnnbayes.network import φ


def _statistics(units: str, equivalence_name: str = "sur", task: str = "seq", g: float = 0.9, N: int = 10, P: int = 6):
    config = Config(N=N, P=P, P_test=4, T=4, g=g, units=units, task=task, equivalence=equivalence_name)
    data = tasks.make_data(config)
    ξ_all = jnp.concatenate([data.ξ, data.ξ_test])
    return config, ξ_all, equivalence.prior_statistics(ξ_all, config)


# ---------------------------------------------------------------- identities

@pytest.mark.parametrize("units, task, equivalence_name", [
    ("lin", "seq", "sur"), ("erf", "seq", "sur"), ("erf", "pulse", "sur"), ("relu", "seq", "sur"), ("erf", "hm", "sur"),
    ("lin", "seq", "old"), ("relu", "seq", "old"),          # old: exact only with sample-independent gains
])
def test_equivalence_reproduces_the_prior_output_covariance(units, task, equivalence_name):
    """At Q_v = I (Q = Q_0, the untrained network) K^φ equals the exact prior covariance C_φ (App. A.7)."""
    config, ξ_all, statistics = _statistics(units, equivalence_name, task)
    channels = equivalence.equivalence_channels(statistics, config)
    samples = np.arange(len(ξ_all))
    T = config.T
    exact = statistics.C_φ.reshape(len(samples) * T, len(samples) * T)
    np.testing.assert_allclose(equivalence.equivalence_kernel(jnp.eye(T), channels, samples, samples), exact,
                               rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("equivalence_name", ["sur", "old"])
def test_linear_units_give_the_linear_output_covariance(equivalence_name):
    """lin: K_res = 0, and K^φ(Q_v) = K_Q(Q_w) of Sec. III A, eq:SigmaQ with Q_w = B Q_v B^T, B_kj = binom(k,j) a^(k-j) g_tilde^j
    (App. A.7, linear limit)."""
    config, ξ_all, statistics = _statistics("lin", equivalence_name)
    assert np.max(np.abs(statistics.K_res)) < 1e-13
    T = config.T
    θ = 0.3 * np.random.default_rng(0).standard_normal(backward.n_θ(T))
    Q_v = backward.gain_free_covariance(jnp.array(θ), T)
    B = np.array([[comb(k, j) * config.a ** (k - j) * config.g_tilde ** j if j <= k else 0.0 for j in range(T)]
                  for k in range(T)])
    Q_w = B @ Q_v @ B.T
    G = np.array(statistics.G)
    K_Q = np.zeros((len(ξ_all), T, len(ξ_all), T))
    for t in range(T):
        for u in range(T):
            for s in range(t + 1):
                for r in range(u + 1):
                    K_Q[:, t, :, u] += Q_w[t - s, u - r] * G[:, s, :, r]

    samples = np.arange(len(ξ_all))
    channels = equivalence.equivalence_channels(statistics, config)
    np.testing.assert_allclose(equivalence.equivalence_kernel(Q_v, channels, samples, samples),
                               K_Q.reshape(len(samples) * T, -1), rtol=1e-12, atol=1e-13)


def test_erf_moments_match_gauss_hermite_quadrature():
    """φ0 = E φ(h), φ1 = E φ'(h) (Stein) and the arcsine kernel E φ(h) φ(h') vs 2-d Gauss-Hermite quadrature, 80 points
    (smooth integrand: converged to 1e-12)."""
    x, w = np.polynomial.hermite_e.hermegauss(80)
    w = w / w.sum()
    var_a, var_b, cov = 0.7, 1.3, 0.5
    L = np.linalg.cholesky(np.array([[var_a, cov], [cov, var_b]]))
    za, zb = np.meshgrid(x, x, indexing="ij")
    ha, hb = L[0, 0] * za, L[1, 0] * za + L[1, 1] * zb
    second = np.sum(np.outer(w, w) * np.array(φ(ha, "erf")) * np.array(φ(hb, "erf")))
    C_h = jnp.array([[var_a, cov], [cov, var_b]]).reshape(2, 1, 2, 1)
    assert abs(equivalence._second_moment(C_h, "erf")[0, 0, 1, 0] - second) < 1e-12
    φ0, φ1 = equivalence._mean_and_gain(jnp.array([[var_a]]), "erf")
    h = np.sqrt(var_a) * x
    slope = np.array(jax.vmap(jax.grad(lambda v: φ(v, "erf")))(jnp.array(h)))
    assert abs(φ0[0, 0]) < 1e-15 and abs(φ1[0, 0] - np.sum(w * slope)) < 1e-12


def test_relu_moments_match_adaptive_quadrature():
    """φ0 = sqrt(var/2π), φ1 = 1/2 and the arc-cosine kernel vs adaptive quadrature: given h_a > 0,
    E[relu(h_b) | h_a] = m Φ(m/s) + s ϕ(m/s) in closed form; the outer integral over h_a > 0 by scipy quad (1e-10)."""
    from scipy import integrate, stats
    var_a, var_b, cov = 0.7, 1.3, 0.5
    s = np.sqrt(var_b - cov ** 2 / var_a)                                    # conditional standard deviation of h_b

    def inner(h_a):
        m = cov / var_a * h_a                                                  # conditional mean of h_b
        return m * stats.norm.cdf(m / s) + s * stats.norm.pdf(m / s)

    density = lambda h_a: stats.norm.pdf(h_a, scale=np.sqrt(var_a))
    second = integrate.quad(lambda h_a: density(h_a) * h_a * inner(h_a), 0, np.inf, epsabs=1e-13)[0]
    mean = integrate.quad(lambda h_a: density(h_a) * h_a, 0, np.inf, epsabs=1e-13)[0]
    C_h = jnp.array([[var_a, cov], [cov, var_b]]).reshape(2, 1, 2, 1)
    assert abs(equivalence._second_moment(C_h, "relu")[0, 0, 1, 0] - second) < 1e-10
    φ0, φ1 = equivalence._mean_and_gain(jnp.array([[var_a]]), "relu")
    assert abs(φ0[0, 0] - mean) < 1e-10 and φ1[0, 0] == 0.5


def test_coefficients_with_constant_gains_are_binomial():
    """For φ1 = γ everywhere, b^{ts}_k = binom(t-s, k) a^(t-s-k) (g_tilde γ)^k, and 0 for s > t."""
    config = Config(T=5, g=0.8)
    γ = 0.6
    b = equivalence.propagator_coefficients(jnp.full((2, 5), γ), config)
    for t in range(5):
        for s in range(5):
            expected = [comb(t - s, k) * config.a ** (t - s - k) * (config.g_tilde * γ) ** k if s <= t and k <= t - s
                        else 0.0 for k in range(5)]
            np.testing.assert_allclose(b[1, t, s], expected, rtol=1e-14, atol=1e-16)


def test_equivalences_differ_away_from_the_prior():
    """The corrected and old variants agree at Q_v = I but not at a learned backward covariance (erf, inputs at every step)."""
    config, ξ_all, statistics = _statistics("erf", "sur")
    samples = np.arange(6)
    Q_v = backward.gain_free_covariance(jnp.array(0.4 * np.random.default_rng(1).standard_normal(10)), 4)
    old_config = Config(**{**config.__dict__, "equivalence": "old"})
    sur = equivalence.equivalence_kernel(Q_v, equivalence.equivalence_channels(statistics, config), samples, samples)
    old = equivalence.equivalence_kernel(Q_v, equivalence.equivalence_channels(statistics, old_config), samples, samples)
    assert np.max(np.abs(sur - old)) > 1e-3 * np.max(np.abs(sur))


def test_equivalent_network_of_linear_units_is_the_network():
    """φ0 = 0, φ1 = 1, ρ = 0: the equivalent network is the linear network itself (to 1e-12, same recursion)."""
    config = Config(N=30, P=6, T=5, g=0.9)
    weights = network.prior_weights(jax.random.PRNGKey(1), config.N, config.input_dimension)
    ξ = jax.random.normal(jax.random.PRNGKey(2), (6, 5, 30)) / np.sqrt(30)
    ones, zeros = jnp.ones((6, 5)), jnp.zeros((6, 5))
    activities = equivalence.equivalent_activities(weights, ξ, zeros, ones, jnp.zeros((6, 5, 30)), config)
    np.testing.assert_allclose(activities, network.activities(weights, ξ, config), atol=1e-12)


def test_equivalent_network_against_an_explicit_loop():
    """Gains, means and residuals entering as in Sec. V A, eq:gen-net, against a plain numpy loop (to 1e-12)."""
    config = Config(N=20, P=3, T=4, g=0.9)
    J, U, V = network.prior_weights(jax.random.PRNGKey(3), config.N, config.input_dimension)
    keys = jax.random.split(jax.random.PRNGKey(4), 4)
    ξ = jax.random.normal(keys[0], (3, 4, 20)) / np.sqrt(20)
    φ0, φ1 = 0.1 * jax.random.normal(keys[1], (3, 4)), jax.random.uniform(keys[2], (3, 4))
    ρ = 0.3 * jax.random.normal(keys[3], (3, 4, 20))
    new = equivalence.equivalent_activities(network.Weights(J, U, V), ξ, φ0, φ1, ρ, config)
    J, U, ξ, φ0, φ1, ρ = map(np.array, (J, U, ξ, φ0, φ1, ρ))
    h, activity, old = np.zeros((3, 20)), np.zeros((3, 20)), []
    for t in range(4):
        h = config.a * h + config.g_tilde * activity @ J.T / np.sqrt(20) + ξ[:, t] @ U.T
        activity = φ0[:, t, None] + φ1[:, t, None] * h + ρ[:, t]
        old.append(activity)
    np.testing.assert_allclose(new, np.stack(old, axis=1), atol=1e-12)


def test_residual_draws_have_the_covariance_K_res():
    """Empirical covariance over N = 40000 neurons against a 3 x 3 K_res (one of rank 2): within 0.04 (≈ 5 s.e.)."""
    A = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]])
    B = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.5]])                 # rank 2: PSD, not PD
    for K_res in (A, B):
        ρ = np.array(equivalence.residual_draws(jax.random.PRNGKey(0), jnp.array(K_res), 40000))
        assert np.max(np.abs(ρ @ ρ.T / 40000 - K_res)) < 0.04
