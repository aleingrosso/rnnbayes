"""Tests of rnnbayes.threshold: the Marchenko-Pastur law and the limits of the large-N energy."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rnnbayes import backward, tasks, theory, threshold
from rnnbayes.config import Config

CONFIG = Config(T=4, g=0.9, β=500.0)
c = jnp.array(tasks.teacher_filter("pulse", 4, 0.5))


def _θ(seed: int) -> jax.Array:
    return 0.3 * jax.random.normal(jax.random.PRNGKey(seed), (backward.n_θ(4),))


@pytest.mark.parametrize("α", [0.1, 0.5, 2.0, 8.0])
def test_marchenko_pastur_mass_and_mean(α):
    """Nonzero part: mass min(1, 1/α); mean eigenvalue of the Gram matrix tr G / P = 1. To 1e-12 (600 nodes)."""
    d, weights = threshold.marchenko_pastur_quadrature(α)
    assert np.isclose(weights.sum(), min(1.0, 1.0 / α), atol=1e-12)
    assert np.isclose(np.sum(weights * d), 1.0, atol=1e-12)


def test_large_N_energy_is_the_limit_of_the_finite_data_energy():
    """Ψ/N on one large data set (N = N0 = 1500, α = 0.6) against the Marchenko-Pastur average, compared as the
    difference between two backward covariances (the atom and the constants cancel). Fluctuations O(N^{-1/2}): tolerance 3%."""
    config = Config(N=1500, P=900, T=4, g=0.9, β=20.0, P_test=1, task="pulse")
    data = tasks.make_data(config)
    basis = theory.pulse_basis(jnp.array(data.ξ), jnp.array(data.y))
    Q_1, Q_2 = backward.backward_covariance(_θ(1), config), backward.backward_covariance(_θ(2), config)
    finite = (theory.pulse_energy(Q_1, basis, 20.0) - theory.pulse_energy(Q_2, basis, 20.0)) / config.N
    large_N = threshold.large_N_energy(Q_1, 0.6, 20.0, c) - threshold.large_N_energy(Q_2, 0.6, 20.0, c)
    assert abs(finite / large_N - 1) < 0.03


def test_high_temperature_limit():
    """At β -> 0 with α β = κ fixed, differences of Ψ/N between two backward covariances approach those of the limit (to 1e-3 at
    β = 1e-4: corrections are O(β) relative)."""
    κ, β = 6.0, 1e-4
    Q_1, Q_2 = backward.backward_covariance(_θ(1), CONFIG), backward.backward_covariance(_θ(2), CONFIG)
    full = threshold.large_N_energy(Q_1, κ / β, β, c) - threshold.large_N_energy(Q_2, κ / β, β, c)
    limit = threshold.high_temperature_energy(Q_1, κ, c) - threshold.high_temperature_energy(Q_2, κ, c)
    assert abs(full / limit - 1) < 1e-3


def test_zero_temperature_limit():
    """At β -> ∞ and α < 1 the same for the zero-temperature energy. The correction is O(1/β) (first order in the
    I/β of the blocks): checked as relative error < 1e-5 at β = 1e9, falling tenfold from β = 1e8 (within 5%)."""
    α = 0.3
    Q_1, Q_2 = backward.backward_covariance(_θ(1), CONFIG), backward.backward_covariance(_θ(2), CONFIG)
    limit = threshold.zero_temperature_energy(Q_1, α, c) - threshold.zero_temperature_energy(Q_2, α, c)

    def relative_error(β: float) -> float:
        full = threshold.large_N_energy(Q_1, α, β, c) - threshold.large_N_energy(Q_2, α, β, c)
        return float(abs(full / limit - 1))

    assert relative_error(1e9) < 1e-5
    assert np.isclose(relative_error(1e8) / relative_error(1e9), 10.0, rtol=0.05)


def test_thin_basis_moves_psi_by_a_constant_only():
    """P > N0: the thin basis drops P - N0 zero modes, each adding β|ỹ|^2 - T log β; the difference between two
    backward covariances is the same to 1e-9 relative (same algebra, P = 60 blocks against 30)."""
    config = Config(N=30, P=60, T=4, g=0.9, β=20.0, P_test=1, task="pulse")
    data = tasks.make_data(config)
    full = theory.pulse_basis(jnp.array(data.ξ), jnp.array(data.y))
    thin = threshold.thin_pulse_basis(jnp.array(data.ξ), jnp.array(data.y))
    assert thin.d.shape == (30,)
    Q_1, Q_2 = backward.backward_covariance(_θ(1), config), backward.backward_covariance(_θ(2), config)
    difference = lambda basis: theory.pulse_energy(Q_1, basis, 20.0) - theory.pulse_energy(Q_2, basis, 20.0)
    assert np.isclose(difference(thin), difference(full), rtol=1e-9)


def test_first_crossing_of_a_known_function():
    """radius(x) = sqrt(x / 2) crosses 1 at x = 2."""
    assert np.isclose(threshold.first_crossing(lambda x: np.sqrt(x / 2), np.geomspace(0.1, 10, 9)), 2.0, rtol=1e-9)
    assert np.isnan(threshold.first_crossing(lambda x: 0.5, np.geomspace(0.1, 10, 9)))


