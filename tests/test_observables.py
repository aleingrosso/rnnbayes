"""Tests of rnnbayes.observables: identities (backward covariance of a network, learned eigenvalues, circular law, a planted outlier,
teacher poles as roots of the filter's recurrence, batch means)."""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rnnbayes import backward, network, observables, tasks, theory
from rnnbayes.config import Config


def _network(N=60, T=5, seed=0):
    config = Config(N=N, N0=N, T=T, g=0.9)
    return network.prior_weights(jax.random.PRNGKey(seed), N, N), config


# ---------------------------------------------------------------- sampled networks

def test_error_is_the_mean_squared_error_and_zero_on_its_own_outputs():
    weights, config = _network()
    ξ = jax.random.normal(jax.random.PRNGKey(1), (7, config.T, config.input_dimension)) / np.sqrt(config.input_dimension)
    y = network.outputs(weights, ξ, config)
    target = y + 0.1 * jax.random.normal(jax.random.PRNGKey(2), y.shape)
    assert observables.error(weights, ξ, y, config) == 0.0
    np.testing.assert_allclose(observables.error(weights, ξ, target, config), np.mean((np.array(y - target)) ** 2),
                               rtol=1e-14)


def test_network_backward_covariance_equals_the_one_of_its_arnoldi_coordinates():
    weights, config = _network()
    θ = backward.θ_from_network(weights, config)
    np.testing.assert_allclose(observables.network_backward_covariance(weights, config), backward.backward_covariance(θ, config), rtol=1e-11,
                               atol=1e-13)


def test_network_backward_covariance_refuses_several_readouts():
    weights, config = _network()
    with pytest.raises(ValueError, match="single readout"):
        observables.network_backward_covariance(weights._replace(V=jnp.ones((config.N, 2))), config)


def test_prior_spectrum_fills_the_unit_disc():
    """Circular law: mean |λ_J|^2 = 1/2 (up to 1/N), max |λ_J| close to 1, so no outliers at the default radius."""
    weights, _ = _network(N=400, seed=3)
    λ_J = observables.spectrum(weights.J)
    assert abs(np.mean(np.abs(λ_J) ** 2) - 0.5) < 0.03
    assert 0.9 < np.max(np.abs(λ_J)) < observables.OUTLIER_RADIUS
    assert observables.outliers(λ_J).size == 0


def test_a_planted_rank_one_outlier_is_found():
    """J / sqrt(N) = G / sqrt(N) + θ e e^T with θ = 1.6 > 1: one outlier at θ (Tao's outlier theorem), within O(N^-1/2)."""
    weights, _ = _network(N=400, seed=4)
    e = jnp.ones(400) / 20.0
    J = weights.J + 1.6 * np.sqrt(400) * jnp.outer(e, e)
    found = observables.outliers(observables.spectrum(J))
    assert found.size == 1 and abs(found[0] - 1.6) < 0.1


def test_outliers_are_sorted_by_modulus():
    λ_J = np.array([0.5, 1.3j, -2.0, 1.2, 0.1 + 0.1j])
    np.testing.assert_array_equal(observables.outliers(λ_J), np.array([-2.0, 1.3j, 1.2]))


# ---------------------------------------------------------------- theory side

def test_learned_eigenvalues_are_the_krylov_restriction_of_J():
    """eig H(θ)[:T-1, :T-1] = eigenvalues of J^T/sqrt(N) restricted to the orthonormalized span of V, ...,
    (J^T/√N)^{T-2} V, and = App. B.1, eq:lin-restr, on the gain-free backward covariance."""
    weights, config = _network(T=5, seed=5)
    T, N = config.T, config.N
    θ = backward.θ_from_network(weights, config)
    learned = np.sort_complex(np.array(observables.learned_eigenvalues(θ, T)))

    M = np.array(weights.J).T / np.sqrt(N)
    krylov = np.stack([np.linalg.matrix_power(M, k) @ np.array(weights.V) for k in range(T - 1)], axis=1)
    basis, _ = np.linalg.qr(krylov)
    restricted = np.sort_complex(np.linalg.eigvals(basis.T @ M @ basis))
    np.testing.assert_allclose(learned, restricted, atol=1e-12)

    Q_v = np.array(backward.gain_free_covariance(θ, T))
    equation_B1 = np.sort_complex(np.linalg.eigvals(np.linalg.solve(Q_v[:T - 1, :T - 1], Q_v[:T - 1, 1:])))
    np.testing.assert_allclose(learned, equation_B1, atol=1e-12)


def test_learned_eigenvalues_vanish_at_the_prior_mode():
    np.testing.assert_allclose(observables.learned_eigenvalues(jnp.zeros(backward.n_θ(4)), 4), 0.0, atol=1e-15)


@pytest.mark.parametrize("task", ["pulse", "slowint", "delay", "osc", "leak", "smooth"])
def test_teacher_poles_are_the_roots_of_the_filter_recurrence(task):
    """The filter c_k obeys the linear recurrence whose characteristic polynomial has the poles z = a + g_tilde λ_J."""
    config = Config(T=12, g=0.7, dt=0.3)
    λ_J = observables.teacher_eigenvalues(task, config)
    z = config.a + config.g_tilde * λ_J
    polynomial = np.poly(z)
    c = tasks.teacher_filter(task, config.T, config.dt)
    order = len(z)
    recurrence = [polynomial @ c[k:k + order + 1][::-1] for k in range(config.T - order)]
    np.testing.assert_allclose(recurrence, 0.0, atol=1e-14)


def test_teacher_eigenvalues_known_values_and_the_erf_gain():
    """By hand: g = 0.5 gives slowint 1.8, delay -2, osc -0.30 ± 2.94i; leak 0.708 at g = 0.9."""
    config = Config(g=0.5)
    assert np.allclose(observables.teacher_eigenvalues("slowint", config), 1.8)    # the old Table I
    assert np.allclose(observables.teacher_eigenvalues("delay", config), -2.0)
    np.testing.assert_allclose(observables.teacher_eigenvalues("osc", config), [-0.30 + 2.94j, -0.30 - 2.94j], atol=6e-3)
    assert np.isclose(observables.teacher_eigenvalues("leak", Config(g=0.9))[0].real, 0.708, atol=5e-4)
    np.testing.assert_allclose(observables.teacher_eigenvalues("delay", config, φ̄_1=0.8), -2.5)
    with pytest.raises(ValueError, match="no teacher filter"):
        observables.teacher_eigenvalues("random", config)


# ---------------------------------------------------------------- statistics

def test_batch_mean_of_independent_records():
    """Independent N(0, 1) records: the standard error estimates 1/sqrt(n) (within its chi-square spread)."""
    records = np.random.default_rng(6).standard_normal((5000, 3))
    mean, standard_error = observables.batch_mean(records, n_batches=10)
    assert mean.shape == (3,) and standard_error.shape == (3,)
    np.testing.assert_allclose(standard_error, 1 / np.sqrt(5000), rtol=0.6)
    assert np.all(np.abs(mean) < 5 * standard_error)
    with pytest.raises(ValueError, match="n_batches"):
        observables.batch_mean(records[:1])


def test_measured_gains_of_linear_and_weakly_driven_erf_units():
    """Linear units have gain 1 exactly; erf(sqrt(π) h / 2) has slope 1 at h = 0, so tiny inputs give gains 1 to
    O(h^2) (here < 1e-6)."""
    for units, scale, tolerance in (("lin", 1.0, 1e-12), ("erf", 1e-4, 1e-6)):
        config = Config(N=40, P=5, T=4, g=0.9, units=units)
        weights = network.prior_weights(jax.random.PRNGKey(2), config.N, config.input_dimension)
        ξ = scale * jax.random.normal(jax.random.PRNGKey(3), (5, 4, 40)) / np.sqrt(40)
        np.testing.assert_allclose(observables.measured_gains(weights, ξ, config), 1.0, atol=tolerance)


def test_smooth_teacher_poles():
    """The smooth teacher r^k cos(π k dt) has poles r e^{±iπ dt}, r = 0.85."""
    config = Config(dt=0.25, g=0.9, task="smooth")
    poles = 0.85 * np.exp(np.array([1j, -1j]) * np.pi * 0.25)
    np.testing.assert_allclose(observables.teacher_eigenvalues("smooth", config), (poles - config.a) / config.g_tilde)


def test_damped_teacher_poles_tend_to_the_continuum_pole():
    """Per-step poles e^{s dt} of s = -0.2 ± 1.5i map to (1 + s)/g as dt -> 0, with an O(dt) error."""
    continuum = (1 - 0.2 + 1.5j) / 0.9
    errors = [abs(observables.teacher_eigenvalues("damped", Config(dt=dt, g=0.9))[0] - continuum) for dt in (0.1, 0.01)]
    assert errors[1] < errors[0] / 9 and errors[1] < 0.02


def test_sine_filter_is_rebuilt_from_its_poles():
    """c_k = 1.5 (z^k - z̄^k) / 2i with z the upper pole, mapped back from J units by z = a + g_tilde λ_J."""
    config = Config(dt=0.25, g=0.9)
    z = config.a + config.g_tilde * observables.teacher_eigenvalues("sine", config)[0]
    k = np.arange(16)
    np.testing.assert_allclose(1.5 * np.imag(z ** k), tasks.teacher_filter("sine", 16, 0.25), atol=1e-14)


# ---------------------------------------------------------------- finite-width theory

def test_outlier_edge():
    assert observables.outlier_edge(200) == pytest.approx(1.1485, abs=1e-4)
    assert observables.outlier_edge(100) == pytest.approx(1.21, abs=1e-12)


def test_finite_width_sampler_agrees_with_importance_sampling_of_the_prior():
    """Mean of Q_v(θ) under the finite-N posterior exp(-E(θ)): MALA (4000 draws, batch-means error over 20 batches)
    against an independent exact reference, 400000 exact prior draws of θ weighted by exp(-Ψ/2) (self-normalized
    importance sampling, effective sample size ~1e5). Tiny linear single pulse (N = 8, T = 3, β = 4), where the
    posterior mean of Q_v[0, 0] is ~0.55 (prior: 1). Every entry within 4 combined standard errors."""
    config = Config(N=8, P=6, T=3, g=0.9, β=4.0, task="pulse", P_test=10)
    data = tasks.make_data(config)
    sample = observables.finite_width_θ(config, data, jax.random.PRNGKey(0), np.zeros(6), n_keep=4000, thin=5,
                                        burn_in=1000)
    assert 0.3 < sample.acceptance < 0.8
    Q_v = np.asarray(jax.vmap(lambda θ: backward.gain_free_covariance(θ, 3))(jnp.asarray(sample.θ)))
    mean, error = observables.batch_mean(Q_v, 20)

    Ψ = theory.task_energy(config, data)
    θ_prior = jax.vmap(lambda key: backward.sample_prior_θ(key, 8, 3))(jax.random.split(jax.random.PRNGKey(1), 400000))
    log_weights = -0.5 * np.asarray(jax.vmap(Ψ)(θ_prior))
    weights = np.exp(log_weights - log_weights.max())
    Q_v_prior = np.asarray(jax.vmap(lambda θ: backward.gain_free_covariance(θ, 3))(θ_prior))
    reference = np.einsum("n,nij->ij", weights, Q_v_prior) / weights.sum()
    reference_error = np.sqrt(np.einsum("n,nij->ij", weights ** 2, (Q_v_prior - reference) ** 2)) / weights.sum()
    assert abs(reference[0, 0] - 1.0) > 0.3                                  # the data move the posterior
    assert np.all(np.abs(mean - reference) < 4 * np.sqrt(error ** 2 + reference_error ** 2))


def test_finite_width_sampler_refuses_nonlinear_units():
    config = Config(N=8, P=6, T=3, units="erf", task="pulse", P_test=10)
    with pytest.raises(ValueError, match="linear units"):
        observables.finite_width_θ(config, tasks.make_data(config), jax.random.PRNGKey(0), np.zeros(6))


def test_finite_width_spectra_are_the_spectra_of_the_networks_given_theta():
    """Row i is spectrum(J) of network_given_θ(θ_i, fold_in(key, i)); 1e-10 (same algebra, eigenvalues sorted)."""
    N, T = 20, 4
    θ = np.stack([0.3 * np.random.default_rng(i).standard_normal(backward.n_θ(T)) for i in range(3)])
    key = jax.random.PRNGKey(5)
    spectra = observables.finite_width_spectra(θ, key, N, T)
    assert spectra.shape == (3, N)
    for i in range(3):
        J, _ = backward.network_given_θ(jnp.asarray(θ[i]), jax.random.fold_in(key, i), N, T)
        np.testing.assert_allclose(np.sort_complex(spectra[i]), np.sort_complex(np.asarray(observables.spectrum(J))),
                                   atol=1e-10)


# ---------------------------------------------------------------- observed steps, damped poles, rings

def test_error_with_the_last_step_observed():
    """observed = "last": the mean squared error over the last step only (1e-13)."""
    weights, config = _network()
    last = dataclasses.replace(config, observed="last")
    ξ = jax.random.normal(jax.random.PRNGKey(1), (7, config.T, config.input_dimension)) / np.sqrt(config.input_dimension)
    y = jax.random.normal(jax.random.PRNGKey(2), (7, config.T))
    residual = network.outputs(weights, ξ, config) - y
    assert np.isclose(observables.error(weights, ξ, y, last), np.mean(residual[:, -1] ** 2), rtol=1e-13)


def test_damped_single_pulse_poles_are_those_of_table_I():
    """Table I: the damped cosine 0.85^k cos(π k/2) has z = ±0.85i, λ_J = (z - a)/g_tilde = -1.11 ± 1.89i at
    g = 0.9 (by hand: -0.5/0.45 = -1.1111, 0.85/0.45 = 1.8889; 1e-12); the poles are roots of the filter recurrence."""
    config = Config(N=10, P=10, T=4, g=0.9, task="pulse", teacher_damping=0.85)
    poles = observables.teacher_eigenvalues("pulse", config)
    np.testing.assert_allclose(sorted(poles, key=lambda z: z.imag), [-1 / 0.9 - 0.85j / 0.45, -1 / 0.9 + 0.85j / 0.45],
                               rtol=1e-12)
    z = config.a + config.g_tilde * poles
    c = tasks.teacher_filter("pulse", 8, 0.5, 0.85)
    # c_{k+2} = (z1 + z2) c_{k+1} - z1 z2 c_k
    np.testing.assert_allclose(c[2:], np.real(z.sum()) * c[1:-1] - np.real(np.prod(z)) * c[:-2], atol=1e-14)


def _planted_spectra(n_networks=80, N=50, seed=0):
    """Bulk inside the unit disc, plus an isolated pair at 1.5 ± 0.5i (s.d. 0.01) in every network and a spread group
    around -1.6 (s.d. 0.2) in every network."""
    rng = np.random.default_rng(seed)
    bulk = np.sqrt(rng.uniform(0, 0.9, (n_networks, N - 6))) * np.exp(2j * np.pi * rng.uniform(size=(n_networks, N - 6)))
    pair = 1.5 + 0.5j + 0.01 * (rng.standard_normal(n_networks) + 1j * rng.standard_normal(n_networks))
    spread = -1.6 + 0.2 * (rng.standard_normal((n_networks, 4)) + 1j * rng.standard_normal((n_networks, 4)))
    return np.concatenate([bulk, pair[:, None], np.conj(pair)[:, None], spread], axis=1)


def test_outlier_groups_find_the_isolated_pair_and_the_spread_group():
    λ_J = _planted_spectra()
    groups = observables.outlier_groups(λ_J, 1.2)
    rings = sorted([g.center for g in groups if g.kind == "ring"], key=lambda z: z.imag)
    spread = [g for g in groups if g.kind == "spread"]
    assert len(rings) == 2 and len(spread) >= 1
    np.testing.assert_allclose(rings, [1.5 - 0.5j, 1.5 + 0.5j], atol=0.01)
    assert all(abs(g.center.real + 1.6) < 0.3 for g in spread)


def test_outliers_of_few_networks_are_not_drawn():
    """An isolated outlier present in fewer than RING_FRACTION of the networks is not a ring."""
    λ_J = _planted_spectra()[:, :-4]                                       # no spread group
    λ_J[5:, -2:] = 0.0                                                      # the pair in 5 of 80 networks only
    assert observables.outlier_groups(λ_J, 1.2) == []


def test_half_plane_means():
    λ_J = _planted_spectra()[:, :-4]
    upper, lower = observables.half_plane_means(λ_J, 1.2)
    np.testing.assert_allclose([upper, lower], [1.5 + 0.5j, 1.5 - 0.5j], atol=0.01)
    assert np.isnan(observables.half_plane_means(np.zeros((3, 4)), 1.2)[0])


def test_hessian_matrix_equals_jax_hessian():
    """Chunked forward-over-reverse Hessian against jax.hessian, n = 70 (two full chunks and a remainder; 1e-12)."""
    A = jax.random.normal(jax.random.PRNGKey(3), (70, 70))
    f = lambda x: jnp.sum(jnp.sin(x) * x ** 2) + (x @ A @ x) ** 2 / 100
    x = jax.random.normal(jax.random.PRNGKey(4), (70,))
    np.testing.assert_allclose(observables.hessian_matrix(f, x, chunk=32), jax.hessian(f)(x), rtol=1e-12, atol=1e-10)


def test_finite_width_sampler_accepts_nonlinear_units_with_the_gaussian_equivalence():
    """gaussian_equivalence=True: the erf network's θ law with the Ψ of the Gaussian equivalence runs (short chain, finite draws)."""
    config = Config(N=8, P=6, T=3, units="erf", task="seq", P_test=10)
    sample = observables.finite_width_θ(config, tasks.make_data(config), jax.random.PRNGKey(0), np.zeros(6), n_keep=3,
                                        thin=2, burn_in=10, gaussian_equivalence=True)
    assert np.asarray(sample.θ).shape == (3, 6) and np.all(np.isfinite(sample.θ))
