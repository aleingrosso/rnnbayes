"""Tests of rnnbayes.theory: the three forms of Ψ agree, the predictions agree, the saddle point.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rnnbayes import backward, equivalence, tasks, theory
from rnnbayes.config import Config


def _linear_dense_K(θ, config, ξ_a, ξ_b):
    """The kernel K_Q of a linear network between two sets of inputs, through the Gaussian equivalence with lin units (= Sec. III A, eq:SigmaQ)."""
    ξ_all = jnp.concatenate([ξ_a, ξ_b])
    channels = equivalence.equivalence_channels(equivalence.prior_statistics(ξ_all, config), config)
    rows, columns = np.arange(len(ξ_a)), np.arange(len(ξ_a), len(ξ_all))
    Q_v = backward.gain_free_covariance(θ, config.T)
    return (equivalence.equivalence_kernel(Q_v, channels, rows, rows), equivalence.equivalence_kernel(Q_v, channels, columns, rows),
            jnp.diag(equivalence.equivalence_kernel(Q_v, channels, columns, columns)))


def _random_θ(T, seed=0):
    return 0.3 * jax.random.normal(jax.random.PRNGKey(seed), (backward.n_θ(T),))


# ---------------------------------------------------------------- identities

@pytest.mark.parametrize("task", ["pulse", "seq", "leak"])
def test_three_forms_of_the_energy_agree(task):
    """Dense Ψ(K_Q) = weight-space Ψ (Woodbury) = single-pulse Ψ (App. B.3, eq:fdpsi, pulse only), at a random θ."""
    config = Config(N=10, P=7, P_test=3, T=4, g=0.9, task=task)
    data = tasks.make_data(config)
    θ = _random_θ(4)
    K_train, _, _ = _linear_dense_K(θ, config, data.ξ, data.ξ_test)
    dense = theory.data_energy(K_train, data.y.ravel(), config.β)
    weight_space = theory.weight_space_energy(backward.covariance_factor(θ, config), theory.linear_moments(data.ξ, data.y),
                                              config.β)
    assert np.isclose(weight_space, dense, rtol=1e-11)
    if task == "pulse":
        pulse = theory.pulse_energy(backward.backward_covariance(θ, config), theory.pulse_basis(data.ξ, data.y), config.β)
        assert np.isclose(pulse, dense, rtol=1e-11)


def test_weight_space_prediction_equals_the_dense_prediction():
    config = Config(N=10, P=7, P_test=5, T=4, g=0.9, task="seq")
    data = tasks.make_data(config)
    θ = _random_θ(4, 1)
    K_train, K_cross, K_test = _linear_dense_K(θ, config, data.ξ, data.ξ_test)
    dense = theory.gp_prediction(K_train, K_cross, K_test, data.y.ravel(), data.y_test.ravel(), config.β)
    weight_space = theory.weight_space_prediction(backward.covariance_factor(θ, config), theory.linear_moments(data.ξ, data.y),
                                                  data.ξ_test, data.y_test, config.β)
    for new, reference in zip(weight_space, dense):
        np.testing.assert_allclose(new, reference, rtol=1e-10, atol=1e-12)


def test_weight_space_posterior_equals_the_dense_posterior():
    """Mean and full covariance on test inputs: weight space against K_test - K_x (K + I/β)^{-1} K_x^T (same algebra, 1e-10)."""
    config = Config(N=10, P=7, P_test=3, T=4, g=0.9, task="sine")
    data = tasks.make_data(config)
    θ = _random_θ(4, 2)
    ξ_all = jnp.concatenate([data.ξ, data.ξ_test])
    channels = equivalence.equivalence_channels(equivalence.prior_statistics(ξ_all, config), config)
    train, test = np.arange(config.P), np.arange(config.P, len(ξ_all))
    Q_v = backward.gain_free_covariance(θ, config.T)
    K_train, K_cross, K_test = (equivalence.equivalence_kernel(Q_v, channels, rows, columns)
                                for rows, columns in [(train, train), (test, train), (test, test)])
    K_noisy = K_train + jnp.eye(config.P * config.T) / config.β
    mean, covariance = theory.weight_space_posterior(backward.covariance_factor(θ, config),
                                                     theory.linear_moments(data.ξ, data.y), data.ξ_test, config.β)
    np.testing.assert_allclose(mean, K_cross @ jnp.linalg.solve(K_noisy, data.y.ravel()), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(covariance, K_test - K_cross @ jnp.linalg.solve(K_noisy, K_cross.T), rtol=1e-10, atol=1e-12)


def test_gp_prediction_interpolates_when_the_noise_vanishes():
    """With β -> ∞ and test points equal to training points, the mean returns the targets and the variance is 0."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6, 3))
    K, y = jnp.array(X @ X.T + np.eye(6)), jnp.array(rng.standard_normal(6))
    mean, variance, _ = theory.gp_prediction(K, K, jnp.diag(K), y, y, 1e12)
    np.testing.assert_allclose(mean, y, atol=1e-9)
    np.testing.assert_allclose(variance, 0.0, atol=1e-9)


@pytest.mark.parametrize("units, task", [("lin", "pulse"), ("lin", "seq"), ("erf", "seq")])
def test_saddle_point_is_stationary_and_below_the_prior(units, task):
    """At the saddle point |∇F| is small (L-BFGS-B tolerance) and F(θ*) <= F(0); the lazy error is the error at θ = 0."""
    config = Config(N=12, P=12, P_test=20, T=4, g=0.9, units=units, task=task)
    data = tasks.make_data(config)
    result = theory.solve(config, data)
    energy, predict = theory._energy_and_predictor(config, data)
    F = lambda θ: theory.free_energy(θ, config, energy)
    assert result.converged
    assert np.max(np.abs(jax.grad(F)(jnp.array(result.θ)))) < 1e-5
    assert result.F <= F(jnp.zeros(backward.n_θ(4))) + 1e-12
    assert np.isclose(result.test_error_lazy, predict(jnp.zeros(backward.n_θ(4))), rtol=1e-12)


def test_random_labels_are_refused():
    config = Config(N=10, P=5, task="random")
    with pytest.raises(ValueError, match="test targets"):
        theory.solve(config, tasks.make_data(config))


def test_pulse_prediction_equals_the_weight_space_and_dense_predictions():
    """The eigenbasis form of the single-pulse prediction against weight space and the dense GP (same algebra, 1e-11)."""
    config = Config(N=30, P=40, P_test=7, T=5, g=0.9, β=50.0, task="damped", dt=0.25)
    data = tasks.make_data(config)
    θ = 0.3 * jax.random.normal(jax.random.PRNGKey(0), (config.T * (config.T + 1) // 2,))
    Q = backward.backward_covariance(θ, config)
    pulse = theory.pulse_prediction(Q, theory.pulse_basis(data.ξ, data.y), data.ξ, data.ξ_test, data.y_test, config.β)
    weight_space = theory.weight_space_prediction(backward.covariance_factor(θ, config), theory.linear_moments(data.ξ, data.y),
                                                  data.ξ_test, data.y_test, config.β)
    G, G_cross = data.ξ[:, 0] @ data.ξ[:, 0].T, data.ξ_test[:, 0] @ data.ξ[:, 0].T
    dense = theory.gp_prediction(jnp.kron(G, Q), jnp.kron(G_cross, Q),
                                 jnp.kron(jnp.sum(data.ξ_test[:, 0] ** 2, axis=1), jnp.diag(Q)), data.y.ravel(),
                                 data.y_test.ravel(), config.β)
    for other in (weight_space, dense):
        for ours, theirs in zip(pulse, other):
            np.testing.assert_allclose(ours, theirs, atol=1e-11)


@pytest.mark.parametrize("units, task", [("lin", "pulse"), ("lin", "seq"), ("erf", "seq")])
def test_prediction_is_the_predictor_of_solve(units, task):
    """theory.prediction: its error is the test error that solve reports, at the
    saddle point and at θ = 0 (lazy); mean and variance have one entry per test output, variances >= 0."""
    config = Config(N=20, P=10, T=4, g=0.9, units=units, task=task, P_test=15)
    data = tasks.make_data(config)
    result = theory.solve(config, data)
    mean, variance, error = theory.prediction(config, data, jnp.array(result.θ))
    assert abs(error - result.test_error) < 1e-12
    assert abs(theory.prediction(config, data, jnp.zeros(backward.n_θ(4)))[2] - result.test_error_lazy) < 1e-12
    assert mean.shape == variance.shape == (15 * 4,)
    assert float(jnp.min(variance)) > -1e-10


# ---------------------------------------------------------------- single-pulse test error, App. B.3, eq:lin-eps

def _pulse_case(P: int, N: int = 20, seed: int = 0):
    """A single-pulse training set, its teacher (u, c) and a random backward covariance."""
    config = Config(N=N, P=P, P_test=5, T=4, β=50.0, task="pulse", seed=seed)
    data = tasks.make_data(config)
    θ = 0.4 * jax.random.normal(jax.random.PRNGKey(seed), (backward.n_θ(config.T),))
    u, c = tasks.teacher_vector(N), tasks.teacher_filter("pulse", config.T, config.dt)
    return config, data, backward.backward_covariance(θ, config), u, c


@pytest.mark.parametrize("P", [8, 35])
def test_pulse_test_error_is_the_average_over_test_pulses(P):
    """(eq:lin-eps) against a Monte Carlo average of the batch error over 10^5 fresh isotropic test pulses (P < N0 and
    P > N0, where N0 - r directions are unspanned). Tolerance: 4 standard errors of the Monte Carlo mean."""
    config, data, Q, u, c = _pulse_case(P)
    basis = theory.pulse_basis(data.ξ, data.y)
    analytic = theory.pulse_test_error(Q, basis, data.ξ, jnp.asarray(u), jnp.asarray(c), config.β)
    m = 100_000
    ξ_test = np.zeros((m, config.T, config.N))
    ξ_test[:, 0] = np.random.default_rng(99).standard_normal((m, config.N)) / np.sqrt(config.N)
    y_test = tasks.filtered_teacher(ξ_test, u, c)
    mean, variance, _ = theory.pulse_prediction(Q, basis, data.ξ, jnp.asarray(ξ_test), jnp.asarray(y_test), config.β)
    per_pulse = np.mean(((np.asarray(mean) - y_test.ravel()) ** 2 + np.asarray(variance)).reshape(m, config.T), axis=1)
    assert abs(analytic - per_pulse.mean()) < 4 * per_pulse.std() / np.sqrt(m)


def test_pulse_test_error_is_what_solve_reports():
    """solve and prediction report (eq:lin-eps) for the task "pulse", at the saddle point and at θ = 0."""
    config, data, _, u, c = _pulse_case(12)
    result = theory.solve(config, data)
    basis = theory.pulse_basis(data.ξ, data.y)
    for θ, reported in ((result.θ, result.test_error), (np.zeros(backward.n_θ(4)), result.test_error_lazy)):
        Q = backward.backward_covariance(jnp.array(θ), config)
        expected = theory.pulse_test_error(Q, basis, data.ξ, jnp.asarray(u), jnp.asarray(c), config.β)
        assert abs(reported - expected) < 1e-12
        assert abs(theory.prediction(config, data, jnp.array(θ))[2] - expected) < 1e-12


def test_pulse_test_error_uses_the_teacher_of_the_data():
    """With the teacher as drawn, solve's (eq:lin-eps) is computed with data.u (|u|^2/N0 = 1.27 here), not the normalized
    teacher: equal to pulse_test_error with data.u (same algebra, 1e-12), and different from it with the normalized u."""
    config = Config(N=100, P=60, P_test=5, T=4, β=50.0, task="pulse", teacher_norm="drawn", seed=2)
    data = tasks.make_data(config)
    result = theory.solve(config, data)
    Q = backward.backward_covariance(jnp.array(result.θ), config)
    basis, c = theory.pulse_basis(data.ξ, data.y), jnp.asarray(tasks.teacher_filter("pulse", 4, config.dt))
    with_data_teacher = theory.pulse_test_error(Q, basis, data.ξ, jnp.asarray(data.u), c, config.β)
    normalized = theory.pulse_test_error(Q, basis, data.ξ, jnp.asarray(tasks.teacher_vector(100)), c, config.β)
    assert abs(result.test_error - with_data_teacher) < 1e-12 * with_data_teacher
    assert abs(result.test_error - normalized) > 0.01 * normalized


def test_pulse_test_error_needs_the_teacher_of_the_data():
    config = Config(N=10, P=5, T=4, task="pulse")
    data = tasks.make_data(config)
    with pytest.raises(ValueError, match="needs the teacher vector of the data"):
        theory.solve(config, tasks.Data(data.ξ, data.y, data.ξ_test, data.y_test))


# ---------------------------------------------------------------- finite width

def test_finite_width_energy_is_the_saddle_objective_plus_the_prior_correction():
    """E(θ) - F(θ) = sum_{j=0}^{T-2} (j+1) log s_j + const (App. A.5), at random θ, for a linear task."""
    config = Config(N=30, P=20, T=4, g=0.9, β=50.0, task="seq")
    Ψ = theory.task_energy(config, tasks.make_data(config))
    differences = []
    for seed in range(4):
        θ = _random_θ(config.T, seed)
        correction = jnp.sum((jnp.arange(config.T - 1) + 1.0) * θ[1:config.T])
        differences.append(theory.finite_width_energy(θ, config, Ψ) - theory.free_energy(θ, config, Ψ) - correction)
    assert np.ptp(differences) < 1e-10 * np.max(np.abs(differences))


def test_task_energy_is_the_energy_of_solve():
    """task_energy is the Ψ that solve minimizes: F at the stored saddle point equals free_energy with it."""
    config = Config(N=30, P=20, T=4, g=0.9, β=50.0, task="pulse")
    data = tasks.make_data(config)
    result = theory.solve(config, data)
    F = theory.free_energy(jnp.array(result.θ), config, theory.task_energy(config, data))
    assert abs(F - result.F) < 1e-10 * abs(result.F)


def test_saddle_point_from_a_given_start():
    """Started at the minimum, L-BFGS-B stays there (gradient below its tolerance)."""
    config = Config(N=30, P=20, T=4, g=0.9, β=50.0, task="seq")
    data = tasks.make_data(config)
    result = theory.solve(config, data)
    Ψ = theory.task_energy(config, data)
    again = theory.saddle_point(lambda θ: theory.free_energy(θ, config, Ψ), backward.n_θ(config.T), start=result.θ)
    assert again.F <= result.F + 1e-9 * abs(result.F)
    np.testing.assert_allclose(again.θ, result.θ, atol=1e-5)


# ---------------------------------------------------------------- observed steps (sequential MNIST, App. D.1)

def test_dense_and_weight_space_forms_agree_on_the_observed_steps():
    """observed = "last": Ψ and the prediction of the weight-space form equal the dense GP restricted to the outputs
    μ T + (T - 1) (same algebra; 1e-11 and 1e-10)."""
    config = Config(N=10, P=7, P_test=5, T=4, g=0.9, task="seq", observed="last")
    data = tasks.make_data(config)
    θ = _random_θ(4, 3)
    ξ_all = jnp.concatenate([data.ξ, data.ξ_test])
    channels = equivalence.equivalence_channels(equivalence.prior_statistics(ξ_all, config), config)
    Q_v = backward.gain_free_covariance(θ, config.T)
    train, test = np.arange(config.P), np.arange(config.P, len(ξ_all))
    last_train, last_test = np.arange(config.P) * 4 + 3, np.arange(config.P_test) * 4 + 3
    K_of = lambda rows, columns, r, c: equivalence.equivalence_kernel(Q_v, channels, rows, columns)[np.ix_(r, c)]
    dense_Ψ = theory.data_energy(K_of(train, train, last_train, last_train), data.y[:, -1], config.β)
    moments = theory.linear_moments(data.ξ, data.y, config.observed_steps)
    L_Q = backward.covariance_factor(θ, config)
    assert np.isclose(theory.weight_space_energy(L_Q, moments, config.β), dense_Ψ, rtol=1e-11)
    dense = theory.gp_prediction(K_of(train, train, last_train, last_train), K_of(test, train, last_test, last_train),
                                 jnp.diag(K_of(test, test, last_test, last_test)), data.y[:, -1], data.y_test[:, -1],
                                 config.β)
    weight_space = theory.weight_space_prediction(L_Q, moments, data.ξ_test, data.y_test, config.β)
    for new, reference in zip(weight_space, dense):
        np.testing.assert_allclose(new, reference, rtol=1e-10, atol=1e-12)
    assert np.asarray(weight_space[0]).shape == (config.P_test,)


@pytest.mark.parametrize("units", ["lin", "erf"])
def test_task_energy_and_prediction_use_the_observed_steps(units):
    """The energy and the predictor of solve (weight space for lin, dense Gaussian equivalence for erf) are the dense GP on the
    observed outputs only (1e-10)."""
    config = Config(N=10, P=7, P_test=5, T=4, g=0.9, units=units, task="seq", observed="last")
    data = tasks.make_data(config)
    θ = _random_θ(4, 4)
    ξ_all = jnp.concatenate([data.ξ, data.ξ_test])
    channels = equivalence.equivalence_channels(equivalence.prior_statistics(ξ_all, config), config)
    Q_v = backward.gain_free_covariance(θ, config.T)
    train, test = np.arange(config.P), np.arange(config.P, len(ξ_all))
    last_train, last_test = np.arange(config.P) * 4 + 3, np.arange(config.P_test) * 4 + 3
    K_of = lambda rows, columns, r, c: equivalence.equivalence_kernel(Q_v, channels, rows, columns)[np.ix_(r, c)]
    K = K_of(train, train, last_train, last_train)
    assert np.isclose(theory.task_energy(config, data)(θ), theory.data_energy(K, data.y[:, -1], config.β), rtol=1e-10)
    mean, variance, error = theory.prediction(config, data, θ)
    reference = theory.gp_prediction(K, K_of(test, train, last_test, last_train), jnp.diag(K_of(test, test, last_test, last_test)),
                                     data.y[:, -1], data.y_test[:, -1], config.β)
    np.testing.assert_allclose(mean, reference[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(variance, reference[1], rtol=1e-10, atol=1e-12)
    assert np.isclose(error, reference[2], rtol=1e-10)


def test_single_pulse_form_refuses_partial_observation():
    config = Config(N=10, P=7, P_test=5, T=4, g=0.9, task="pulse", observed="last")
    with pytest.raises(ValueError, match="observed"):
        theory.task_energy(config, tasks.make_data(config))


