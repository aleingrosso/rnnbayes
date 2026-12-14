"""The theory: the saddle point of the free energy over the backward covariance, and the Gaussian-process prediction it implies.

Free energy per training set (Sec. III A, eq:ZQ; Sec. III B, eq:summary; θ the Arnoldi coordinates of `backward`, not the paper's θ = (J, U, V)):

    F(θ) = N R(θ) + Ψ(θ)/2,    R = -𝒜 (the rate),    Ψ = y⋆^T (K_Q + I/β)^{-1} y⋆ + log det(K_Q + I/β),

minimized over θ. The kernel K_Q, Q = Q(θ), is the covariance of the training outputs that are compared with a target: every step,
or only the last one for Config.observed = "last" (sequential MNIST, App. D.1), and the test error is averaged
over the same steps. Three exact forms of Ψ are used, chosen by `solve`:

    dense         nonlinear units: K_Q = K^φ(Q_v(θ)) of the Gaussian equivalence (`equivalence`), a (PT, PT) Cholesky.
    weight space  linear units: K_Q = X X^T with X[(μ t), (i, m)] = sum_{s<=t} (L_Q)_{t-s, m} ξ^μ_i(s),
                  Q = L_Q L_Q^T (`backward.covariance_factor`), so by
                  Woodbury Ψ = β|y|^2 - β^2 z^T H^{-1} z + log det H - PT log β, z = X^T y, H = I + β X^T X
                  ((N0 T, N0 T): cost independent of P; App. F, which evaluates the task energy exactly in the
                  space of the input weights, with matrices of size N0 T instead of PT).
    pulse         linear units, single input pulse: K_Q = G ⊗ Q, and in the eigenbasis of the Gram matrix G
                  Ψ = sum_i [ỹ_i^T (d_i Q + I/β)^{-1} ỹ_i + log det(d_i Q + I/β)]          (App. B.3, eq:fdpsi).

The prediction on test sequences is the posterior of the Gaussian process with the saddle-point kernel: mean
K⋆ (K_Q + I/β)^{-1} y⋆, variance diag(K⋆⋆ - K⋆ (K_Q + I/β)^{-1} K⋆^T) (App. B.3, eq:lin-pred), and the test error ε_test (Sec. II, eq:eps; App. B.3, eq:lin-eps-def) is the
mean squared error of the mean plus the mean variance. For the single pulse with its cosine teacher (task "pulse")
the test error is instead the analytic average over isotropic test pulses, App. B.3, eq:lin-eps (`pulse_test_error`), as in
the paper, with the teacher vector of the data (Data.u); the test pulses then serve only the predicted outputs. The "lazy" error is the same at θ = 0, Q = Q_0: the
infinite-width limit.

Deliberately not here: sampling the network (`samplers`), spectra and other observables (`observables`), files.

Public, in reading order:
    TheoryResult          θ at the saddle point, free energy, test errors
    solve                 Config, Data -> TheoryResult
    free_energy           F(θ) = N R(θ) + Ψ(θ)/2
    task_energy           θ -> Ψ(θ) on the training set, in the form `solve` uses
    finite_width_energy   E(θ) = -log p_N(θ) + Ψ(θ)/2, the exact negative log posterior of θ of a linear network
    SaddlePoint           θ, F and convergence of the minimum
    saddle_point          minimize F over θ (L-BFGS-B from θ = 0 or a given start, optional random starts)
    data_energy           dense Ψ from the kernel K_Q
    LinearMoments         the input moments of the weight-space form
    linear_moments        M = sum_μ ξ ξ^T, b = sum_μ ξ y, |y|^2
    weight_space_energy   Ψ of a linear network from the covariance factor L_Q(θ)
    PulseBasis            Gram eigenvalues and rotated targets
    pulse_basis           eigenbasis of the single-pulse Gram matrix
    pulse_energy          Ψ of a linear network on a single pulse
    pulse_prediction      mean, variance and test error of a linear network on single pulses, in the same eigenbasis
    pulse_test_error      ε_test of a linear network averaged analytically over isotropic test pulses (App. B.3, eq:lin-eps)
    gp_prediction         mean, variance and test error from covariance blocks
    weight_space_prediction  the same for a linear network, in weight space
    weight_space_posterior   mean and full covariance of a linear network's outputs on test inputs, in weight space
    prediction            mean, variance and test error on the test sequences at θ, in the form `solve` uses
    test_error_function   θ -> ε_test as `solve` reports it, for repeated evaluation
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from rnnbayes import backward, equivalence
from rnnbayes.config import Config
from rnnbayes.tasks import PULSE_TASKS, Data, teacher_filter

Array = jax.Array


class TheoryResult(NamedTuple):
    """The theory of one training set.

    Attributes:
        θ: (T(T+1)/2,) Arnoldi coordinates at the saddle point; Q = backward.backward_covariance(θ, config) (linear) or
            backward.gain_free_covariance(θ, T) (the Q_v of the Gaussian equivalence).
        F: free energy at the saddle point.
        test_error: test error ε_test of the saddle-point Gaussian process (App. B.3, eq:lin-eps-def; for the task "pulse" its
            analytic average over test pulses, App. B.3, eq:lin-eps).
        test_error_lazy: the same at θ = 0 (Q = Q_0, the infinite-width limit).
        converged: whether L-BFGS-B reported success at the best start.
        F_starts: free energy reached from each start.
        stopping_reason: L-BFGS-B's message at the best start (which tolerance stopped it).
        gradient_norm: max |∂F/∂θ| at the saddle point.
    """

    θ: np.ndarray
    F: float
    test_error: float
    test_error_lazy: float
    converged: bool
    F_starts: tuple[float, ...]
    stopping_reason: str
    gradient_norm: float


def solve(config: Config, data: Data, n_starts: int = 1, max_iterations: int = 3000) -> TheoryResult:
    """The saddle point and test errors of config on data, with the exact form of Ψ for its units and task.

    Args:
        config: uses N, P, T, β, units, task, equivalence, a, g_tilde.
        data: training and test sets from `tasks.make_data`.
        n_starts: 1 starts at θ = 0; further starts are random (seed 5), and the lowest free energy is kept.
        max_iterations: L-BFGS-B iterations per start.

    Returns:
        TheoryResult.
    """
    if data.y_test is None:
        raise ValueError("solve needs test targets; random labels (task 'random') have none")

    energy, predict = _energy_and_predictor(config, data)
    saddle = saddle_point(lambda θ: free_energy(θ, config, energy), backward.n_θ(config.T), n_starts, max_iterations)
    return TheoryResult(θ=saddle.θ, F=saddle.F, test_error=predict(jnp.array(saddle.θ)),
                        test_error_lazy=predict(jnp.zeros(backward.n_θ(config.T))),
                        converged=saddle.converged, F_starts=saddle.F_starts, stopping_reason=saddle.stopping_reason,
                        gradient_norm=saddle.gradient_norm)


def free_energy(θ: Array, config: Config, energy: Callable[[Array], Array]) -> Array:
    """F(θ) = N R(θ) + Ψ(θ)/2 (minus N times Sec. III B, eq:summary: rate of the backward covariance R = -𝒜 plus the task term Ψ/2).

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates.
        config: uses N, T.
        energy: θ -> Ψ(θ) on the training set.

    Returns:
        Scalar F.
    """
    return config.N * backward.rate(θ, config.T) + energy(θ) / 2


def task_energy(config: Config, data: Data) -> Callable[[Array], Array]:
    """θ -> Ψ(θ) on the training set, the task term of F, in the exact form `solve` uses for config's units and task.

    Args:
        config: uses units, task, β and what the Gaussian equivalence needs.
        data: training set (and test set, which the prior statistics of the Gaussian equivalence include).

    Returns:
        Function of θ (T(T+1)/2,) returning the scalar Ψ (Sec. III A, eq:ZQ; App. A.2, eq:app-SigmaQ), jit-compatible.
    """
    return _energy_and_predictor(config, data)[0]


def finite_width_energy(θ: Array, config: Config, energy: Callable[[Array], Array]) -> Array:
    """E(θ) = -log p_N(θ) + Ψ(θ)/2: the exact negative log posterior of the Arnoldi coordinates of a linear network
    at finite N, up to a constant (App. A.5: the exact law of θ under the prior times the likelihood, which
    depends on the network through Q(θ) only).

    E(θ) = F(θ) + sum_{j=0}^{T-2} (j+1) log s_j + const,    F = N R(θ) + Ψ(θ)/2 (`free_energy`),

    so the saddle point of F is the large-N limit of the mode of E.

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates.
        config: uses N, T.
        energy: θ -> Ψ(θ) on the training set (`task_energy`).

    Returns:
        Scalar E.

    Notes:
        Exact for linear units only; for nonlinear units Ψ comes from the Gaussian equivalence, and E is not the law of θ.
    """
    return backward.neg_log_prior(θ, config.N, config.T) + energy(θ) / 2


class SaddlePoint(NamedTuple):
    """The minimum of F found by `saddle_point`: θ, F there, convergence flag, F reached from each start, and the
    optimizer's stopping reason and max |∂F/∂θ| at the best start."""

    θ: np.ndarray
    F: float
    converged: bool
    F_starts: tuple[float, ...]
    stopping_reason: str
    gradient_norm: float


def saddle_point(F: Callable[[Array], Array], n_theta: int, n_starts: int = 1, max_iterations: int = 3000,
                 start: np.ndarray | None = None) -> SaddlePoint:
    """Minimize F over θ by L-BFGS-B (gradient tolerance 1e-6), from θ = 0 (or `start`) and n_starts - 1 random starts.

    Args:
        F: θ -> scalar free energy, jit-compatible.
        n_theta: number of coordinates.
        n_starts: number of starts; random starts are 0.4 N(0, 1) from seed 5.
        max_iterations: iterations per start.
        start: (n_theta,) first start in place of θ = 0, e.g. a saddle point when F is a nearby function.

    Returns:
        SaddlePoint of the start with the lowest free energy.

    Notes:
        ftol = 1e-12: with scipy's default (relative change of F below ~2e-9) the search stops with gradients ~1e-4,
        accurate in F but not in θ, from which backward covariances and spectra are computed.
        A trial point where F or its gradient is not finite (a non-positive-definite K_Q + I/β) gets F = 1e12, so that the
        line search backtracks.
    """
    value_and_gradient = jax.jit(jax.value_and_grad(F))

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        value, gradient = value_and_gradient(jnp.array(x))
        if not (np.isfinite(value) and np.all(np.isfinite(gradient))):
            return 1e12, np.zeros_like(x)

        return float(value), np.array(gradient)

    rng = np.random.default_rng(5)
    first = np.zeros(n_theta) if start is None else np.asarray(start, dtype=float)
    starts = [first] + [0.4 * rng.standard_normal(n_theta) for _ in range(n_starts - 1)]
    runs = [minimize(objective, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=max_iterations, gtol=1e-6, ftol=1e-12))
            for x0 in starts]
    best = min(runs, key=lambda run: run.fun)
    return SaddlePoint(θ=best.x, F=float(best.fun), converged=bool(best.success), F_starts=tuple(float(r.fun) for r in runs),
                       stopping_reason=str(best.message), gradient_norm=float(np.max(np.abs(best.jac))))


def data_energy(K: Array, y: Array, β: float) -> Array:
    """Ψ = y^T (K + I/β)^{-1} y + log det(K + I/β) (Sec. III A, eq:ZQ; App. A.2, eq:app-SigmaQ, eq:app-ZQ), by Cholesky.

    Args:
        K: (n, n) kernel K_Q, the output covariance on the training set.
        y: (n,) training targets, flattened as μ T + (t - 1).
        β: likelihood precision.

    Returns:
        Scalar Ψ.
    """
    L = jnp.linalg.cholesky(K + jnp.eye(len(y)) / β)
    z = jax.scipy.linalg.solve_triangular(L, y, lower=True)
    return z @ z + 2 * jnp.sum(jnp.log(jnp.diag(L)))


class LinearMoments(NamedTuple):
    """Input moments of a training set, all the weight-space form needs (sizes independent of P).

    Attributes:
        M: (T, N0, T, N0) M[s, i, r, j] = sum_μ ξ^μ_i(s) ξ^μ_j(r).
        b: (T, N0, n_obs) b[s, i, j] = sum_μ ξ^μ_i(s) y^μ(t_j), t_j the observed steps.
        y2: |y|^2, summed over samples and observed steps.
        n_outputs: P n_obs, the number of outputs compared with a target.
        observed: the array indices t - 1 of the observed steps (all T, or the last one: Config.observed_steps).
    """

    M: Array
    b: Array
    y2: float
    n_outputs: int
    observed: tuple[int, ...]


def linear_moments(ξ: Array, y: Array, observed: np.ndarray | None = None) -> LinearMoments:
    """The moments M, b, |y|^2 of inputs ξ (P, T, N0) and targets y (P, T) on the observed steps (default: all)."""
    observed = np.arange(y.shape[1]) if observed is None else np.asarray(observed)
    y_observed = y[:, observed]
    return LinearMoments(M=jnp.einsum("psi,prj->sirj", ξ, ξ), b=jnp.einsum("psi,pt->sit", ξ, y_observed),
                         y2=float(jnp.sum(y_observed ** 2)), n_outputs=y_observed.size,
                         observed=tuple(int(t) for t in observed))


def weight_space_energy(L_Q: Array, moments: LinearMoments, β: float) -> Array:
    """Ψ of a linear network in the N0 T-dimensional input-weight space (App. F; Woodbury, see the module docstring).

    Ψ = β|y|^2 - β^2 z^T H^{-1} z + log det H - n log β,  H = I + β X^T X,  z = X^T y,  n = P n_obs

    Args:
        L_Q: (T, T) covariance factor, Q = L_Q L_Q^T (`backward.covariance_factor`).
        moments: from `linear_moments`.
        β: likelihood precision.

    Returns:
        Scalar Ψ, equal to `data_energy(K_Q, y, β)`.
    """
    XtX, z = _weight_space_terms(L_Q, moments)
    H = jnp.eye(len(z)) + β * XtX
    L = jnp.linalg.cholesky(H)
    w = jax.scipy.linalg.solve_triangular(L, z, lower=True)
    return (β * moments.y2 - β ** 2 * w @ w + 2 * jnp.sum(jnp.log(jnp.diag(L)))
            - moments.n_outputs * jnp.log(β))


class PulseBasis(NamedTuple):
    """The single-pulse training set in the eigenbasis of its Gram matrix.

    Attributes:
        d: (P,) eigenvalues d_i of G^{μν} = ξ^μ(1) . ξ^ν(1).
        O: (P, P) eigenvectors, G = O diag(d) O^T.
        y_rotated: (P, T) rotated targets ỹ_i = sum_μ O_{μi} y^μ.
    """

    d: Array
    O: Array
    y_rotated: Array


def pulse_basis(ξ: Array, y: Array) -> PulseBasis:
    """Eigen-decomposition of the single-pulse Gram matrix and the rotated targets (App. B.3, eq:lin-pulse to eq:fdpsi).

    Args:
        ξ: (P, T, N0) inputs with only ξ(1) nonzero.
        y: (P, T) targets.

    Returns:
        PulseBasis.
    """
    d, O = jnp.linalg.eigh(ξ[:, 0] @ ξ[:, 0].T)
    return PulseBasis(d=d, O=O, y_rotated=O.T @ y)


def pulse_energy(Q: Array, basis: PulseBasis, β: float) -> Array:
    """Ψ = sum_i [ỹ_i^T (d_i Q + I/β)^{-1} ỹ_i + log det(d_i Q + I/β)] for a single pulse (App. B.3, eq:fdpsi).

    Args:
        Q: (T, T) backward covariance of the back-propagated readouts.
        basis: from `pulse_basis`.
        β: likelihood precision.

    Returns:
        Scalar Ψ, equal to `data_energy(G ⊗ Q, y, β)`.
    """
    T = Q.shape[0]
    blocks = basis.d[:, None, None] * Q + jnp.eye(T) / β                         # (P, T, T)
    L = jnp.linalg.cholesky(blocks)
    w = jax.scipy.linalg.solve_triangular(L, basis.y_rotated[:, :, None], lower=True)[:, :, 0]
    return jnp.sum(w ** 2) + 2 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)))


def pulse_prediction(Q: Array, basis: PulseBasis, ξ: Array, ξ_test: Array, y_test: Array,
                     β: float) -> tuple[Array, Array, float]:
    """`gp_prediction` for a linear network on single pulses, K_Q = G ⊗ Q, in the eigenbasis of the training Gram matrix.

    With W = G_x O (G_x^{νμ} = ξ_test^ν(1) . ξ^μ(1)) and M_i = (d_i Q + I/β)^{-1}:
        mean^ν = sum_i W_{νi} Q M_i ỹ_i,    variance^ν(t) = |ξ_test^ν(1)|^2 Q_tt - sum_i W_{νi}^2 (Q M_i Q)_tt.
    P solves of size T instead of one of size P T (or N0 T in weight space): the cost does not grow with N.

    Args:
        Q: (T, T) backward covariance.
        basis: from `pulse_basis` on the training set.
        ξ: (P, T, N0) training inputs (only ξ(1) is used).
        ξ_test: (m, T, N0) test inputs with only ξ(1) nonzero.
        y_test: (m, T) noise-free test targets.
        β: likelihood precision.

    Returns:
        (mean (m T,), variance (m T,), test error ε_test), flattened as ν T + (t - 1).
    """
    T = Q.shape[0]
    blocks = basis.d[:, None, None] * Q + jnp.eye(T) / β                         # (P, T, T)
    solved = jnp.linalg.solve(blocks, jnp.concatenate([basis.y_rotated[:, :, None],
                                                       jnp.broadcast_to(Q, blocks.shape)], axis=2))
    W = ξ_test[:, 0] @ ξ[:, 0].T @ basis.O                                       # (m, P)
    mean = W @ (solved[:, :, 0] @ Q)                                             # Q symmetric: (Q M_i ỹ_i)^T
    reduced = jnp.diagonal(Q @ solved[:, :, 1:], axis1=1, axis2=2)              # (P, T): (Q M_i Q)_tt
    variance = jnp.sum(ξ_test[:, 0] ** 2, axis=1)[:, None] * jnp.diag(Q) - W ** 2 @ reduced
    mean, variance = mean.ravel(), variance.ravel()
    return mean, variance, float(jnp.mean((mean - y_test.ravel()) ** 2) + jnp.mean(variance))


def pulse_test_error(Q: Array, basis: PulseBasis, ξ: Array, u: Array, c: Array, β: float) -> float:
    """Test error of a posterior draw of a linear network trained on single pulses, averaged over isotropic test pulses.

    ε_test = 1/(T N0) { sum_{i: d_i > 0} [κ_i^2/β^2 c^T K_i^{-2} c + tr(Q K_i^{-1})/β]
                        + (N0 - r) tr Q + |c|^2 (|u|^2 - sum_{i: d_i > 0} κ_i^2) }                  (App. B.3, eq:lin-eps)

    with K_i = d_i Q + I/β, κ_i = s_i . u the projection of the teacher on the left singular vector s_i = X o_i/sqrt(d_i)
    of the pulse matrix X = [ξ^1(1), ..., ξ^P(1)], and r the number of nonzero d_i. Assumes the teacher
    y(t) = c_{t-1} u . ξ(1) and test pulses with E[ξ ξ^T] = I/N0 (App. B.3).

    Args:
        Q: (T, T) backward covariance.
        basis: from `pulse_basis` on the training set.
        ξ: (P, T, N0) training inputs (only ξ(1) is used).
        u: (N0,) teacher direction.
        c: (T,) teacher filter, c[k] the output k steps after the pulse.
        β: likelihood precision.

    Returns:
        ε_test, per test output (averaged over time, as Sec. II, eq:eps).

    Notes:
        d_i <= 1e-10 counts as zero (directions the training set does not span).
    """
    T, N0 = Q.shape[0], ξ.shape[2]
    spanned = basis.d > 1e-10
    d = jnp.where(spanned, basis.d, 1.0)                                          # placeholder 1 where d_i = 0
    κ = jnp.where(spanned, (ξ[:, 0] @ u) @ basis.O / jnp.sqrt(d), 0.0)           # (P,): s_i . u
    blocks = d[:, None, None] * Q + jnp.eye(T) / β                               # (P, T, T): K_i
    K_inverse = jnp.linalg.inv(blocks)
    bias = κ ** 2 / β ** 2 * jnp.sum((K_inverse @ c) ** 2, axis=1)               # K_i symmetric: c^T K_i^{-2} c
    variance = jnp.einsum("st,its->i", Q, K_inverse) / β                        # tr(Q K_i^{-1}) / β
    spanned_terms = jnp.sum(jnp.where(spanned, bias + variance, 0.0))
    unspanned = (N0 - jnp.sum(spanned)) * jnp.trace(Q) + jnp.sum(c ** 2) * (jnp.sum(u ** 2) - jnp.sum(κ ** 2))
    return float((spanned_terms + unspanned) / (T * N0))


def gp_prediction(K_train: Array, K_cross: Array, K_test_diagonal: Array, y: Array, y_test: Array,
                  β: float) -> tuple[Array, Array, float]:
    """Posterior of the Gaussian process with noise 1/β on test points (App. B.3).

    mean = K⋆ (K + I/β)^{-1} y⋆,  variance = diag K⋆⋆ - diag(K⋆ (K + I/β)^{-1} K⋆^T) (App. B.3, eq:lin-pred),  error = mean((mean - y_test)^2) + mean(variance)

    Args:
        K_train: (n, n) kernel on the training points, K.
        K_cross: (m, n) kernel between test and training points, K⋆.
        K_test_diagonal: (m,) diagonal of the kernel on the test points, K⋆⋆.
        y: (n,) training targets.
        y_test: (m,) noise-free test targets.
        β: likelihood precision.

    Returns:
        (mean (m,), variance (m,), test error ε_test).
    """
    L = jnp.linalg.cholesky(K_train + jnp.eye(len(y)) / β)
    weights = jax.scipy.linalg.cho_solve((L, True), y)
    projected = jax.scipy.linalg.solve_triangular(L, K_cross.T, lower=True)     # (n, m)
    mean = K_cross @ weights
    variance = K_test_diagonal - jnp.sum(projected ** 2, axis=0)
    return mean, variance, float(jnp.mean((mean - y_test) ** 2) + jnp.mean(variance))


def weight_space_prediction(L_Q: Array, moments: LinearMoments, ξ_test: Array, y_test: Array,
                            β: float) -> tuple[Array, Array, float]:
    """`gp_prediction` for a linear network, in weight space: mean = β X_⋆ H^{-1} z, variance = diag(X_⋆ H^{-1} X_⋆^T).

    Args:
        L_Q: (T, T) covariance factor.
        moments: training moments (their observed steps are also the test outputs predicted).
        ξ_test: (m, T, N0) test inputs.
        y_test: (m, T) noise-free test targets (only the observed steps are used).
        β: likelihood precision.

    Returns:
        (mean (m n_obs,), variance (m n_obs,), test error ε_test), flattened as ν n_obs + j over the observed steps
        (ν T + (t - 1) when every step is observed).
    """
    XtX, z = _weight_space_terms(L_Q, moments)
    H_inverse = jnp.linalg.inv(jnp.eye(len(z)) + β * XtX)
    X_test = _test_design(L_Q, moments, ξ_test, len(z))
    mean = β * X_test @ (H_inverse @ z)
    variance = jnp.sum((X_test @ H_inverse) * X_test, axis=1)
    y_observed = y_test[:, np.asarray(moments.observed)].ravel()
    return mean, variance, float(jnp.mean((mean - y_observed) ** 2) + jnp.mean(variance))


def weight_space_posterior(L_Q: Array, moments: LinearMoments, ξ_test: Array, β: float) -> tuple[Array, Array]:
    """Posterior mean and covariance of the outputs on test inputs, linear network at backward covariance Q = L_Q L_Q^T, in weight space.

    mean = β X_⋆ H^{-1} z,  covariance = X_⋆ H^{-1} X_⋆^T,  H = I + β X^T X      (App. B.3, eq:lin-pred in weight space; the variance of
    `weight_space_prediction` is the diagonal of this covariance)

    Args:
        L_Q: (T, T) covariance factor.
        moments: training moments.
        ξ_test: (m, T, N0) test inputs.
        β: likelihood precision.

    Returns:
        (mean (m n_obs,), covariance (m n_obs, m n_obs)), flattened as ν n_obs + j over the observed steps of the
        moments (ν T + (t - 1) when every step is observed).
    """
    XtX, z = _weight_space_terms(L_Q, moments)
    H_inverse = jnp.linalg.inv(jnp.eye(len(z)) + β * XtX)
    X_test = _test_design(L_Q, moments, ξ_test, len(z))
    return β * X_test @ (H_inverse @ z), X_test @ H_inverse @ X_test.T


def prediction(config: Config, data: Data, θ: Array) -> tuple[Array, Array, float]:
    """The Gaussian-process prediction on the test sequences at the kernel K_Q of Q(θ), in the exact form used by `solve`.

    Args:
        config: uses units, task, β and what the Gaussian equivalence needs.
        data: training and test sets.
        θ: (T(T+1)/2,) Arnoldi coordinates (θ = 0: Q = Q_0, the infinite-width "lazy" prediction).

    Returns:
        (mean (P_test n_obs,), variance (P_test n_obs,), test error ε_test) on the observed steps (n_obs = T unless
        config.observed = "last"), flattened as ν n_obs + j. For the task "pulse"
        ε_test is the analytic average over test pulses (App. B.3, eq:lin-eps), not the average of mean and variance on the
        test batch.
    """
    return _energy_and_predictor(config, data, full=True)[1](θ)


def test_error_function(config: Config, data: Data) -> Callable[[Array], float]:
    """θ -> ε_test, the test error that `solve` reports, set up once for repeated evaluation (e.g. at stored θ).

    Args:
        config: uses units, task, β and what the Gaussian equivalence needs.
        data: training and test sets.

    Returns:
        Function of θ (T(T+1)/2,) returning ε_test (task "pulse": App. B.3, eq:lin-eps).
    """
    return _energy_and_predictor(config, data)[1]


def _energy_and_predictor(config: Config, data: Data, full: bool = False) -> tuple[Callable[[Array], Array], Callable]:
    """θ -> Ψ(θ) on the training set and θ -> test error (full: θ -> (mean, variance, error)), in the exact form for
    config.units and config.task. Task "pulse": the error is App. B.3, eq:lin-eps for the teacher of the data (data.u, as drawn
    or normalized by config.teacher_norm), the mean and variance are those on the test pulses."""
    T, β, y, observed = config.T, config.β, data.y, config.observed_steps
    pick = (lambda result: result) if full else (lambda result: result[2])
    if config.units == "lin" and config.task in PULSE_TASKS:
        if config.observed != "all":
            raise ValueError("the single-pulse forms of Ψ and of the prediction compare every step; "
                             "use observed = 'all' for single-pulse tasks")

        basis = pulse_basis(data.ξ, y)
        if config.task == "pulse" and data.u is None:
            raise ValueError("the single-pulse test error (App. B.3, eq:lin-eps) needs the teacher vector of the data, data.u; "
                             "build the data with tasks.make_data")

        def predict_pulse(θ: Array):
            Q = backward.backward_covariance(θ, config)
            if config.task != "pulse":                     # "damped" (Fig. 11): its test batch
                return pick(pulse_prediction(Q, basis, data.ξ, data.ξ_test, data.y_test, β))

            c = jnp.asarray(teacher_filter(config.task, T, config.dt, config.teacher_damping))
            error = pulse_test_error(Q, basis, data.ξ, jnp.asarray(data.u), c, β)
            if not full:
                return error

            mean, variance, _ = pulse_prediction(Q, basis, data.ξ, data.ξ_test, data.y_test, β)
            return mean, variance, error

        return (lambda θ: pulse_energy(backward.backward_covariance(θ, config), basis, β)), predict_pulse

    if config.units == "lin":
        moments = linear_moments(data.ξ, y, observed)

        def predict(θ: Array):
            return pick(weight_space_prediction(backward.covariance_factor(θ, config), moments, data.ξ_test, data.y_test, β))

        return (lambda θ: weight_space_energy(backward.covariance_factor(θ, config), moments, β)), predict

    ξ_all = jnp.concatenate([data.ξ, data.ξ_test])
    channels = equivalence.equivalence_channels(equivalence.prior_statistics(ξ_all, config), config)
    train, test = np.arange(config.P), np.arange(config.P, len(ξ_all))
    train_outputs = _observed_outputs(config.P, T, observed)                     # rows of K compared with a target
    test_outputs = _observed_outputs(len(test), T, observed)
    y_train, y_test = y[:, observed].ravel(), data.y_test[:, observed].ravel()

    def K(θ: Array, rows: tuple[np.ndarray, np.ndarray], columns: tuple[np.ndarray, np.ndarray]) -> Array:
        """The kernel K^φ between the observed outputs of two sets of samples, each given as (samples, observed outputs)."""
        full_K = equivalence.equivalence_kernel(backward.gain_free_covariance(θ, T), channels, rows[0], columns[0])
        return full_K[np.ix_(rows[1], columns[1])]

    training, testing = (train, train_outputs), (test, test_outputs)

    def predict(θ: Array):
        diagonal = jnp.diag(K(θ, testing, testing))
        return pick(gp_prediction(K(θ, training, training), K(θ, testing, training), diagonal, y_train, y_test, β))

    return (lambda θ: data_energy(K(θ, training, training), y_train, β)), predict


def _weight_space_terms(L_Q: Array, moments: LinearMoments) -> tuple[Array, Array]:
    """X^T X (N0 T, N0 T) and z = X^T y (N0 T,), X[(μ t), (i, m)] = sum_{s<=t} (L_Q)_{t-s, m} ξ^μ_i(s) for the
    observed t, from the moments."""
    lagged = _lagged_factor(L_Q)[np.asarray(moments.observed)]                     # (n_obs, T, T): [t, s, m] = (L_Q)_{t-s, m}
    T, N0 = moments.M.shape[0], moments.M.shape[1]
    XtX = jnp.einsum("tsm,trn,sirj->imjn", lagged, lagged, moments.M).reshape(N0 * T, N0 * T)
    z = jnp.einsum("tsm,sit->im", lagged, moments.b).reshape(N0 * T)
    return XtX, z


def _test_design(L_Q: Array, moments: LinearMoments, ξ_test: Array, n_weights: int) -> Array:
    """X_⋆ (m n_obs, N0 T): the rows of the design for the test inputs at the observed steps of the moments."""
    lagged = _lagged_factor(L_Q)[np.asarray(moments.observed)]
    return jnp.einsum("tsm,vsi->vtim", lagged, ξ_test).reshape(-1, n_weights)


def _observed_outputs(n: int, T: int, observed: np.ndarray) -> np.ndarray:
    """Indices μ T + (t - 1) of the observed outputs of n sequences, in the flattened (μ, t) order of K."""
    return (np.arange(n)[:, None] * T + np.asarray(observed)[None, :]).ravel()


def _lagged_factor(L_Q: Array) -> Array:
    """(T, T, T) array [t, s, m] = (L_Q)_{t-s, m} for s <= t, else 0: how ξ(s) reaches the output at t (w_{t-s})."""
    T = L_Q.shape[0]
    t, s = np.arange(T)[:, None], np.arange(T)[None, :]
    lag = np.clip(t - s, 0, T - 1)
    return jnp.where((s <= t)[:, :, None], L_Q[lag], 0.0)
