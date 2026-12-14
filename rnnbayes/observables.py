"""What is measured on a network or a saddle point: errors, the spectrum of J / sqrt(N), and the learned backward covariance.

On a sampled network (the `record` functions given to `samplers`):

    error     mean over sequences and observed steps of (y(t) - y*(t))^2: test error on test data, training error on
              training data (App. B.3; the test error ε_test, Sec. II, eq:eps, is its average over posterior samples)
    spectrum  eigenvalues λ_J of J / sqrt(N); the bulk fills the unit disc, outliers lie beyond it (Sec. IV.A, App. B.1).
              Eigenvalues of A follow as λ_A = a + g_tilde λ_J; only λ_J is reported (as in the paper)
    network_backward_covariance  Q = w w^T / N of the back-propagated readouts, to compare with Q(θ*) of the theory (Sec. III A, eq:Qdef)
    gains     slope through the origin of φ(h_i) against h_i across neurons, per sequence and time, to compare with
              the prior gains φ1 of the Gaussian equivalence (Sec. V.B, Fig. 7a; not the mean derivative ⟨φ'(h)⟩)

On the theory side:

    learned eigenvalues  λ_c, eigenvalues of the (T-1) x (T-1) matrix C of J^T / sqrt(N) on span(w_0..w_{T-2})
                         (Sec. IV A; App. B.1, eq:lin-restr): the leading (T-1) x (T-1) block of H(θ), equal to
                         (Q_{0:T-2}^{-1} Q^{(1)} - a I) / g_tilde in Q and to eig(Q_v[:T-1, :T-1]^{-1} Q_v[:T-1, 1:]) in Q_v.
                         The threshold of Fig. 5 is defined on them; they are never drawn as the theory's
                         prediction of the outliers of a spectrum (that is the finite-width spectrum)
    finite-width spectrum  eigenvalues of J / sqrt(N) of linear networks drawn from the exact finite-N posterior of the
                         backward covariance: θ sampled from E(θ) = -log p_N(θ) + Ψ(θ)/2 (`theory.finite_width_energy`) by MALA,
                         then one network per kept θ from the conditional law given θ (`backward.network_given_θ`); the
                         theory markers of Figs. 4, 7b and 12c (App. B.2; sampler App. F). For the erf networks
                         of Fig. 7 Ψ is that of the Gaussian equivalence (an approximation, see `finite_width_θ`)
    outlier groups       the outliers of those networks grouped as in App. B.2: an isolated outlier (a ring at its
                         mean) or a spread group (drawn as a contour by the figure)
    teacher eigenvalues  poles z of the teacher filter mapped to J units, (z - a) / g_tilde (App. B.4, Table I), divided by
                         φ̄_1 if given (Fig. 7b passes φ̄_1 = 1: its axis is already φ̄_1 λ_J)

And the statistic every sampled number is reported with: the mean over records with its batch-means standard error.

Deliberately not here: the posterior-mean training residual and the singular values of the learned couplings (not in
the current paper); spectra of A (the convention is J).

Public, in reading order:
    error                mean squared error of the outputs on a data set
    network_backward_covariance       Q = w w^T / N of a network, (T, T)
    spectrum             eigenvalues of J / sqrt(N), (N,)
    measured_gains       the gain of the units in a network, per sequence and time, (P, T)
    outliers             the eigenvalues beyond a radius, largest first
    outlier_edge         the display threshold for outliers at width N, 1 + 2.1/sqrt(N)
    OutlierGroup         one group of outliers of many networks: a ring or a spread group
    outlier_groups       the outliers of many networks grouped into rings and spread groups (App. B.2)
    half_plane_means     the mean outlier in the upper and lower half planes (one isolated complex pair)
    learned_eigenvalues  eigenvalues of the learned block H(θ)[:T-1, :T-1], (T-1,)
    FiniteWidthSample    θ drawn from the finite-N posterior, its mode, the sampler's acceptance
    finite_width_θ       MALA on E(θ), preconditioned by the Hessian at the mode
    hessian_matrix       the Hessian of a scalar function, in chunks of directions (long sequences)
    finite_width_spectra eigenvalues of J / sqrt(N) of one network per sampled θ, (n, N)
    teacher_eigenvalues  poles of the teacher filter in J units
    batch_mean           mean of records and its batch-means standard error
"""
from __future__ import annotations

from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from rnnbayes import backward, network, samplers, tasks, theory
from rnnbayes.config import Config
from rnnbayes.network import Weights

Array = jax.Array

OUTLIER_RADIUS = 1.15                   # |λ_J| beyond the unit bulk edge by more than its finite-N spread (N = 200; Fig. 4 uses outlier_edge(N))
GROUP_LINK = 0.3                        # outliers closer than this (single linkage) belong to one group (Fig. 4)
RING_SPREAD = 0.1                       # a group whose points all lie within this of its mean is one isolated outlier
RING_FRACTION = 0.2                     # a ring is drawn if its group contains outliers of at least this fraction of the networks
SMALL_GROUP = 8                         # groups with fewer points are never spread groups


def error(weights: Weights, ξ: Array, y: Array, config: Config) -> Array:
    """Mean squared error of the network's outputs, (1/(P n_obs)) sum_{μ, t observed} (y^μ(t) - y*^μ(t))^2.

    The test error of one posterior sample on the test set, or its training error on the training set; the test
    error ε_test of Sec. II, eq:eps, App. B.3, is its average over posterior samples. The observed steps are all T, or the
    last one for config.observed = "last" (sequential MNIST, App. D.1).

    Args:
        weights: the network.
        ξ: (P, T, N0) inputs.
        y: (P, T) targets (entries at unobserved steps are not used).
        config: uses a, g_tilde, units, observed.

    Returns:
        Scalar error.
    """
    return jnp.mean(((network.outputs(weights, ξ, config) - y)[:, config.observed_steps]) ** 2)


def network_backward_covariance(weights: Weights, config: Config) -> Array:
    """The backward covariance of a network, Q_{kk'} = w_k . w_k' / N, w_k = (A^T)^k V (Sec. III, eq:ydirect; Sec. III A, eq:Qdef).

    Equal to backward.backward_covariance(θ_from_network(weights), config); the sample-side counterpart of Q(θ*).

    Args:
        weights: the network; V must be (N,).
        config: uses a, g_tilde, T.

    Returns:
        (T, T) backward covariance, lags k, k' = 0..T-1.
    """
    if weights.V.ndim != 1:
        raise ValueError(f"network_backward_covariance needs a single readout V of shape (N,), got {weights.V.shape}")

    w = network.backward_readouts(weights, config)
    return w @ w.T / weights.J.shape[0]


def spectrum(J: Array) -> Array:
    """Eigenvalues λ_J of J / sqrt(N) (bulk: the unit disc at large N under the prior).

    Args:
        J: (N, N) recurrent weights.

    Returns:
        (N,) complex eigenvalues, unordered.
    """
    return jnp.linalg.eigvals(J / jnp.sqrt(J.shape[0]))


def measured_gains(weights: Weights, ξ: Array, config: Config) -> Array:
    """The gain of the units of a network, per sequence and time: the slope through the origin of φ(h_i) against h_i
    across neurons,  sum_i φ(h_i) h_i / sum_i h_i^2  (Fig. 7a: "the slope of φ(h_i) against h_i across neurons").

    The sample version of φ1 = E[φ(h) h]/σ^2 (App. A.6) with the mean over neurons in place of the Gaussian average.
    Not the estimator of the old substitution test (an appendix of earlier drafts of the paper), which substituted derivatives
    ⟨φ'(h)⟩ averaged over neurons and sampled networks (the two agree for Gaussian h by integration by parts, not on a
    finite network).

    Args:
        weights: the network.
        ξ: (P, T, N0) inputs.
        config: uses a, g_tilde, units.

    Returns:
        (P, T) gains; compare with the prior gains φ1 of equivalence.prior_statistics.
    """
    h = network.activities(weights, ξ, config)
    return jnp.sum(network.φ(h, config.units) * h, axis=2) / jnp.sum(h ** 2, axis=2)


def outliers(λ_J: Array, radius: float = OUTLIER_RADIUS) -> np.ndarray:
    """The eigenvalues with |λ_J| > radius, largest modulus first.

    Not jit-compatible (the number of outliers varies): apply it to recorded spectra, not inside a chain.

    Args:
        λ_J: (N,) eigenvalues of J / sqrt(N), e.g. from `spectrum`.
        radius: threshold on |λ_J|; the default sits beyond the finite-N spread of the bulk edge 1.

    Returns:
        (n_outliers,) complex eigenvalues, possibly empty.
    """
    λ_J = np.asarray(λ_J)
    outside = λ_J[np.abs(λ_J) > radius]
    return outside[np.argsort(-np.abs(outside))]


def outlier_edge(N: int) -> float:
    """The display threshold for outliers of J / sqrt(N) at width N: 1 + 2.1/sqrt(N) (1.148 at N = 200, 1.21 at N = 100).

    Beyond the finite-N spread of the bulk edge |λ_J| = 1 of the random network (Fig. 4: "larger outside the bulk";
    App. B.2: "the eigenvalues beyond the display threshold").

    Args:
        N: number of neurons.

    Returns:
        Radius in units of J / sqrt(N).
    """
    return 1.0 + 2.1 / np.sqrt(N)


class OutlierGroup(NamedTuple):
    """One group of outliers of many networks (`outlier_groups`).

    Attributes:
        kind: "ring" (an isolated outlier, the same in a sizable fraction of the networks: drawn as a ring at its
            mean) or "spread" (drawn as the contour that encloses most of its points).
        center: the mean of the group.
        points: (n,) complex outliers of the group.
    """

    kind: str
    center: complex
    points: np.ndarray


def outlier_groups(λ_J: np.ndarray, edge: float) -> list[OutlierGroup]:
    """The outliers (|λ_J| > edge) of many networks grouped by proximity, as the theory markers of Fig. 4.

    Single-linkage groups at distance GROUP_LINK (App. B.2: "grouped by proximity"). A group whose points all lie
    within RING_SPREAD of its mean, or with fewer than SMALL_GROUP points, is an isolated outlier: a "ring" if it
    contains outliers of at least a fraction RING_FRACTION of the networks (each network counted once), else not drawn
    ("small scattered groups, present in few networks").
    Every other group is "spread" (the quadruple pole of delayed recall, outliers near the bulk).

    Args:
        λ_J: (n_networks, N) eigenvalues of J / sqrt(N), one row per network (`finite_width_spectra`).
        edge: display threshold, e.g. `outlier_edge(N)`.

    Returns:
        The groups that are drawn, rings and spread groups; empty if there are fewer than two outliers.
    """
    λ_J = np.asarray(λ_J)
    outside = np.abs(λ_J) > edge
    points = λ_J[outside]
    network = np.nonzero(outside)[0]                # the network of each outlier: a ring is counted per network
    if len(points) < 2:
        return []

    labels = fcluster(linkage(np.c_[points.real, points.imag], "single"), GROUP_LINK, "distance")
    groups = []
    for label in np.unique(labels):
        members = points[labels == label]
        n_networks = len(np.unique(network[labels == label]))
        center = complex(members.mean())
        isolated = np.abs(members - center).max() < RING_SPREAD or len(members) < SMALL_GROUP
        if not isolated:
            groups.append(OutlierGroup("spread", center, members))
        elif n_networks >= RING_FRACTION * len(λ_J):
            groups.append(OutlierGroup("ring", center, members))

    return groups


def half_plane_means(λ_J: np.ndarray, radius: float) -> tuple[complex, complex]:
    """The mean of the eigenvalues beyond `radius` in the upper and in the lower half plane: the position of one
    isolated complex pair of outliers in many networks (Figs. 7b, 12c).

    Args:
        λ_J: (...) eigenvalues of J / sqrt(N), of any number of networks.
        radius: threshold on |λ_J|.

    Returns:
        (mean of the upper outliers, mean of the lower outliers); nan where a half plane has none.
    """
    λ_J = np.asarray(λ_J).ravel()
    outside = λ_J[np.abs(λ_J) > radius]
    upper, lower = outside[outside.imag > 0], outside[outside.imag < 0]
    return (complex(upper.mean()) if len(upper) else complex(np.nan, np.nan),
            complex(lower.mean()) if len(lower) else complex(np.nan, np.nan))


def learned_eigenvalues(θ: Array, T: int) -> Array:
    """λ_c: the learned eigenvalues, of the matrix C of J^T / sqrt(N) on span(w_0..w_{T-2}) (App. B.1, eq:lin-restr).

    eig H(θ)[:T-1, :T-1]  =  eig(Q_v[:T-1, :T-1]^{-1} Q_v^{(1)}),  Q_v^{(1)}_{kk'} = Q_v(k, k'+1),
    with Q_v the gain-free backward covariance; already in J units, for every unit type.

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates, e.g. the saddle point θ*.
        T: sequence length.

    Returns:
        (T-1,) complex eigenvalues; at θ = 0, all zero.

    Notes:
        Not a prediction of the outliers of J / sqrt(N) at finite N (those come from the determinant criterion of
        App. B.1, or from networks of the finite-width theory, `finite_width_spectra`).
    """
    return jnp.linalg.eigvals(backward.hessenberg(θ, T)[:T - 1, :T - 1])


class FiniteWidthSample(NamedTuple):
    """Draws of θ from the finite-N posterior of a linear network (`finite_width_θ`).

    Attributes:
        θ: (n_keep, T(T+1)/2) kept draws.
        mode: (T(T+1)/2,) minimum of E(θ), where the chain starts.
        acceptance: MALA acceptance rate after burn-in.
        step_size: MALA step size after burn-in, in the whitened coordinates.
    """

    θ: np.ndarray
    mode: np.ndarray
    acceptance: float
    step_size: float


def finite_width_θ(config: Config, data: tasks.Data, key: Array, start: np.ndarray, n_keep: int = 80, thin: int = 25,
                   burn_in: int = 500, gaussian_equivalence: bool = False) -> FiniteWidthSample:
    """θ drawn from the exact finite-N posterior p(θ) ~ exp(-E(θ)), E = -log p_N(θ) + Ψ(θ)/2, of a linear network.

    E is `theory.finite_width_energy` (App. A.5, App. B.2, eq:app-Qpost). The chain is MALA in the coordinates u with
    θ = L u, L L^T = H^{-1}, H the Hessian of E at its mode (`samplers.hessian_preconditioner`; `hessian`, in chunks);
    the mode is found by L-BFGS-B from `start`. The step size is adapted to acceptance 0.57 during burn-in, then frozen.

    Nonlinear units (gaussian_equivalence = True only): Ψ is the task energy of the Gaussian equivalence, so E is the law of θ of
    the Gaussian-equivalent network at finite N, not an exact law of the nonlinear network; Fig. 7b draws the
    networks built from these θ (eigenvalues of J / sqrt(N), times the mean prior gain).

    Args:
        config: linear units (or nonlinear with gaussian_equivalence); uses N, T, β, task, a, g_tilde.
        data: the training set.
        key: jax.random key of the chain.
        start: (T(T+1)/2,) start of the search for the mode, e.g. the saddle point θ* of `theory.solve`.
        n_keep: number of kept draws.
        thin: MALA iterations between kept draws.
        burn_in: iterations of step-size adaptation before the first kept draw.
        gaussian_equivalence: allow nonlinear units, with the Ψ of the Gaussian equivalence (see above).

    Returns:
        FiniteWidthSample.
    """
    if config.units != "lin" and not gaussian_equivalence:
        raise ValueError(f"the finite-width law of θ is exact for linear units only (units='lin'), got "
                         f"{config.units!r}; pass gaussian_equivalence=True to use the Ψ of the Gaussian equivalence")

    Ψ = theory.task_energy(config, data)
    E = jax.jit(lambda θ: theory.finite_width_energy(θ, config, Ψ))
    mode = theory.saddle_point(E, backward.n_θ(config.T), start=start).θ
    hessian = hessian_matrix(E, jnp.asarray(mode))
    chain = samplers.run_mala(jax.value_and_grad(E), jnp.asarray(mode), key, n_steps=burn_in + n_keep * thin,
                              record=lambda θ: θ, record_every=thin, step_size=0.5, burn_in=burn_in, adapt_every=50,
                              target_acceptance=0.57,
                              preconditioner=samplers.hessian_preconditioner(0.5 * (hessian + hessian.T)))
    return FiniteWidthSample(θ=np.asarray(chain.records), mode=np.asarray(mode), acceptance=chain.acceptance,
                             step_size=chain.step_size)


def hessian_matrix(f: Callable[[Array], Array], x: Array, chunk: int = 32) -> np.ndarray:
    """The Hessian of a scalar function f at x, ∂²f/∂x_i∂x_j, symmetrized, by forward-over-reverse products with
    `chunk` directions at a time.

    Chunks, not jax.hessian: at T = 65 (Fig. 11, Δt = 0.125) θ has 2145 coordinates, and the full Hessian computed in
    one batch needs tens of GB.

    Args:
        f: x -> scalar, jit-compatible.
        x: (n,) point.
        chunk: number of directions per batch.

    Returns:
        (n, n) symmetric matrix.
    """
    gradient = jax.grad(f)
    products = jax.jit(jax.vmap(lambda direction: jax.jvp(gradient, (x,), (direction,))[1]))
    identity = jnp.eye(x.shape[0])
    rows = np.concatenate([np.asarray(products(identity[i:i + chunk])) for i in range(0, x.shape[0], chunk)])
    return 0.5 * (rows + rows.T)


def finite_width_spectra(θ: np.ndarray, key: Array, N: int, T: int) -> np.ndarray:
    """Eigenvalues of J / sqrt(N) of one network per θ, drawn from the conditional law given θ (`backward.network_given_θ`).

    With θ from `finite_width_θ`, these are networks of the finite-width theory: their outliers beyond
    `outlier_edge(N)` are the theory markers of Figs. 4, 7b, 12c (App. B.2; never the learned eigenvalues λ_c).

    Args:
        θ: (n, T(T+1)/2) Arnoldi coordinates.
        key: jax.random key; network i uses fold_in(key, i).
        N: number of neurons.
        T: sequence length.

    Returns:
        (n, N) complex eigenvalues.
    """
    draw = jax.jit(lambda θ_i, key_i: spectrum(backward.network_given_θ(θ_i, key_i, N, T)[0]))
    return np.stack([np.asarray(draw(jnp.asarray(θ_i), jax.random.fold_in(key, i))) for i, θ_i in enumerate(θ)])


def teacher_eigenvalues(task: str, config: Config, φ̄_1: float = 1.0) -> np.ndarray:
    """Poles z of the teacher filter, sum_k c_k z^{-k-1}, in J units: λ_J = (z - a) / (g_tilde φ̄_1) (App. B.4, Table I
    for φ̄_1 = 1; Fig. 7b also uses φ̄_1 = 1, since its axis is φ̄_1 λ_J).

    Poles: r^k cos(π k/2) (pulse, seq, hm; r = config.teacher_damping, 0.85 in the paper) ±r i;  slowint 0.95;  delay 0 (fourfold);  osc 0.85 e^{±iπ/3};  leak exp(-0.4 dt);
    smooth, r^k cos(π k dt), r e^{±iπ dt};  damped, exp(-0.2 k dt) cos(1.5 k dt), e^{(-0.2 ± 1.5i) dt};
    sine, exp(-k dt/2) sin(2 k dt), e^{(-1/2 ± 2i) dt}.

    Args:
        task: a task with a filter (see tasks.teacher_filter).
        config: uses a, g_tilde, dt, teacher_damping.
        φ̄_1: mean gain of the units over the training set (1 for linear units).

    Returns:
        (n_poles,) complex eigenvalues.
    """
    poles = {
        "cos": [config.teacher_damping * 1j, -config.teacher_damping * 1j],
        "slowint": [0.95],
        "delay": [0.0] * 4,
        "osc": list(0.85 * np.exp(np.array([1j, -1j]) * np.pi / 3)),
        "leak": [np.exp(-0.4 * config.dt)],
        "smooth": list(config.teacher_damping * np.exp(np.array([1j, -1j]) * np.pi * config.dt)),
        "damped": list(np.exp((-tasks.DAMPING + np.array([1j, -1j]) * tasks.FREQUENCY) * config.dt)),
        "sine": list(np.exp((-tasks.SINE_DAMPING + np.array([1j, -1j]) * tasks.SINE_FREQUENCY) * config.dt)),
    }
    name = "cos" if task in ("pulse", "seq", "hm") else task
    if name not in poles:
        raise ValueError(f"task {task!r} has no teacher filter; tasks with one: pulse, seq, hm, slowint, delay, "
                         "osc, leak, sine, smooth, damped")

    return (np.array(poles[name], dtype=complex) - config.a) / (config.g_tilde * φ̄_1)


def batch_mean(records: np.ndarray, n_batches: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Mean of a chain's records over its first axis, and the batch-means standard error.

    error = std(batch means, ddof=1) / sqrt(n_batches), with n_batches contiguous batches; it accounts for the
    correlation between records shorter than a batch. Concatenate chains along axis 0 to pool them.

    Args:
        records: (n_records, ...) recorded values.
        n_batches: number of batches (>= 2).

    Returns:
        (mean, standard error), each of shape records.shape[1:].
    """
    if n_batches < 2 or len(records) < n_batches:
        raise ValueError(f"batch_mean needs 2 <= n_batches <= n_records, got {n_batches} batches of {len(records)}")

    records = np.asarray(records)
    batches = np.stack([batch.mean(axis=0) for batch in np.array_split(records, n_batches)])
    return records.mean(axis=0), batches.std(axis=0, ddof=1) / np.sqrt(n_batches)
