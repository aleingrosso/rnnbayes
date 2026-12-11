"""Nonlinear units: the fixed-data Gaussian equivalence and the output covariance Σ^φ(Q) it gives (PRX Sec. V, App. A.6-A.7).

1. Prior statistics on the given inputs (all samples, training then test). Under the prior the fields of one neuron are
   jointly Gaussian at large N with the covariance of the DMFT recursion on the actual inputs,

       C_h(t, t') = sum_{s<=t, s'<=t'} a^(t-s) a^(t'-s') [G(s, s') + g_tilde^2 C_φ(s-1, s'-1)],    C_φ(0, .) = 0,

   with G^{μν}(s, s') = ξ^μ(s) . ξ^ν(s') and the uncentred second moment C_φ = E[φ(h) φ(h')] in closed form
   (PRX Sec. V A, eq:Chmain; App. A.6, eq:app-Ch; the erf and relu forms after App. A.6, eq:app-Kres).
2. Decomposition φ(h^μ(t)) = φ0^μ(t) + φ1^μ(t) h^μ(t) + ρ^μ(t), with φ0 = E φ(h), φ1 = E φ'(h) and residual covariance
   K_res = C_φ - φ0 φ0^T - φ1 φ1^T C_h  (PRX App. A.6, eq:app-stein, eq:app-Kres).
3. The Gaussian-equivalent network is linear, with per-sample gains in the propagator. Its output covariance is linear
   in the kernel, a sum over channels (PRX App. A.7, eq:app-sigphi). The PRX writes it in the basis of the readouts w_k with path
   weights b^μ_{ts} (App. A.7, eq:app-bts) and d^μ_{ts} (App. A.7, eq:app-rhohat); the code writes it in the gain-free basis
   v_k = (J^T / sqrt(N))^k V, with kernel Q_v (kernel.gain_free_kernel). Since w_k = sum_j B_kj v_j,
   Q = B Q_v B^T, and the path weights in the v basis are B^T b and B^T d:

       Σ^φ[(μ t), (ν t')] = sum_channels sum_{s, s'} source^{μν}(s, s') d_{μ t s}^T Q_v d_{ν t' s'}

   "sur" (the approximation of the PRX, default):  inputs G with design φ1^μ(t) b^μ_{ts}, where b^μ_{ts} (code:
       `propagator_coefficients`) are the coefficients of prod_{r=s}^{t-1} (a + g_tilde φ1^μ(r) z) in powers of z,
       i.e. w̃^μ_{ts} = sum_k b^μ_{ts,k} v_k (PRX App. A.7, eq:app-bts); residuals and mean, source K_res + φ0 φ0^T, with
       d^μ_{tt} = e_0 and d^μ_{ts} = g_tilde φ1^μ(t) S b^μ_{t,s+1} (s < t), S the shift e_k -> e_{k+1}.
   "old" (an earlier variant, kept for comparison, residuals entering the next step as additional
       inputs; not the theory of the PRX): the propagated residual is an extra input of covariance
       g_tilde^2 K_res at the same overlaps (no shift, no cross terms), the residual is read out directly, the gains in
       the propagator are the population mean of φ1 (over training and test samples), and the mean
       is propagated like a residual.
   At Q_v = I (i.e. Q = K_0, the untrained network) "sur" reproduces the exact prior covariance C_φ; "old" does so only when the
   gains are the same for every sample (lin, relu), because of its population gains.

Units: lin, φ(h) = h (then φ0 = 0, φ1 = 1, K_res = 0 and Σ^φ is the linear Σ_Q); erf, erf(sqrt(π) h / 2), whose
second moment is the arcsine kernel; relu, max(h, 0), the arc-cosine kernel, φ0 = sqrt(var / 2π), φ1 = 1/2.

Deliberately not here: the saddle point, the task energy and the predictor (in `theory`).

Public, in reading order:
    PriorStatistics          G, C_h, C_φ, φ0, φ1, K_res of the untrained network on the data
    prior_statistics         the DMFT recursion on the given inputs
    propagator_coefficients  the path weights b^μ_{ts} in the v basis (coefficients of the per-sample propagators)
    Channel                  one source covariance and its readout design
    equivalence_channels         the channels of config.equivalence ("sur" or "old")
    equivalence_kernel           Σ^φ(Q_v) on chosen rows and columns of samples
    residual_draws           Gaussian residuals ρ with covariance K_res, independent across neurons
    equivalent_activities    fields of the Gaussian-equivalent network with given weights and residuals
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from rnnbayes import network
from rnnbayes.config import EQUIVALENCES, UNITS, Config

Array = jax.Array


class PriorStatistics(NamedTuple):
    """Statistics of the untrained network on all samples (training then test), Pa = P + P_test.

    Attributes:
        G: (Pa, T, Pa, T) input Gram, G[μ, s, ν, s'] = ξ^μ(s) . ξ^ν(s').
        C_h: (Pa, T, Pa, T) field covariance.
        C_φ: (Pa, T, Pa, T) uncentred second moment of the activities (PRX App. A.6, eq:app-ChCphi); the output covariance of the
            untrained network.
        φ0: (Pa, T) mean activity E φ(h).
        φ1: (Pa, T) gain E φ'(h).
        K_res: (Pa, T, Pa, T) residual covariance C_φ - φ0 φ0^T - φ1 φ1^T C_h (PRX App. A.6, eq:app-Kres).
    """

    G: Array
    C_h: Array
    C_φ: Array
    φ0: Array
    φ1: Array
    K_res: Array


class Channel(NamedTuple):
    """One channel of the equivalent linear network: a source and how it reaches the outputs.

    Attributes:
        source: (Pa, T, Pa, T) covariance of the source, source[μ, s, ν, s'] (s = time of the source).
        design: (Pa, T, T, T) design[μ, t, σ, k], coefficient of v_k in the readout at time t of the source at σ.
    """

    source: Array
    design: Array


def prior_statistics(ξ: Array, config: Config) -> PriorStatistics:
    """The prior statistics of the fields on the given inputs, by the DMFT recursion (PRX Sec. V A, eq:Chmain; App. A.6, eq:app-Ch).

    C_h = Λ [G + g_tilde^2 shift(C_φ)] Λ^T in time, Λ_{tj} = a^(t-j) (j <= t);  C_φ = E[φ(h) φ(h')] from C_h.

    Args:
        ξ: (Pa, T, N0) inputs of all samples, training then test.
        config: uses units, a, g_tilde.

    Returns:
        PriorStatistics.

    Notes:
        The recursion is causal: C_h up to time m needs C_φ only up to m-1. Starting from C_φ = 0, sweep m makes the
        entries with max(t, t') = m exact, so T sweeps of the whole update give the exact result.
    """
    T = ξ.shape[1]
    G = jnp.einsum("psi,qri->psqr", ξ, ξ)
    k = jnp.arange(T)
    Λ = jnp.where(k[:, None] >= k[None, :], config.a ** jnp.maximum(k[:, None] - k[None, :], 0), 0.0)
    C_φ = jnp.zeros_like(G)
    for _ in range(T):
        drive = G + config.g_tilde ** 2 * _shift_both_times(C_φ)
        C_h = jnp.einsum("tj,pjqr,ur->ptqu", Λ, drive, Λ)
        C_φ = _second_moment(C_h, config.units)

    variance = jnp.einsum("ptpt->pt", C_h)
    φ0, φ1 = _mean_and_gain(variance, config.units)
    K_res = C_φ - jnp.einsum("pt,qu->ptqu", φ0, φ0) - jnp.einsum("pt,qu->ptqu", φ1, φ1) * C_h
    return PriorStatistics(G=G, C_h=C_h, C_φ=C_φ, φ0=φ0, φ1=φ1, K_res=K_res)


def propagator_coefficients(φ1: Array, config: Config) -> Array:
    """Path weights b^μ_{ts} in the v basis: coefficients of prod_{r=s}^{t-1} (a + g_tilde φ1^μ(r) z) (PRX App. A.7, eq:app-hsol to eq:app-bts).

    w̃^μ_{ts} = A_s^{μT} ... A_{t-1}^{μT} V = sum_k b^μ_{ts,k} v_k with v_k = (J^T / sqrt(N))^k V; b^μ_{tt} = e_0, and
    b^μ_{ts} = 0 for s > t. (The PRX's b^μ_{ts} are the same weights in the w_k basis.)

    Args:
        φ1: (Pa, T) gains of each sample and time.
        config: uses a, g_tilde.

    Returns:
        (Pa, T, T, T) array b[μ, t, s, k].
    """
    Pa, T = φ1.shape
    by_time = []
    for t in range(T):
        by_source = []
        for s in range(T):
            polynomial = jnp.zeros((Pa, T)).at[:, 0].set(1.0 if s <= t else 0.0)
            for r in range(s, t):
                polynomial = config.a * polynomial + config.g_tilde * φ1[:, r, None] * _shift_lag(polynomial)

            by_source.append(polynomial)
        by_time.append(jnp.stack(by_source, axis=1))

    return jnp.stack(by_time, axis=1)


def equivalence_channels(statistics: PriorStatistics, config: Config) -> tuple[Channel, ...]:
    """The channels of the Gaussian equivalence named by config.equivalence (PRX App. A.7, eq:app-sigphi; "old": see the module docstring).

    Args:
        statistics: from `prior_statistics`.
        config: uses equivalence, a, g_tilde.

    Returns:
        "sur": (inputs, residuals and mean);  "old": (inputs with shifted residuals, direct residuals, mean).
    """
    if config.equivalence not in EQUIVALENCES:
        raise ValueError(f"equivalence must be one of {EQUIVALENCES}, got {config.equivalence!r}")

    G, φ0, φ1, K_res = statistics.G, statistics.φ0, statistics.φ1, statistics.K_res
    mean_source = jnp.einsum("pt,qu->ptqu", φ0, φ0)
    if config.equivalence == "sur":
        b = propagator_coefficients(φ1, config)
        return (Channel(G, _input_design(φ1, b)),
                Channel(K_res + mean_source, _residual_design(φ1, b, config)))

    b_population = propagator_coefficients(jnp.broadcast_to(φ1.mean(axis=0), φ1.shape), config)
    return (Channel(G + config.g_tilde ** 2 * _shift_both_times(K_res), _input_design(φ1, b_population)),
            Channel(K_res, _direct_design(φ1.shape[0], φ1.shape[1])),
            Channel(mean_source, _residual_design(φ1, b_population, config)))


def equivalence_kernel(Q_v: Array, channels: tuple[Channel, ...], rows: np.ndarray, columns: np.ndarray) -> Array:
    """The output covariance Σ^φ(Q_v) between the samples `rows` and `columns` (PRX App. A.7, eq:app-sigphi).

    Σ^φ[(μ t), (ν t')] = sum_channels sum_{s, s'} source^{μν}(s, s') design_{μ t s}^T Q_v design_{ν t' s'}

    Args:
        Q_v: (T, T) gain-free kernel.
        channels: from `equivalence_channels`.
        rows: (n_a,) sample indices μ (into training-then-test order).
        columns: (n_b,) sample indices ν.

    Returns:
        (n_a T, n_b T) covariance, index μ T + (t - 1).
    """
    T = Q_v.shape[0]
    total = 0.0
    for channel in channels:
        source = channel.source[rows][:, :, columns]
        total = total + jnp.einsum("ptsk,kl,psqr,qurl->ptqu", channel.design[rows], Q_v, source,
                                   channel.design[columns])

    return total.reshape(len(rows) * T, len(columns) * T)


def residual_draws(key: Array, K_res: Array, N: int) -> Array:
    """Residuals ρ_i for N neurons, independent across neurons, each Gaussian with covariance K_res (PRX App. A.6).

    ρ = L z, L L^T = K_res (from its eigendecomposition, negative rounding eigenvalues set to 0), z ~ N(0, I).

    Args:
        key: jax.random key.
        K_res: (n, n) residual covariance over the (sequence, time) pairs drawn, e.g. the (T, T) block of one sequence.
        N: number of neurons.

    Returns:
        (n, N) residuals.
    """
    eigenvalues, vectors = jnp.linalg.eigh(K_res)
    L = vectors * jnp.sqrt(jnp.clip(eigenvalues, 0.0, None))
    return L @ jax.random.normal(key, (K_res.shape[0], N))


def equivalent_activities(weights: network.Weights, ξ: Array, φ0: Array, φ1: Array, ρ: Array,
                          config: Config) -> Array:
    """Activities of the Gaussian-equivalent network with the same weights (PRX Sec. V A, eq:gen-net):

    φ~(t) = φ0(t) + φ1(t) h~(t) + ρ(t),   h~(t) = a h~(t-1) + g_tilde J φ~(t-1) / sqrt(N) + U ξ(t),   h~(0) = 0.

    Args:
        weights: the network.
        ξ: (P, T, N0) inputs.
        φ0, φ1: (P, T) prior mean activity and gain of each sequence and time (PriorStatistics rows).
        ρ: (P, T, N) residuals, e.g. from `residual_draws`.
        config: uses a, g_tilde.

    Returns:
        (P, T, N) activities φ~; the outputs are V . φ~ / sqrt(N).
    """
    J, U, _ = weights
    N = J.shape[0]
    time_first = lambda x: jnp.swapaxes(x, 0, 1)
    steps = (time_first(ξ @ U.T), time_first(φ0)[:, :, None], time_first(φ1)[:, :, None], time_first(ρ))

    def euler_step(previous: tuple[Array, Array], step: tuple) -> tuple[tuple[Array, Array], Array]:
        """(h~(t), φ~(t)) from (h~(t-1), φ~(t-1)); φ~ stored."""
        h_previous, activity_previous = previous
        drive, mean, gain, residual = step
        h = config.a * h_previous + config.g_tilde * activity_previous @ J.T / jnp.sqrt(N) + drive
        activity = mean + gain * h + residual
        return (h, activity), activity

    zeros = jnp.zeros((ξ.shape[0], N))                # h~(0) = 0 and no activity before t = 1
    _, activity = jax.lax.scan(euler_step, (zeros, zeros), steps)
    return time_first(activity)


def _second_moment(C_h: Array, units: str) -> Array:
    """E[φ(h) φ(h')] for every pair of fields with covariance C_h: lin C_h; erf arcsine; relu arc-cosine kernel."""
    variance = jnp.einsum("ptpt->pt", C_h)
    var_a, var_b = variance[:, :, None, None], variance[None, None, :, :]
    if units == "lin":
        return C_h

    if units == "erf":
        return 2 / jnp.pi * jnp.arcsin(jnp.pi / 2 * C_h / jnp.sqrt((1 + jnp.pi / 2 * var_a) * (1 + jnp.pi / 2 * var_b)))

    if units == "relu":
        norm = jnp.sqrt(var_a * var_b)
        cosine = jnp.clip(C_h / jnp.maximum(norm, 1e-300), -1.0, 1.0)
        angle = jnp.arccos(cosine)
        return norm / (2 * jnp.pi) * (jnp.sin(angle) + (jnp.pi - angle) * cosine)

    raise ValueError(f"units must be one of {UNITS}, got {units!r}")


def _mean_and_gain(variance: Array, units: str) -> tuple[Array, Array]:
    """φ0 = E φ(h), φ1 = E φ'(h) for h ~ N(0, variance): lin (0, 1); erf (0, 1/sqrt(1 + π var/2)); relu (sqrt(var/2π), 1/2)."""
    if units == "lin":
        return jnp.zeros_like(variance), jnp.ones_like(variance)

    if units == "erf":
        return jnp.zeros_like(variance), 1 / jnp.sqrt(1 + jnp.pi * variance / 2)

    if units == "relu":
        return jnp.sqrt(variance / (2 * jnp.pi)), jnp.full_like(variance, 0.5)

    raise ValueError(f"units must be one of {UNITS}, got {units!r}")


def _input_design(φ1: Array, b: Array) -> Array:
    """φ1^μ(t) b^μ_{ts}: how the input at s reaches the output at t, (Pa, T, T, T)."""
    return φ1[:, :, None, None] * b


def _residual_design(φ1: Array, b: Array, config: Config) -> Array:
    """d^μ_{tt} = e_0 (read out directly); d^μ_{ts} = g_tilde φ1^μ(t) S b^μ_{t,s+1} for s < t (propagated by J), PRX App. A.7, eq:app-rhohat
    in the v basis; (Pa, T, T, T)."""
    b_next = jnp.concatenate([b[:, :, 1:], jnp.zeros_like(b[:, :, :1])], axis=2)   # b^μ_{t,s+1}, zero for s = T-1
    propagated = config.g_tilde * φ1[:, :, None, None] * _shift_lag(b_next)         # zero for s >= t, as b^μ_{t,s+1} is
    return propagated + _direct_design(*φ1.shape)


def _direct_design(Pa: int, T: int) -> Array:
    """d_{ts} = e_0 if s = t, else 0: a source read out at its own time through v_0 = V, (Pa, T, T, T)."""
    direct = jnp.einsum("tr,k->trk", jnp.eye(T), jnp.eye(T)[0])
    return jnp.broadcast_to(direct, (Pa, T, T, T))


def _shift_lag(x: Array) -> Array:
    """(S x)_k = x_{k-1}, (S x)_0 = 0, along the last axis: one more power of J^T / sqrt(N)."""
    return jnp.concatenate([jnp.zeros_like(x[..., :1]), x[..., :-1]], axis=-1)


def _shift_both_times(C: Array) -> Array:
    """C(s-1, s'-1) for s, s' >= 1 and 0 otherwise, for an array (Pa, T, Pa, T)."""
    return jnp.zeros_like(C).at[:, 1:, :, 1:].set(C[:, :-1, :, :-1])
