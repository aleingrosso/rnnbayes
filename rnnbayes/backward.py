"""The backward covariance Q of the back-propagated readouts, in Arnoldi coordinates θ, and its law under the prior.

The Gram-Schmidt frame of the back-propagated readouts (App. A.5, App. F) gives the coordinates. Since
w_k = (A^T)^k V, the readouts w_0..w_{k} span the same space as V, J^T V, ..., (J^T)^k V, so this frame is the Arnoldi
frame q_j of J^T / sqrt(N) started at V (the n_k of App. A.5; the coordinates themselves
are not the paper's notation):

    v2 = |V|^2 / N,    s_j = residual norm at step j (sub-diagonal),    η_ij = q_i . J^T q_j / sqrt(N)  (i <= j),

with j = 0..T-2, collected in θ = (log v2, log s_0..log s_{T-2}, η_ij), T(T+1)/2 numbers; the η_ij are
ordered column by column (j = 0, 1, ...; i = 0..j within a column). This θ (the Arnoldi coordinates of the backward covariance)
is not the θ of the paper, which denotes the weights (J, U, V) of the network. In this frame J^T / sqrt(N) acts on the Krylov
space as the upper-Hessenberg matrix H(θ) (`hessenberg`; its leading (T-1) x (T-1) block has the same eigenvalues as
the matrix C of App. B.1, eq:lin-restr, written in the readout basis: the learned eigenvalues λ_c), and with A_H = a I + g_tilde H(θ), the propagator in the frame,

    w_k = sqrt(N v2) [q_0 .. q_{T-1}] A_H^k e_0,    so    Q(θ)_{kk'} = v2 (A_H^k e_0) . (A_H^k' e_0)     (Sec. III A, eq:Qdef)

and the perpendicular parts of App. A.5 are |w_k^perp| / sqrt(N) = sqrt(v2) g_tilde^k s_0 ... s_{k-1}.

The law of θ under the standard Gaussian prior on (J, V) is a product (it follows from the fresh kicks z_k of
App. A.5, eq:app-cond): N v2 ~ χ²_N,
N s_j^2 ~ χ²_{N-j-1}, η_ij ~ N(0, 1/N). Per neuron, its large-N rate is

    R(θ) = (v2 - 1 - log v2)/2 + sum_j (s_j^2 - 1 - log s_j^2)/2 + sum_{i<=j} η_ij^2/2,

equal to minus the entropy, -𝒜(Q) of Sec. III B, eq:costA, at Q = Q(θ) (App. A.5, eq:app-pNfinal; App. F). θ = 0 is the untrained network: Q(0) = Q_0
(Sec. III B, eq:K0).

Conversely, given θ the rest of the network is free: under the Gaussian prior the Arnoldi frame is uniformly random
and J^T / sqrt(N) acts on the complement of span(q_0..q_{T-2}) as an independent Gaussian matrix, so a network with
coordinates θ is drawn exactly by `network_given_θ` (App. B.1; the finite-width theory spectra of Fig. 4, App. F).

Deliberately not here: the task term Ψ(Q) (in `theory`), nonlinear units (in `equivalence`), D > 1 readouts
(block Arnoldi, not needed by the paper's figures).

Public, in reading order:
    n_θ                   number of coordinates, T(T+1)/2
    hessenberg            H(θ), (T, T)
    backward_covariance   Q(θ), (T, T)
    covariance_factor     L(θ) with Q = L L^T, (T, T)
    gain_free_covariance  Q_v(θ) of the Gaussian equivalence, (T, T)
    rate                  R(θ) = -𝒜(Q(θ)), the large-N rate
    neg_log_prior         exact -log p_N(θ) at finite N
    sample_prior_θ        an exact draw of θ under the prior
    θ_from_network        θ of given weights (J, V), by Arnoldi
    network_given_θ       (J, V) of a network drawn from the exact conditional law of the prior given θ
    covariance_cost       -𝒜(Q), minus the entropy of Sec. III B, eq:costA, in Q coordinates (short T only)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from rnnbayes.config import Config
from rnnbayes.network import Weights

Array = jax.Array


def n_θ(T: int) -> int:
    """Number of Arnoldi coordinates: 1 (v2) + (T-1) (s_j) + T(T-1)/2 (η_ij) = T(T+1)/2."""
    return T * (T + 1) // 2


def hessenberg(θ: Array, T: int) -> Array:
    """H(θ): the upper-Hessenberg matrix of J^T / sqrt(N) in the Gram-Schmidt (Arnoldi) frame of the readouts.

    H[j+1, j] = s_j = exp(θ[1+j]),  H[i, j] = η_ij (i <= j <= T-2),  last column 0 (never reached by A_H^k e_0).

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates.
        T: sequence length.

    Returns:
        (T, T) matrix h.
    """
    rows, columns = _eta_indices(T)
    h = jnp.zeros((T, T)).at[rows, columns].set(θ[T:])
    return h.at[jnp.arange(1, T), jnp.arange(T - 1)].set(jnp.exp(θ[1:T]))


def backward_covariance(θ: Array, config: Config) -> Array:
    """The backward covariance Q(θ)_{kk'} = v2 (A_H^k e_0) . (A_H^k' e_0), A_H = a I + g_tilde H(θ) (Sec. III A, eq:Qdef).

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates.
        config: uses T, a, g_tilde.

    Returns:
        (T, T) backward covariance Q of the back-propagated readouts w_k = (A^T)^k V, lags k, k' = 0..T-1.
    """
    return _krylov_gram(θ, config.T, config.a, config.g_tilde)


def covariance_factor(θ: Array, config: Config) -> Array:
    """A factor L of the backward covariance, Q(θ) = L L^T, with rows L_k = sqrt(v2) A_H^k e_0 (lower triangular with positive
    diagonal: the Cholesky factor of Q).

    The coordinates of w_k / sqrt(N) in the Arnoldi frame: exact, with no factorization of the ill-conditioned Q.

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates.
        config: uses T, a, g_tilde.

    Returns:
        (T, T) matrix R.
    """
    return _krylov_factor(θ, config.T, config.a, config.g_tilde)


def gain_free_covariance(θ: Array, T: int) -> Array:
    """The gain-free backward covariance Q_v(θ)_{kk'} = v2 (H^k e_0) . (H^k' e_0) of v_k = (J^T / sqrt(N))^k V (Q_v is not
    in the paper, which writes the Gaussian equivalence in the w_k basis).

    `backward_covariance` with a = 0 and g_tilde = 1; the Gaussian equivalence is written in this basis. Since w_k = sum_j B_kj v_j with
    B_kj = binom(k, j) a^(k-j) g_tilde^j for any units, Q = B Q_v B^T, and at θ = 0, Q_v = I and Q = B B^T = Q_0
    (App. B.3, eq:app-K0binom). The rate R(θ) is the same function of θ.

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates.
        T: sequence length.

    Returns:
        (T, T) gain-free backward covariance Q_v, lags k, k' = 0..T-1; Q_v(0) = I.
    """
    return _krylov_gram(θ, T, 0.0, 1.0)


def rate(θ: Array, T: int) -> Array:
    """Large-N rate of the prior of θ, R(θ) = -𝒜(Q(θ)) >= 0.

    R = (v2 - 1 - log v2)/2 + sum_j (s_j^2 - 1 - log s_j^2)/2 + sum_{i<=j} η_ij^2/2           (= -𝒜(Q), Sec. III B, eq:costA)

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates.
        T: sequence length.

    Returns:
        Scalar rate, >= 0, zero at the prior mode θ = 0.
    """
    log_v2, log_s, η = θ[0], θ[1:T], θ[T:]
    return (0.5 * (jnp.exp(log_v2) - 1 - log_v2)
            + 0.5 * jnp.sum(jnp.exp(2 * log_s) - 1 - 2 * log_s)
            + 0.5 * jnp.sum(η ** 2))


def neg_log_prior(θ: Array, N: int, T: int) -> Array:
    """Exact -log p_N(θ) under the Gaussian prior on (J, V), up to a constant, Jacobian of the logs included.

    N v2 ~ χ²_N, N s_j^2 ~ χ²_{N-j-1} (j = 0..T-2), η_ij ~ N(0, 1/N)                         (App. A.5)

    -log p_N = N v2/2 - (N/2) log v2 + sum_j [N s_j^2/2 - (N-j-1) log s_j] + (N/2) sum η_ij^2

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates.
        N: number of neurons (N >= T).
        T: sequence length.

    Returns:
        Scalar. Per neuron, it differs from `rate` by sum_j ((j+1)/N) log s_j plus a constant.
    """
    log_v2, log_s, η = θ[0], θ[1:T], θ[T:]
    degrees = N - jnp.arange(T - 1) - 1                                          # N - j - 1, j = 0..T-2
    return (N / 2 * jnp.exp(log_v2) - N / 2 * log_v2
            + jnp.sum(N / 2 * jnp.exp(2 * log_s) - degrees * log_s)
            + N / 2 * jnp.sum(η ** 2))


def sample_prior_θ(key: Array, N: int, T: int) -> Array:
    """An exact draw of θ under the prior on (J, V): the product law of `neg_log_prior` (App. A.5).

    Args:
        key: jax.random key.
        N: number of neurons (N >= T).
        T: sequence length.

    Returns:
        (T(T+1)/2,) Arnoldi coordinates.
    """
    key_v, key_s, key_eta = jax.random.split(key, 3)
    v2 = jax.random.chisquare(key_v, N) / N
    s2 = jax.random.chisquare(key_s, N - jnp.arange(T - 1) - 1.0) / N
    η = jax.random.normal(key_eta, (n_θ(T) - T,)) / jnp.sqrt(N)
    return jnp.concatenate([jnp.log(v2)[None], 0.5 * jnp.log(s2), η])


def θ_from_network(weights: Weights, config: Config) -> Array:
    """θ of a given network: Arnoldi (Gram-Schmidt, twice) of J^T / sqrt(N) started at q_0 = V / |V|.

    v2 = |V|^2/N;  r = J^T q_j / sqrt(N) - sum_{i<=j} η_ij q_i,  η_ij = q_i . J^T q_j / sqrt(N),  s_j = |r|,
    q_{j+1} = r / s_j,  j = 0..T-2                                                          (App. A.5)

    Args:
        weights: the network; V must be (N,) (a single readout). U is not used.
        config: uses T.

    Returns:
        (T(T+1)/2,) Arnoldi coordinates; `backward_covariance(θ, config)` equals w w^T / N of `network.backward_readouts`.
    """
    J, _, V = weights
    if V.ndim != 1:
        raise ValueError(f"theta_from_network needs a single readout V of shape (N,), got {V.shape}")

    N, T = J.shape[0], config.T
    M = J.T / jnp.sqrt(N)
    frame = [V / jnp.linalg.norm(V)]
    log_s, η = [], []
    for j in range(T - 1):
        residual = M @ frame[j]
        coefficients = jnp.stack([q @ residual for q in frame])
        residual = residual - coefficients @ jnp.stack(frame)
        correction = jnp.stack([q @ residual for q in frame])                     # second pass: orthogonal to 1e-16
        residual = residual - correction @ jnp.stack(frame)
        η.append(coefficients + correction)
        log_s.append(jnp.log(jnp.linalg.norm(residual)))
        frame.append(residual / jnp.linalg.norm(residual))

    log_v2 = jnp.log(V @ V / N)
    return jnp.concatenate([log_v2[None], jnp.stack(log_s)] + η)


def network_given_θ(θ: Array, key: Array, N: int, T: int) -> tuple[Array, Array]:
    """A network (J, V) drawn from the law of the prior on (J, V) conditioned on its Arnoldi coordinates being θ.

    J^T / sqrt(N) = F H(θ)[:, :T-1] F_1^T + G (I - F_1 F_1^T),    V = sqrt(N v2) f_0,

    with F = [f_0 .. f_{T-1}] a uniformly random orthonormal (N, T) frame, F_1 its first T-1 columns and G an
    (N, N) matrix of independent N(0, 1/N) entries: the readouts fix J^T only on the Krylov directions f_0..f_{T-2},
    and the Gaussian prior leaves the rest independent (App. A.5 for θ, App. B.1 for the blocks of J, App. F). Then θ_from_network gives back θ, and
    the Krylov vectors v_k = (J^T / sqrt(N))^k V have the Gram matrix N gain_free_covariance(θ, T).

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates.
        key: jax.random key.
        N: number of neurons (N >= T).
        T: sequence length.

    Returns:
        (J (N, N), V (N,)).
    """
    key_frame, key_rest = jax.random.split(key)
    frame = _random_frame(key_frame, N, T)
    known = frame[:, :T - 1]
    G = jax.random.normal(key_rest, (N, N)) / jnp.sqrt(N)
    M = frame @ hessenberg(θ, T)[:, :T - 1] @ known.T + G @ (jnp.eye(N) - known @ known.T)      # J^T / sqrt(N)
    return jnp.sqrt(N) * M.T, jnp.sqrt(N * jnp.exp(θ[0])) * frame[:, 0]


def covariance_cost(Q: Array, config: Config) -> Array:
    """The rate of a backward covariance, -𝒜(Q) = [tr Σ_0^{-1} Q - T + log det Σ_0 - log det Q] / 2 (minus the entropy, Sec. III B, eq:costA).

    Σ_0(Q) = D^{-1} Σ_ζ D^{-T},  Σ_ζ = e_0 e_0^T + g_tilde^2 S Q S^T,  D = I - a S,  S the shift by one
    lag (App. A.3, eq:app-Sigzeta, eq:SigmaP): the covariance of the single-neuron process of Sec. III B, eq:oneneuron driven by noise of
    covariance Q.

    Args:
        Q: (T, T) positive-definite backward covariance.
        config: uses T, a, g_tilde.

    Returns:
        Scalar -𝒜(Q) >= 0; zero at Q = Q_0 = backward_covariance(0) (Sec. III B, eq:K0).

    Notes:
        Ill-conditioned at long T (cond(Q) grows like g_tilde^{-2T}; the Gram-Schmidt coordinates of
        App. F are well conditioned): use `rate` in θ coordinates
        there. This function is for short sequences and for checking `rate`.
    """
    Σ_0 = _Σ_0(Q, config)
    return 0.5 * (jnp.trace(jnp.linalg.solve(Σ_0, Q)) - config.T
                  + jnp.linalg.slogdet(Σ_0)[1] - jnp.linalg.slogdet(Q)[1])


def _Σ_0(Q: Array, config: Config) -> Array:
    """Σ_0(Q) = D^{-1} (e_0 e_0^T + g_tilde^2 S Q S^T) D^{-T}, D = I - a S (App. A.3, eq:app-Sigzeta, eq:SigmaP)."""
    T = config.T
    S = jnp.eye(T, k=-1)                                                         # (S x)_k = x_{k-1}
    D = jnp.eye(T) - config.a * S
    Σ_ζ = jnp.zeros((T, T)).at[0, 0].set(1.0) + config.g_tilde ** 2 * S @ Q @ S.T
    D_inverse = jnp.linalg.inv(D)                                                # unit lower triangular, exact
    return D_inverse @ Σ_ζ @ D_inverse.T


def _krylov_gram(θ: Array, T: int, a: float, g_tilde: float) -> Array:
    """v2 (A_H^k e_0) . (A_H^k' e_0) with A_H = a I + g_tilde H(θ): the Gram matrix of the Krylov vectors, (T, T)."""
    L = _krylov_factor(θ, T, a, g_tilde)
    return L @ L.T


def _krylov_factor(θ: Array, T: int, a: float, g_tilde: float) -> Array:
    """(T, T) matrix with rows sqrt(v2) A_H^k e_0, A_H = a I + g_tilde H(θ), so that its Gram matrix is the backward covariance."""
    A_H = a * jnp.eye(T) + g_tilde * hessenberg(θ, T)

    def lag_step(x_k: Array, _) -> tuple[Array, Array]:
        """A_H^{k+1} e_0 from A_H^k e_0; stores A_H^k e_0."""
        return A_H @ x_k, x_k

    _, krylov = jax.lax.scan(lag_step, jnp.eye(T)[0], None, length=T)          # (T, T): row k is A_H^k e_0
    return jnp.exp(θ[0] / 2) * krylov


def _random_frame(key: Array, N: int, T: int) -> Array:
    """(N, T) orthonormal columns, uniformly (Haar) distributed: QR of a Gaussian matrix, signs fixed by diag(R) > 0."""
    frame, R = jnp.linalg.qr(jax.random.normal(key, (N, T)))
    return frame * jnp.sign(jnp.diag(R))


def _eta_indices(T: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows i and columns j of the η_ij in θ order: column by column, j = 0..T-2, i = 0..j."""
    pairs = [(i, j) for j in range(T - 1) for i in range(j + 1)]
    return np.array([i for i, _ in pairs], dtype=int), np.array([j for _, j in pairs], dtype=int)
