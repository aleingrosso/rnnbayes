"""The spectral threshold of the single pulse: the leading learned eigenvalue λ_c, and the α_c (= P/N0) where |λ_c| = 1.

For the single pulse the data enter the free energy only through the eigenvalues d of the pulse Gram matrix and the
rotated targets (App. B.3, eq:fdpsi). For isotropic inputs and a teacher y(t) = c_{t-1} u . ξ(1) with |u|^2 = N0, Ψ/N has a
deterministic large-N limit, the Marchenko-Pastur average (App. B.1, the large-N curves of Fig. 5a,c):

    Ψ/N -> α ∫ dρ_MP(d) [ d c^T (d Q + I/β)^{-1} c + log det(d Q + I/β) ],

ρ_MP the law of the nonzero eigenvalues of the P x P Gram matrix (ratio α = P/N0, support (1 ± sqrt(α))^2, weight
min(1, 1/α); the atom at d = 0 adds a constant). Two limits of it fix the ends of the threshold curve α_c(β):

    high temperature, β -> 0 at κ = α β fixed (here κ is the product α β, not the activity cost of Config):   Ψ/N -> κ c^T (I + κ Q)^{-1} c + log det(I + κ Q)   (App. B.1)
    zero temperature, β -> ∞ at α < 1:          Ψ/N -> α [ c^T Q^{-1} c + log det Q ] + const

In each case the saddle point minimizes R(θ) + (Ψ/N)/2 (minus Sec. III B, eq:summary), and λ_c is the learned eigenvalue of
largest modulus, an eigenvalue of the (T-1) x (T-1) matrix C of J^T / sqrt(N) on span(w_0..w_{T-2}) (Sec. IV A;
App. B.1, eq:lin-restr).

Deliberately not here: data sets (`tasks`), the finite-data saddle point (`theory`), files.

Public, in reading order:
    leading_eigenvalue          λ_c, the learned eigenvalue of largest modulus
    marchenko_pastur_quadrature nodes and weights of ρ_MP
    large_N_energy              Ψ/N, Marchenko-Pastur average
    high_temperature_energy     Ψ/N at β -> 0, κ = α β fixed
    zero_temperature_energy     Ψ/N at β -> ∞
    large_N_saddle_point        θ minimizing R(θ) + (Ψ/N)/2 for one of these energies
    thin_pulse_basis            the pulse eigenbasis without its zero modes (P > N0 allowed)
    first_crossing              the parameter where a radius first reaches 1, on a grid then by Brent's method
"""
from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import brentq

from rnnbayes import backward, observables, theory
from rnnbayes.config import Config

Array = jax.Array


def leading_eigenvalue(θ: Array, T: int) -> complex:
    """λ_c: the learned eigenvalue of largest modulus, of the matrix C of App. B.1, eq:lin-restr.

    Args:
        θ: (T(T+1)/2,) Arnoldi coordinates at the saddle point.
        T: sequence length.

    Returns:
        λ_c in units of J/sqrt(N); |λ_c| > 1 is an outlier of the spectrum.
    """
    λ = np.asarray(observables.learned_eigenvalues(jnp.asarray(θ), T))
    return complex(λ[np.argmax(np.abs(λ))])


def marchenko_pastur_quadrature(α: float, n_nodes: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Nodes d and weights of the nonzero part of the Marchenko-Pastur law of ratio α.

    ρ_MP(d) = sqrt((d_+ - d)(d - d_-)) / (2π α d),  d_± = (1 ± sqrt(α))^2; Gauss-Legendre in the angle φ,
    d = m + r cos φ, which removes the square-root edges.

    Args:
        α: ratio P/N0 > 0.
        n_nodes: quadrature nodes.

    Returns:
        (d, weights), each (n_nodes,); sum(weights) = min(1, 1/α), sum(weights d) = 1.
    """
    lower, upper = (1 - np.sqrt(α)) ** 2, (1 + np.sqrt(α)) ** 2
    m, r = (lower + upper) / 2, (upper - lower) / 2
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    φ = (x + 1) * np.pi / 2
    d = m + r * np.cos(φ)
    return d, w * np.pi / 2 * r ** 2 * np.sin(φ) ** 2 / (2 * np.pi * α * d)


def large_N_energy(Q: Array, α: float, β: float, c: Array, n_nodes: int = 600) -> Array:
    """Ψ/N = α ∫ dρ_MP(d) [d c^T (d Q + I/β)^{-1} c + log det(d Q + I/β)] (App. B.3, eq:fdpsi with the
    Marchenko-Pastur law of d_i and κ_i^2 = 1, App. B.1).

    Args:
        Q: (T, T) backward covariance.
        α: P/N0.
        β: likelihood precision.
        c: (T,) teacher filter.
        n_nodes: quadrature nodes.

    Returns:
        Scalar Ψ/N, without the θ-independent atom at d = 0.
    """
    d, weights = marchenko_pastur_quadrature(α, n_nodes)
    T = Q.shape[0]
    blocks = d[:, None, None] * Q + jnp.eye(T) / β                                      # (n_nodes, T, T)
    fit = d * jnp.einsum("i,nij,j->n", c, jnp.linalg.inv(blocks), c)
    return α * jnp.sum(weights * (fit + jnp.linalg.slogdet(blocks)[1]))


def high_temperature_energy(Q: Array, κ: float, c: Array) -> Array:
    """Ψ/N at β -> 0 with κ = α β fixed: κ c^T (I + κ Q)^{-1} c + log det(I + κ Q) (App. B.1), up to a constant.

    Args:
        Q: (T, T) backward covariance.
        κ: α β.
        c: (T,) teacher filter.

    Returns:
        Scalar.
    """
    M = jnp.eye(Q.shape[0]) + κ * Q
    return κ * c @ jnp.linalg.solve(M, c) + jnp.linalg.slogdet(M)[1]


def zero_temperature_energy(Q: Array, α: float, c: Array) -> Array:
    """Ψ/N at β -> ∞ and α < 1: α [c^T Q^{-1} c + log det Q], up to a constant.

    Every Marchenko-Pastur eigenvalue is positive for α < 1, so (d Q + I/β)^{-1} -> (d Q)^{-1}.

    Args:
        Q: (T, T) backward covariance.
        α: P/N0, < 1.
        c: (T,) teacher filter.

    Returns:
        Scalar.
    """
    return α * (c @ jnp.linalg.solve(Q, c) + jnp.linalg.slogdet(Q)[1])


def large_N_saddle_point(energy: Callable[[Array], Array], config: Config, n_starts: int = 3) -> theory.SaddlePoint:
    """The minimum over θ of R(θ) + energy(Q(θ))/2, the large-N free energy per neuron (minus Sec. III B, eq:summary).

    Args:
        energy: Q -> Ψ/N, e.g. lambda Q: large_N_energy(Q, α, β, c).
        config: uses T, a, g_tilde.
        n_starts: θ = 0 and n_starts - 1 random starts (theory.saddle_point).

    Returns:
        SaddlePoint (F per neuron).
    """
    def F(θ: Array) -> Array:
        return backward.rate(θ, config.T) + energy(backward.backward_covariance(θ, config)) / 2

    return theory.saddle_point(F, backward.n_θ(config.T), n_starts)


def thin_pulse_basis(ξ: Array, y: Array) -> theory.PulseBasis:
    """The pulse eigenbasis restricted to the min(P, N0) nonzero eigenvalues, from a thin SVD of the pulses.

    The pulses ξ^μ(1) = sum_i sqrt(d_i) o_i^μ e_i; the left singular vectors o_i are the eigenvectors of the Gram
    matrix with eigenvalue d_i. A zero mode adds β|ỹ_i|^2 - T log β to Ψ, independent of Q, so leaving the zero modes
    out does not move the saddle point; it is the only way to the large P of the high-temperature end (P >> N0).

    Args:
        ξ: (P, T, N0) inputs with only ξ(1) nonzero.
        y: (P, T) targets.

    Returns:
        PulseBasis with d (min(P, N0),), O (P, min(P, N0)) and y_rotated (min(P, N0), T).
    """
    O, singular_values, _ = jnp.linalg.svd(ξ[:, 0], full_matrices=False)
    return theory.PulseBasis(d=singular_values ** 2, O=O, y_rotated=O.T @ y)


def first_crossing(radius: Callable[[float], float], grid: np.ndarray) -> float:
    """The parameter x where radius(x) first reaches 1: scan the grid, then Brent's method in log x.

    Args:
        radius: x -> |λ_c| at x (e.g. α, or κ = α β).
        grid: (n,) increasing positive values of x.

    Returns:
        x_c, to relative 1e-10; nan if radius stays below 1 on the grid or is already >= 1 at its first point.
    """
    values = np.array([radius(x) for x in grid])
    above = np.flatnonzero(values >= 1)
    if len(above) == 0 or above[0] == 0:
        return float("nan")

    k = above[0]
    log_x = brentq(lambda t: radius(float(np.exp(t))) - 1, np.log(grid[k - 1]), np.log(grid[k]), xtol=1e-10)
    return float(np.exp(log_x))
