"""The network: its weights, forward dynamics, back-propagated readouts, and the energy whose Gibbs measure we sample.

Model (PRX Sec. II, eq:model, eq:euler; leak a, coupling strength g_tilde; paper time t = 1..T, array index t-1):

    h(0) = 0,    h(t) = a h(t-1) + g_tilde J φ(h(t-1)) / sqrt(N) + U ξ(t),    y(t) = V . φ(h(t)) / sqrt(N)

with g_tilde = (1 - a) g; Config stores dt = 1 - a. h are the fields, φ(h) the activities. For linear units the map is h(t) = A h(t-1) + U ξ(t), A = a I + g_tilde J / sqrt(N).
The inputs ξ already carry the 1/sqrt(N0) (see `tasks`). The energy is the cost of PRX Sec. II, eq:cost, plus an optional
activity cost (not in the PRX; κ = 0 by default, which is the PRX model):

    E(J, U, V) = β/2 sum_{μ, t observed} |y^μ(t) - y*^μ(t)|^2 + κ sum_{μ,t} |h^μ(t)|^2 + (|J|^2 + |U|^2 + |V|^2)/2,

where the observed steps are all t, or t = T only for Config.observed = "last" (sequential MNIST, PRX App. D.1),
and the Gibbs measure p ~ exp(-E) is the posterior sampled by `samplers`.

Units (Config.units): lin, φ(h) = h; erf, φ(h) = erf(sqrt(π) h / 2) (slope 1 at h = 0, like lin); relu, max(h, 0).

Readouts: V is (N,) for one output, as in the papers, or (N, D) for D outputs; then y has a last axis of length D
and w_k is (N, D). Every function below works for both shapes.

Time loops use jax.lax.scan over a named one-step function, so that compiling does not unroll T copies of the step
(long sequences, T ~ 60, would otherwise compile slowly).

Deliberately not here: the samplers, the theory, and observables of sampled networks (spectra, test error, kernel).

Public, in reading order:
    Weights              the weights (J, U, V), a JAX pytree
    prior_weights        a draw from the standard Gaussian prior
    φ                    the unit nonlinearity
    activities           the fields h(t), t = 1..T (equal to the activities φ(h) for linear units)
    outputs              y(t) = V . φ(h(t)) / sqrt(N)
    propagator           A = a I + g_tilde J / sqrt(N)
    backward_readouts    w_k = (A^T)^k V, k = 0..T-1
    energy               E(J, U, V)
    energy_and_gradient  E and its gradient with respect to the weights
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from rnnbayes.config import UNITS, Config

Array = jax.Array


class Weights(NamedTuple):
    """The weights of one network; a NamedTuple, so JAX differentiates and maps over it like a tuple of arrays.

    Attributes:
        J: (N, N) recurrent weights, entering the dynamics as J / sqrt(N).
        U: (N, N0) input weights.
        V: (N,) readout weights, or (N, D) for D outputs; entering the output as V / sqrt(N).
    """

    J: Array
    U: Array
    V: Array


def prior_weights(key: Array, N: int, N0: int, D: int | None = None) -> Weights:
    """A draw from the prior 𝒫(θ) ∝ exp(-(|J|^2 + |U|^2 + |V|^2)/2): independent standard Gaussian entries (PRX Sec. II).

    Args:
        key: jax.random key.
        N: number of neurons.
        N0: input dimension.
        D: number of outputs; None (the default) gives a single output with V of shape (N,).

    Returns:
        Weights with shapes (N, N), (N, N0), and (N,) or (N, D).
    """
    key_J, key_U, key_V = jax.random.split(key, 3)
    V_shape = (N,) if D is None else (N, D)
    return Weights(J=jax.random.normal(key_J, (N, N)),
                   U=jax.random.normal(key_U, (N, N0)),
                   V=jax.random.normal(key_V, V_shape))


def φ(h: Array, units: str) -> Array:
    """The unit nonlinearity φ(h), elementwise.

    lin: h;  erf: erf(sqrt(π) h / 2), scaled so that φ'(0) = 1;  relu: max(h, 0)        (PRX App. D.1)

    Args:
        h: array of any shape.
        units: "lin", "erf" or "relu".

    Returns:
        Array of the shape of h.
    """
    if units == "lin":
        return h

    if units == "erf":
        return jax.scipy.special.erf(jnp.sqrt(jnp.pi) / 2 * h)

    if units == "relu":
        return jnp.maximum(h, 0.0)

    raise ValueError(f"units must be one of {UNITS}, got {units!r}")


def activities(weights: Weights, ξ: Array, config: Config) -> Array:
    """The fields h(t), t = 1..T, of every input sequence.

    h(0) = 0,  h(t) = a h(t-1) + g_tilde J φ(h(t-1)) / sqrt(N) + U ξ(t)                  (PRX Sec. II, eq:model)

    Args:
        weights: the network.
        ξ: (P, T, N0) inputs, ξ[μ, t-1] = ξ^μ(t).
        config: uses a, g_tilde, units.

    Returns:
        (P, T, N) fields, h[μ, t-1] = h^μ(t).
    """
    J, U, _ = weights
    N = J.shape[0]
    drive = jnp.swapaxes(ξ @ U.T, 0, 1)            # (T, P, N): U ξ(t); time first, the axis scan runs over

    def euler_step(h_previous: Array, drive_t: Array) -> tuple[Array, Array]:
        """h(t) from h(t-1); returned twice, as the carry and as the stored value."""
        h = config.a * h_previous + config.g_tilde * φ(h_previous, config.units) @ J.T / jnp.sqrt(N) + drive_t
        return h, h

    h_zero = jnp.zeros_like(drive[0])                # h(0) = 0, so h(1) = U ξ(1) since φ(0) = 0 for every unit
    _, h = jax.lax.scan(euler_step, h_zero, drive)
    return jnp.swapaxes(h, 0, 1)


def outputs(weights: Weights, ξ: Array, config: Config) -> Array:
    """Outputs y(t) = V . φ(h(t)) / sqrt(N), t = 1..T (PRX Sec. II, eq:model).

    Args:
        weights: the network.
        ξ: (P, T, N0) inputs.
        config: uses a, g_tilde, units.

    Returns:
        (P, T) outputs, y[μ, t-1] = y^μ(t); (P, T, D) when V is (N, D).
    """
    return _readout(activities(weights, ξ, config), weights.V, config.units)


def propagator(J: Array, config: Config) -> Array:
    """One-step propagator of the linear map, A = a I + g_tilde J / sqrt(N) (PRX Sec. II, eq:euler).

    Args:
        J: (N, N) recurrent weights.
        config: uses a, g_tilde.

    Returns:
        (N, N) matrix A.
    """
    N = J.shape[0]
    return config.a * jnp.eye(N) + config.g_tilde * J / jnp.sqrt(N)


def backward_readouts(weights: Weights, config: Config) -> Array:
    """Back-propagated readouts w_k = (A^T)^k V, k = 0..T-1.

    w_0 = V,  w_{k+1} = a w_k + g_tilde J^T w_k / sqrt(N)                                    (PRX Sec. III, eq:ydirect; App. A.3, eq:app-wdef)

    Args:
        weights: the network (U is not used).
        config: uses a, g_tilde, T.

    Returns:
        (T, N) array, row k is w_k; (T, N, D) when V is (N, D). The kernel of PRX Sec. III A, eq:Qdef is Q = w w^T / N.

    Notes:
        Defined by the linear propagator A for every unit type, as in the paper.
    """
    J, _, V = weights
    N = J.shape[0]

    def backward_step(w_k: Array, _) -> tuple[Array, Array]:
        """w_{k+1} from w_k; stores w_k, so the scan returns w_0..w_{T-1}."""
        w_next = config.a * w_k + config.g_tilde * J.T @ w_k / jnp.sqrt(N)
        return w_next, w_k

    _, w = jax.lax.scan(backward_step, V, None, length=config.T)
    return w


def energy(weights: Weights, ξ: Array, y: Array, config: Config) -> Array:
    """The cost E of PRX Sec. II, eq:cost, with the optional activity cost (not in the PRX):

    E = β/2 sum_{μ, t observed} |y^μ(t) - y*^μ(t)|^2 + κ sum_{μ,t} |h^μ(t)|^2 + (|J|^2 + |U|^2 + |V|^2)/2

    Args:
        weights: the network.
        ξ: (P, T, N0) training inputs.
        y: (P, T) training targets y*; (P, T, D) when V is (N, D). Entries at unobserved steps are not used.
        config: uses β, κ, a, g_tilde, units, observed.

    Returns:
        Scalar E; the posterior is p ~ exp(-E).
    """
    h = activities(weights, ξ, config)
    errors = (_readout(h, weights.V, config.units) - y)[:, config.observed_steps]
    weight_norm = sum(jnp.sum(w ** 2) for w in weights)
    return config.β / 2 * jnp.sum(errors ** 2) + config.κ * jnp.sum(h ** 2) + weight_norm / 2


def energy_and_gradient(weights: Weights, ξ: Array, y: Array, config: Config) -> tuple[Array, Weights]:
    """E and its gradient (dE/dJ, dE/dU, dE/dV), by automatic differentiation of `energy`.

    Args:
        weights, ξ, y, config: as in `energy`.

    Returns:
        (E, gradient), the gradient a Weights of the same shapes as `weights`.

    Notes:
        To jit, mark the config static: jax.jit(energy_and_gradient, static_argnames="config").
    """
    return jax.value_and_grad(energy)(weights, ξ, y, config)


def _readout(h: Array, V: Array, units: str) -> Array:
    """y = V . φ(h) / sqrt(N) for activities h (P, T, N): (P, T), or (P, T, D) when V is (N, D)."""
    return φ(h, units) @ V / jnp.sqrt(V.shape[0])
