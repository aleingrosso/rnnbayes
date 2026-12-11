"""Samplers of a Gibbs measure p(x) ~ exp(-E(x)): Metropolis-adjusted Langevin (MALA) and Hamiltonian Monte Carlo (HMC).

Both work on any JAX pytree x (the network `Weights`, or an array of coordinates θ) and take the energy as a function
x -> (E, ∇E), e.g. network.energy_and_gradient with the data fixed. They are exact: the Metropolis test makes p their
stationary law for every step size (PRX App. F).

    MALA  proposal x' = x - η ∇E(x) + sqrt(2η) z, z ~ N(0, I); accepted with probability
          min(1, exp(-E(x') + E(x) + log q(x | x') - log q(x' | x))),  q(x' | x) ~ exp(-|x' - x + η ∇E(x)|^2 / 4η).
    HMC   momentum p ~ N(0, I); n_leapfrog leapfrog steps of size ε (jittered by ±20% at every iteration);
          accepted with probability min(1, exp(H(x, p) - H(x', p'))),  H = E + |p|^2/2.

The step size is adapted during burn-in (the first third of the run by default), every `adapt_every` iterations,
by η -> η exp(acceptance - target); then frozen, so that the chain after burn-in is a time-homogeneous Markov chain.
Records are taken at the first iteration after burn-in and then every `record_every` iterations.

Preconditioning. A constant mass matrix M (HMC) or proposal covariance C = M^{-1} (MALA) is the same as sampling the
whitened variable u with x = L u, L L^T = C, at unit mass: E_u(u) = E(L u), ∇E_u = L^T ∇E. The chains below do exactly
that when given a `Preconditioner` (dense L for a flat state, such as the reduced posterior's θ with C = H^{-1} at the
mode; or one scale per entry for the full network). The step size is then in units of u: with C close
to the posterior covariance, start from η or ε of order 0.1-1 rather than the unpreconditioned defaults.

Deliberately not here: what is measured on the samples (a `record` function from the caller, see `observables`).

Public, in reading order:
    Chain                   the recorded values, final state, frozen step size and acceptance
    run_mala                a MALA chain
    run_hmc                 an HMC chain
    run_hmc_chains          several HMC chains of the same energy run together (vectorized), each as run_hmc
    map_start               a start near the mode, by Adam on E
    Preconditioner          x = to_x(u) and its inverse, linear
    dense_preconditioner    L = cholesky(C) for a flat state
    hessian_preconditioner  C = H^{-1} from the Hessian at the mode, without inverting H
    diagonal_preconditioner one scale per entry, any pytree
    mala_step               one MALA iteration
    hmc_step                one HMC iteration
"""
from __future__ import annotations

import functools
from typing import Any, Callable, NamedTuple

import jax
import jax.scipy.linalg
import jax.numpy as jnp
import numpy as np
import optax

Array = jax.Array
Pytree = Any
EnergyAndGradient = Callable[[Pytree], tuple[Array, Pytree]]


class Chain(NamedTuple):
    """The result of one chain.

    Attributes:
        records: what `record` returned at the recorded iterations, stacked along a new first axis (numpy arrays).
        final: the state x at the last iteration.
        step_size: the step size after burn-in (frozen).
        acceptance: the acceptance rate after burn-in.
    """

    records: Pytree
    final: Pytree
    step_size: float
    acceptance: float


def run_mala(energy_and_gradient: EnergyAndGradient, x0: Pytree, key: Array, n_steps: int,
             record: Callable[[Pytree], Pytree], record_every: int = 100, step_size: float = 1e-3,
             burn_in: int | None = None, adapt_every: int = 200, target_acceptance: float = 0.6,
             preconditioner: Preconditioner | None = None) -> Chain:
    """A MALA chain from x0.

    Args:
        energy_and_gradient: x -> (E(x), ∇E(x)), jit-compatible.
        x0: initial state, e.g. network.prior_weights.
        key: jax.random key.
        n_steps: total iterations, burn-in included.
        record: x -> values to keep (a pytree of arrays), called every `record_every` iterations after burn-in.
        record_every: recording interval.
        step_size: initial η.
        burn_in: iterations with step-size adaptation, not recorded; default n_steps // 3.
        adapt_every: adaptation interval.
        target_acceptance: target acceptance rate of the adaptation.
        preconditioner: sample x = L u (see the module docstring); None for none.

    Returns:
        Chain, with records and final state in x.
    """
    energy_and_gradient, x0, record, to_x = _whiten(energy_and_gradient, x0, record, preconditioner)
    step = functools.partial(mala_step, energy_and_gradient=energy_and_gradient)
    chain = _run(step, energy_and_gradient, x0, key, n_steps, record, record_every, step_size,
                 n_steps // 3 if burn_in is None else burn_in, adapt_every, target_acceptance, jitter=0.0)
    return chain._replace(final=to_x(chain.final))


def run_hmc(energy_and_gradient: EnergyAndGradient, x0: Pytree, key: Array, n_steps: int,
            record: Callable[[Pytree], Pytree], record_every: int = 5, step_size: float = 0.01, n_leapfrog: int = 10,
            burn_in: int | None = None, adapt_every: int = 20, target_acceptance: float = 0.7,
            jitter: float = 0.2, preconditioner: Preconditioner | None = None) -> Chain:
    """An HMC chain from x0.

    Args:
        energy_and_gradient: x -> (E(x), ∇E(x)), jit-compatible.
        x0: initial state.
        key: jax.random key.
        n_steps: total iterations (each with n_leapfrog gradient evaluations), burn-in included.
        record: x -> values to keep, called every `record_every` iterations after burn-in.
        record_every: recording interval.
        step_size: initial leapfrog step ε.
        n_leapfrog: leapfrog steps per iteration.
        burn_in: iterations with step-size adaptation, not recorded; default n_steps // 3.
        adapt_every: adaptation interval.
        target_acceptance: target acceptance rate of the adaptation.
        jitter: ε is multiplied by a uniform factor in [1 - jitter, 1 + jitter] at every iteration, which avoids
            periodic trajectories at a fixed ε.
        preconditioner: sample x = L u, i.e. mass matrix M = (L L^T)^{-1} (see the module docstring); None for none.

    Returns:
        Chain, with records and final state in x.
    """
    energy_and_gradient, x0, record, to_x = _whiten(energy_and_gradient, x0, record, preconditioner)
    step = functools.partial(hmc_step, n_leapfrog=n_leapfrog, energy_and_gradient=energy_and_gradient)
    chain = _run(step, energy_and_gradient, x0, key, n_steps, record, record_every, step_size,
                 n_steps // 3 if burn_in is None else burn_in, adapt_every, target_acceptance, jitter)
    return chain._replace(final=to_x(chain.final))


def run_hmc_chains(energy_and_gradient: EnergyAndGradient, x0s: list[Pytree], keys: list[Array], n_steps: int,
                   record: Callable[[Pytree], Pytree], record_every: int = 5, step_size: float = 0.01,
                   n_leapfrog: int = 10, burn_in: int | None = None, adapt_every: int = 20,
                   target_acceptance: float = 0.7, jitter: float = 0.2) -> list[Chain]:
    """Several HMC chains of one energy, run together on one device: chain i is run_hmc from x0s[i] with keys[i].

    The iterations of all chains are one vectorized computation (jax.vmap of the same HMC step), which uses a GPU,
    or the cores of a CPU, better than one chain at a time. Each chain keeps its own key and adapts its own step
    size, so chain i is the chain run_hmc gives from the same start and key, up to rounding (which, through the
    Metropolis test, eventually changes the trajectory but not its law).

    Args:
        energy_and_gradient: x -> (E(x), ∇E(x)), jit-compatible.
        x0s: the initial states, one per chain (pytrees of the same shapes).
        keys: one jax.random key per chain.
        n_steps, record, record_every, step_size, n_leapfrog, burn_in, adapt_every, target_acceptance, jitter: as in
            run_hmc, the same for every chain (no preconditioner).

    Returns:
        One Chain per start, in the order of x0s.
    """
    if len(x0s) != len(keys):
        raise ValueError(f"one key per start: {len(x0s)} starts, {len(keys)} keys")

    step = functools.partial(hmc_step, n_leapfrog=n_leapfrog, energy_and_gradient=energy_and_gradient)
    x0 = jax.tree.map(lambda *leaves: jnp.stack(leaves), *x0s)
    return _run_chains(step, energy_and_gradient, x0, jnp.stack(keys), n_steps, record, record_every, step_size,
                       n_steps // 3 if burn_in is None else burn_in, adapt_every, target_acceptance, jitter)


def map_start(energy_and_gradient: EnergyAndGradient, x0: Pytree, n_steps: int = 4000,
              learning_rate: float = 3e-3) -> Pytree:
    """A start near the posterior mode: n_steps of Adam on E from x0 (not an exact maximum a posteriori).

    Args:
        energy_and_gradient: x -> (E(x), ∇E(x)), jit-compatible.
        x0: initial state, e.g. network.prior_weights.
        n_steps: Adam steps.
        learning_rate: Adam learning rate.

    Returns:
        The state after n_steps, same pytree as x0.

    Notes:
        Not an exact minimizer: chains from here and from prior draws are compared to check equilibration.
    """
    optimizer = optax.adam(learning_rate)

    def adam_step(carry: tuple, _: None) -> tuple[tuple, None]:
        x, state = carry
        _, gradient = energy_and_gradient(x)
        updates, state = optimizer.update(gradient, state)
        return (optax.apply_updates(x, updates), state), None

    (x, _), _ = jax.jit(lambda x: jax.lax.scan(adam_step, (x, optimizer.init(x)), None, length=n_steps))(x0)
    return x


class Preconditioner(NamedTuple):
    """A constant linear change of variables x = to_x(u), with its inverse u = to_u(x).

    Attributes:
        to_x: u -> L u, linear.
        to_u: x -> L^{-1} x.
    """

    to_x: Callable[[Pytree], Pytree]
    to_u: Callable[[Pytree], Pytree]


def dense_preconditioner(covariance: Array) -> Preconditioner:
    """x = L u with L = cholesky(C), for a flat state x (n,): proposals with covariance ∝ C.

    Args:
        covariance: (n, n) positive-definite C, ideally close to the posterior covariance.

    Returns:
        Preconditioner.
    """
    L = jnp.linalg.cholesky(covariance)
    return Preconditioner(to_x=lambda u: L @ u,
                          to_u=lambda x: jax.scipy.linalg.solve_triangular(L, x, lower=True))


def hessian_preconditioner(hessian: Array) -> Preconditioner:
    """C = H^{-1} from the Hessian of E at the mode (the metric is the Hessian at the mode).

    With H = R R^T (Cholesky), C = R^{-T} R^{-1}, so L = R^{-T}: x = R^{-T} u and u = R^T x, with no inverse of H.

    Args:
        hessian: (n, n) positive-definite H.

    Returns:
        Preconditioner.
    """
    R = jnp.linalg.cholesky(hessian)
    return Preconditioner(to_x=lambda u: jax.scipy.linalg.solve_triangular(R.T, u, lower=False),
                          to_u=lambda x: R.T @ x)


def diagonal_preconditioner(scales: Pytree) -> Preconditioner:
    """x = scales * u entry by entry, for any pytree (e.g. a Weights of posterior standard deviations).

    Args:
        scales: positive arrays with the structure and shapes of the state.

    Returns:
        Preconditioner.
    """
    return Preconditioner(to_x=lambda u: jax.tree.map(jnp.multiply, scales, u),
                          to_u=lambda x: jax.tree.map(jnp.divide, x, scales))


def mala_step(key: Array, x: Pytree, E: Array, gradient: Pytree, step_size: float,
              energy_and_gradient: EnergyAndGradient) -> tuple[Pytree, Array, Pytree, Array]:
    """One MALA iteration: propose x' = x - η ∇E + sqrt(2η) z, accept with the Metropolis-Hastings probability.

    Args:
        key: jax.random key.
        x: current state; E, gradient: its energy and gradient.
        step_size: η.
        energy_and_gradient: x -> (E, ∇E).

    Returns:
        (x, E, gradient, accepted) after the iteration; a proposal with a non-finite energy is rejected.
    """
    key_z, key_u = jax.random.split(key)
    z = _normal_like(key_z, x)
    proposal = jax.tree.map(lambda x_i, g_i, z_i: x_i - step_size * g_i + jnp.sqrt(2 * step_size) * z_i, x, gradient, z)
    E_proposal, gradient_proposal = energy_and_gradient(proposal)
    log_ratio = _mala_log_acceptance(x, E, proposal, E_proposal, gradient_proposal, z, step_size)
    accepted = jnp.isfinite(log_ratio) & (jnp.log(jax.random.uniform(key_u)) < log_ratio)
    return _select(accepted, (proposal, E_proposal, gradient_proposal), (x, E, gradient)) + (accepted,)


def hmc_step(key: Array, x: Pytree, E: Array, gradient: Pytree, step_size: float, n_leapfrog: int,
             energy_and_gradient: EnergyAndGradient) -> tuple[Pytree, Array, Pytree, Array]:
    """One HMC iteration: fresh momentum, n_leapfrog leapfrog steps of size ε, Metropolis test on H = E + |p|^2/2.

    Args:
        key: jax.random key.
        x: current state; E, gradient: its energy and gradient.
        step_size: ε.
        n_leapfrog: number of leapfrog steps.
        energy_and_gradient: x -> (E, ∇E).

    Returns:
        (x, E, gradient, accepted) after the iteration; a trajectory ending at a non-finite H is rejected.
    """
    key_p, key_u = jax.random.split(key)
    p0 = _normal_like(key_p, x)

    def leapfrog(_, state):
        """Half kick, drift, half kick."""
        x_l, p_l, _, gradient_l = state
        p_l = jax.tree.map(lambda p_i, g_i: p_i - step_size / 2 * g_i, p_l, gradient_l)
        x_l = jax.tree.map(lambda x_i, p_i: x_i + step_size * p_i, x_l, p_l)
        E_l, gradient_l = energy_and_gradient(x_l)
        p_l = jax.tree.map(lambda p_i, g_i: p_i - step_size / 2 * g_i, p_l, gradient_l)
        return x_l, p_l, E_l, gradient_l

    x_end, p_end, E_end, gradient_end = jax.lax.fori_loop(0, n_leapfrog, leapfrog, (x, p0, E, gradient))
    log_ratio = E + _half_square(p0) - E_end - _half_square(p_end)
    accepted = jnp.isfinite(log_ratio) & (jnp.log(jax.random.uniform(key_u)) < log_ratio)
    return _select(accepted, (x_end, E_end, gradient_end), (x, E, gradient)) + (accepted,)


def _whiten(energy_and_gradient: EnergyAndGradient, x0: Pytree, record: Callable, preconditioner: Preconditioner | None
            ) -> tuple[EnergyAndGradient, Pytree, Callable, Callable]:
    """The energy, start, record function and map back to x for sampling u, x = to_x(u); unchanged without one."""
    if preconditioner is None:
        return energy_and_gradient, x0, record, lambda x: x

    to_x = preconditioner.to_x

    def energy_and_gradient_u(u: Pytree) -> tuple[Array, Pytree]:
        """E(L u) and its gradient L^T ∇E(L u), the transpose applied by the pullback of the linear map."""
        E, gradient_x = energy_and_gradient(to_x(u))
        _, pullback = jax.vjp(to_x, u)
        return E, pullback(gradient_x)[0]

    return energy_and_gradient_u, preconditioner.to_u(x0), lambda u: record(to_x(u)), to_x


def _run(step: Callable, energy_and_gradient: EnergyAndGradient, x0: Pytree, key: Array, n_steps: int,
         record: Callable[[Pytree], Pytree], record_every: int, step_size: float, burn_in: int, adapt_every: int,
         target_acceptance: float, jitter: float) -> Chain:
    """The chain loop shared by MALA and HMC: adapt during burn-in, then record every `record_every` iterations.

    Iterations run in compiled blocks (`_block`): one adaptation interval during burn-in, one recording interval
    after it. Acceptance counts stay on the device until the end, so a block costs two dispatches and no wait.
    """
    advance = jax.jit(functools.partial(_block, step=step, jitter=jitter), static_argnames="length")
    observe = jax.jit(record)
    state = (x0, *energy_and_gradient(x0))
    k = 0
    while k < burn_in:
        length = min(adapt_every, burn_in - k)
        state, key, n_accepted = advance(state, key, step_size, length=length)
        step_size *= float(np.exp(int(n_accepted) / length - target_acceptance))
        k += length

    records, accepted = [], []
    while k < n_steps:
        records.append(observe(state[0]))
        length = min(record_every, n_steps - k)
        state, key, n_accepted = advance(state, key, step_size, length=length)
        accepted.append(n_accepted)
        k += length

    host = jax.device_get(records)                                          # one copy; jnp.stack of many arrays is slow
    stacked = jax.tree.map(lambda *values: np.stack(values), *host) if records else None
    return Chain(records=stacked, final=state[0], step_size=step_size,
                 acceptance=float(sum(accepted)) / max(n_steps - burn_in, 1))


def _run_chains(step: Callable, energy_and_gradient: EnergyAndGradient, x0: Pytree, keys: Array, n_steps: int,
                record: Callable[[Pytree], Pytree], record_every: int, step_size: float, burn_in: int,
                adapt_every: int, target_acceptance: float, jitter: float) -> list[Chain]:
    """`_run` for C chains at once: x0 and keys carry a leading chain axis, step sizes are one per chain."""
    def block(state: tuple, key: Array, step_size_i: Array, length: int) -> tuple[tuple, Array, Array]:
        return _block(state, key, step_size_i, length, step=step, jitter=jitter)

    advance = jax.jit(jax.vmap(block, in_axes=(0, 0, 0, None)), static_argnums=3)
    observe = jax.jit(jax.vmap(record))
    state = (x0, *jax.vmap(energy_and_gradient)(x0))
    step_sizes = np.full(len(keys), float(step_size))
    k = 0
    while k < burn_in:
        length = min(adapt_every, burn_in - k)
        state, keys, n_accepted = advance(state, keys, jnp.asarray(step_sizes), length)
        step_sizes = step_sizes * np.exp(np.asarray(n_accepted) / length - target_acceptance)   # each chain its own
        k += length

    records, accepted = [], []
    while k < n_steps:
        records.append(observe(state[0]))
        length = min(record_every, n_steps - k)
        state, keys, n_accepted = advance(state, keys, jnp.asarray(step_sizes), length)
        accepted.append(n_accepted)
        k += length

    host = jax.device_get(records)
    stacked = jax.tree.map(lambda *values: np.stack(values, axis=1), *host) if records else None  # (C, n_records, ...)
    acceptance = np.sum(jax.device_get(accepted), axis=0) / max(n_steps - burn_in, 1) if accepted else np.zeros(len(keys))
    return [Chain(records=None if stacked is None else jax.tree.map(lambda leaf: leaf[i], stacked),
                  final=jax.tree.map(lambda leaf: leaf[i], state[0]), step_size=float(step_sizes[i]),
                  acceptance=float(acceptance[i])) for i in range(len(keys))]


def _block(state: tuple, key: Array, step_size: float, length: int, step: Callable,
           jitter: float) -> tuple[tuple, Array, Array]:
    """`length` iterations at a fixed step size (each jittered by a factor in [1 - jitter, 1 + jitter]), by lax.scan.

    Returns the final (x, E, gradient), the key for the next block, and the number of accepted proposals.
    """
    def iteration(carry: tuple, key_k: Array) -> tuple[tuple, Array]:
        key_step, key_jitter = jax.random.split(key_k)
        factor = 1.0 + jitter * jax.random.uniform(key_jitter, minval=-1.0, maxval=1.0)
        ε = (step_size * factor).astype(carry[1].dtype)            # the precision of the state (float64 unless float32)
        x, E, gradient, accepted = step(key_step, *carry, ε)
        return (x, E, gradient), accepted

    key, key_block = jax.random.split(key)
    state, accepted = jax.lax.scan(iteration, state, jax.random.split(key_block, length))
    return state, key, jnp.sum(accepted)


def _mala_log_acceptance(x: Pytree, E: Array, proposal: Pytree, E_proposal: Array, gradient_proposal: Pytree,
                         z: Pytree, step_size: float) -> Array:
    """log of the MH ratio: -E(x') + E(x) + log q(x | x') - log q(x' | x), with log q(x' | x) = -|z|^2/2 (+ const)."""
    reverse = jax.tree.map(lambda x_i, xp_i, gp_i: jnp.sum((x_i - xp_i + step_size * gp_i) ** 2),
                           x, proposal, gradient_proposal)
    log_q_reverse = -sum(jax.tree.leaves(reverse)) / (4 * step_size)
    return -E_proposal + E + log_q_reverse + _half_square(z)


def _normal_like(key: Array, x: Pytree) -> Pytree:
    """Independent standard Gaussians with the structure and shapes of x."""
    leaves, structure = jax.tree.flatten(x)
    keys = jax.random.split(key, len(leaves))
    return jax.tree.unflatten(structure, [jax.random.normal(k, leaf.shape, leaf.dtype) for k, leaf in zip(keys, leaves)])


def _half_square(p: Pytree) -> Array:
    """|p|^2 / 2 summed over all leaves."""
    return sum(jnp.sum(leaf ** 2) for leaf in jax.tree.leaves(p)) / 2


def _select(condition: Array, if_true: tuple, if_false: tuple) -> tuple:
    """Elementwise choice between two tuples of pytrees (the accepted or the current state)."""
    return jax.tree.map(lambda a, b: jnp.where(condition, a, b), if_true, if_false)
