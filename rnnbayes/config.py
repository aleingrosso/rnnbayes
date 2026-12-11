"""The settings of one run: network size, data, dynamics and theory options, in one frozen object.

A `Config` says *what* is computed (which network, which data, which theory); how long a sampler runs or how a figure
is drawn is not part of it. Every other module takes a `Config` (or a few of its numbers) instead of reading
environment variables or module constants, and `store` uses `Config.key()` to find results already computed.

The network is the leaky network of PRX Sec. II, eq:model, h(t) = a h(t-1) + (g_tilde/sqrt(N)) J φ(h(t-1)) + U ξ(t), with
leak a and coupling strength g_tilde = (1 - a) g. Config stores dt = 1 - a, which is the Euler step Δt of the
continuous-time network (PRX Sec. II, App. E); α = P / N (PRX Sec. II, where α = P / N0 and N0 = N).

Deliberately not here: task-specific teacher parameters (in `tasks`), sampler settings (passed to `samplers`), and
plotting choices (in the figure scripts).

Public, in reading order:
    Config      the frozen settings, with derived quantities a, g_tilde, α and the input dimension
    Config.key  a short, stable hash identifying the run
    Config.observed_steps  the array indices of the steps with a target
    Config.data_seed       the seed the data are drawn from (config.seed, or a seed per α)
    Config.chain_seed_offset  the offset of the chain keys (0, or one per α)
    DAMPED_TASKS           the tasks whose teacher config.teacher_damping damps
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np

UNITS = ("lin", "erf", "relu")
EQUIVALENCES = ("sur", "old")
DAMPED_TASKS = ("pulse", "seq", "hm", "smooth")   # teachers r^k cos(π k/2) (smooth: r^k cos(π k dt)), r = teacher_damping
PRX_DAMPING = 0.85                                 # r of the PRX teacher 0.85^k cos(π k/2), poles ±0.85i (PRX Table I)
TEACHER_NORMS = ("unit", "drawn")
OBSERVED = ("all", "last")
SEED_PER_α_DATA, SEED_PER_α_CHAINS = 1000, 10 ** 5   # seed offsets per 100 α of the option seed_per_α


@dataclasses.dataclass(frozen=True)
class Config:
    """Settings of one run. Frozen: change a setting with `dataclasses.replace(config, P=200)`.

    Args:
        N: number of neurons.
        P: number of training sequences (an integer, so the data set is exact; α = P/N is derived).
        T: sequence length, time steps t = 1..T.
        N0: input dimension when it differs from N; None (the default of the papers) means N0 = N, and an N0 equal
            to N is stored as None. Read the input dimension as `config.input_dimension`.
        P_test: number of test sequences.
        g: gain of the recurrent couplings; 0.9, the default, is the gain of most PRX experiments (Fig. 4 also
            uses g = 0.4 and 0.5; never g = 1 in new runs).
        dt: 1 - a, the leak a = 1 - dt (the Euler step Δt of PRX App. E). The PRX uses a = 0.5, a = 0.75 in Figs. 1 and 3,
            and a = 1 - Δt at four step sizes in Fig. 12.
        β: likelihood precision (inverse temperature of the training error).
        κ: activity cost κ sum_{μ,t} |h^μ(t)|^2 added to the energy (not in the PRX);
            0, the default, is the PRX model.
        units: unit nonlinearity φ, one of "lin", "erf" (erf(sqrt(π) h / 2)), "relu".
        task: name of the inputs-and-teacher setting; checked by `tasks`, which defines the names.
        input_scale: amplitude of the inputs of the task "smooth"; 1 for every other task.
        equivalence: the fixed-data Gaussian equivalence for nonlinear units, "sur" (the approximation of the PRX,
            App. A.6-A.7) or "old" (an earlier variant, kept for comparison; residuals as additional inputs).
        teacher_norm: the teacher direction u⋆, "unit" (normalized to |u⋆|^2 = its dimension; PRX Figs. 4, 5a,c, 12)
            or "drawn" (the Gaussian draw as it comes, |u⋆|^2/N0 = 1.17-1.27; PRX Figs. 2a, 3, 5b, 7, 8 and the
            single-pulse spectrum of Fig. 4a; App. F). See `tasks` for the draws.
        teacher_damping: r of the damped teacher c_k = r^k cos(π k/2) of the tasks in DAMPED_TASKS ("pulse", "seq",
            "hm"; "smooth": r^k cos(π k dt)), 0 < r < 1 so that the poles ±r i lie inside the unit circle; the
            default 0.85 is the teacher of the PRX (Table I, poles ±0.85i; Figs. 2a, 4a,e, 5, 7, 8a,b). Tasks
            with another filter do not use it and keep the default.
        observed: the steps whose outputs are compared with a target: "all" (the default), or "last", only t = T
            (sequential MNIST, label at the last step, PRX App. D.1). The likelihood, the training and test errors
            and the theory's output covariance use the observed steps only.
        seed: seed of the training and test data.
        seed_per_α: False (the default): the data are drawn from `seed` at every α (common random numbers across
            α). True: from seed + 1000 round(100 α), an independent training and test set at every α, and the chains
            of the figure scripts from keys offset by 10^5 round(100 α). Read the data seed as `config.data_seed`.
    """

    N: int = 100
    P: int = 100
    T: int = 4
    N0: int | None = None
    P_test: int = 200
    g: float = 0.9
    dt: float = 0.5
    β: float = 20.0
    κ: float = 0.0
    units: str = "lin"
    task: str = "pulse"
    input_scale: float = 1.0
    equivalence: str = "sur"
    teacher_norm: str = "unit"
    teacher_damping: float = PRX_DAMPING
    observed: str = "all"
    seed: int = 0
    seed_per_α: bool = False

    def __post_init__(self) -> None:
        # N0 = N is stored as None, never as a number: dataclasses.replace(config, N=400) then gives N0 = 400 instead
        # of carrying the old N, and Config(N=200) and Config(N=200, N0=200) have the same key.
        if self.N0 == self.N:
            object.__setattr__(self, "N0", None)   # frozen dataclass: the one place a setting is normalized

        _check_settings(self)

    @property
    def input_dimension(self) -> int:
        """N0, the input dimension (PRX Sec. II): N unless set otherwise."""
        return self.N if self.N0 is None else self.N0

    @property
    def a(self) -> float:
        """Leak, a = 1 - dt (PRX Sec. II, eq:model, eq:euler)."""
        return 1.0 - self.dt

    @property
    def g_tilde(self) -> float:
        """Coupling strength, g_tilde = (1 - a) g = dt * g (PRX Sec. II, eq:model)."""
        return self.dt * self.g

    @property
    def observed_steps(self) -> np.ndarray:
        """Array indices t - 1 of the observed steps: 0..T-1 ("all") or T-1 ("last")."""
        return np.arange(self.T) if self.observed == "all" else np.array([self.T - 1])

    @property
    def α(self) -> float:
        """α = P / N, training sequences per neuron (PRX Sec. II, α = P / N0 with N0 = N)."""
        return self.P / self.N

    @property
    def data_seed(self) -> int:
        """Seed of the data: seed, or seed + 1000 round(100 α) with seed_per_α (an independent data set per α)."""
        return self.seed + SEED_PER_α_DATA * round(100 * self.α) if self.seed_per_α else self.seed

    @property
    def chain_seed_offset(self) -> int:
        """Offset of the chain keys of the figure scripts: 0, or 10^5 round(100 α) with seed_per_α."""
        return SEED_PER_α_CHAINS * round(100 * self.α) if self.seed_per_α else 0

    def key(self) -> str:
        """A 12-character hash of the settings that differ from their defaults, the same on every machine and session.

        Returns:
            Hex string; two configs have the same key exactly when all their settings are equal.

        Notes:
            Settings at their default are left out of the hash, so adding a new field with a default does not change
            the keys of results already stored. teacher_damping is left out for tasks that do not use it.
        """
        unused = set() if self.task in DAMPED_TASKS else {"teacher_damping"}
        changed = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)
                   if field.name not in unused and getattr(self, field.name) != field.default}
        settings = json.dumps(changed, sort_keys=True)
        return hashlib.sha1(settings.encode()).hexdigest()[:12]


def _check_settings(config: Config) -> None:
    """Raise ValueError for a setting outside its allowed range or set, naming what is allowed."""
    for name in ("N", "P", "T", "input_dimension", "P_test"):
        if getattr(config, name) < 1:
            raise ValueError(f"{name.replace('input_dimension', 'N0')} must be a positive integer, got {getattr(config, name)}")

    if not 0.0 < config.dt <= 1.0:
        raise ValueError(f"dt must be in (0, 1], got {config.dt}")

    if config.β <= 0.0:
        raise ValueError(f"β must be positive, got {config.β}")

    if config.input_scale <= 0.0:
        raise ValueError(f"input_scale must be positive, got {config.input_scale}")

    if config.κ < 0.0:
        raise ValueError(f"κ must be >= 0, got {config.κ}")

    if config.units not in UNITS:
        raise ValueError(f"units must be one of {UNITS}, got {config.units!r}")

    if config.equivalence not in EQUIVALENCES:
        raise ValueError(f"equivalence must be one of {EQUIVALENCES}, got {config.equivalence!r}")

    if config.teacher_norm not in TEACHER_NORMS:
        raise ValueError(f"teacher_norm must be one of {TEACHER_NORMS}, got {config.teacher_norm!r}")

    if not 0.0 < config.teacher_damping < 1.0:
        raise ValueError(f"teacher_damping must be in (0, 1), poles strictly inside the unit circle, "
                         f"got {config.teacher_damping}")

    if config.teacher_damping != PRX_DAMPING and config.task not in DAMPED_TASKS:
        raise ValueError(f"teacher_damping applies to the tasks {DAMPED_TASKS} only; leave it at {PRX_DAMPING} "
                         f"for {config.task!r}")

    if config.observed not in OBSERVED:
        raise ValueError(f"observed must be one of {OBSERVED}, got {config.observed!r}")
