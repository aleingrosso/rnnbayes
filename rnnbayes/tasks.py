"""Inputs and teacher outputs of every task: one recipe, seeded by the Config.

All tasks share one recipe, with the data seed d = config.data_seed (= config.seed; with config.seed_per_α,
d = seed + 1000 round(100 α), an independent data set at every α):
    training inputs  drawn from seed            = d
    test inputs      drawn from seed            = d + 7 (sequential MNIST: seed 7 for every training set,
                                                  so all designs are tested on the same images)
    random labels    drawn from seed            = d + 13
    teacher vector   drawn from seed 1234; config.teacher_norm = "unit" normalizes it to |u|^2 = its dimension,
                     "drawn" keeps the draw (|u|^2/N0 = 1.27, 1.28, 1.17 at N0 = 100, 98, 200; 0.78 at the latent
                     dimension d = 5 of the hidden manifold), as in PRX Figs. 2a, 3, 5b, 7, 8 and the
                     single-pulse spectrum of Fig. 4a (App. F)
    task "sine" with teacher_norm "drawn": the recipe of PRX Fig. 3, one generator seeded by
                     d draws the training inputs in (P, T, N0) order and then u (test inputs as above)
The network receives ξ = x / sqrt(N0) (PRX Sec. II). The teacher is a linear filter of the projection u . ξ:

    y(t) = sum_{s <= t} c_{t-s} u . ξ(s),      t = 1..T                       (PRX Sec. IV, eq:teacher; App. B.4)

and a single pulse is the case where only ξ(1) is nonzero, so that y(t) = c_{t-1} u . ξ(1).

Every teacher is stable: its poles lie strictly inside the unit circle (no perfect integrator, no undamped cosine).

Tasks (Config.task), with the names and figures of the PRX (Figs. 2, 4, 8, 12; Table I, App. B.4, App. D.1):
    pulse    single pulse: one input at t = 1, filter r^k cos(π k / 2) with r = config.teacher_damping, by default
             r = 0.85 (PRX_DAMPING), poles ±0.85i                             (PRX Figs. 2a, 4a,e, 5, 8a; Table I)
    random   one input at t = 1, random Gaussian labels                         (not in the PRX)
    damped   one input at t = 1, filter exp(-0.2 k dt) cos(1.5 k dt): a damped oscillation in physical time,
             poles e^{(-0.2 ± 1.5i) dt}; the teacher of the continuum limit, not the "damped oscillation" of the
             single pulse                                                       (PRX App. E, Fig. 12)
    seq      inputs at every step, filter r^k cos(π k / 2) as the pulse        (PRX Fig. 8b, r = 0.85; App. D.1)
    slowint  slow integration: inputs at every step, filter 0.95^k             (not in the PRX)
    delay    delayed recall: inputs at every step, filter delta_{k,3}          (PRX Figs. 2c, 4c,g; Table I)
    osc      resonant oscillator: inputs at every step, filter 0.85^k cos(π k / 3)   (not in the PRX)
    leak     leaky integration: inputs at every step, filter exp(-0.4 k dt)    (PRX Figs. 2d, 4d,h; Table I)
    sine     inputs at every step, filter 1.5 exp(-k dt / 2) sin(2 k dt), poles e^{(-1/2 ± 2i) dt}
                                                                                (PRX Fig. 3, self-consistency)
    smooth   inputs at every step, each component a stationary Gaussian process in physical time τ = (t-1) dt
             with correlation exp(-(τ - τ')^2 / (2 τ_c^2)), τ_c = 0.5, amplitude input_scale (dt / 0.5);
             filter r^k cos(π k dt), r = config.teacher_damping, poles r e^{±iπ dt}; at dt = 0.5 the teacher of
             the single pulse                                                  (PRX Fig. 7, App. D.1)
    hm       hidden manifold: inputs tanh(F c(t) / sqrt(d)) of AR(1) latents c(t), d = 5; teacher on the latents
                                                                                (not in the PRX)
    mnist    sequential MNIST, not the standard benchmark: images of 0 and 1, pooled to 28 x 14 pixels and presented
             in four blocks of seven rows (T = 4, N0 = 98), label +1/-1 for digit 0/1. The label is stored at every
             step; the PRX compares it with the output at the last step only (Config.observed = "last")
                                                                                (PRX Figs. 2b, 4b,f, 8c; App. D.1)

Data are drawn with numpy's random generators, not jax.random keys, on purpose: a seed fixes the data independently
of JAX and of the sampler keys. Arrays are drawn in the
(N0, P, T) order of that code and transposed to this package's (P, T, N0) layout for the same reason.

Deliberately not here: reading the MNIST file (the caller passes the images; files are read only by `store` and
figure scripts), and anything about the network or the theory.

Public, in reading order:
    Data              the arrays of one data set
    make_data         Config -> Data, for every task
    PULSE_TASKS       the tasks with a single input pulse at t = 1
    PRX_DAMPING       r = 0.85 of the damped teacher of the PRX (defined in config)
    teacher_filter    the filter c_k of a task
    teacher_vector    the teacher direction u, normalized (|u|^2 = its dimension) or as drawn
    filtered_teacher  y(t) = sum_s c_{t-s} u . ξ(s)
"""
from __future__ import annotations

import dataclasses

import numpy as np

from rnnbayes.config import DAMPED_TASKS, PRX_DAMPING, TEACHER_NORMS, Config

TASKS = ("pulse", "random", "damped", "seq", "slowint", "delay", "osc", "leak", "sine", "smooth", "hm", "mnist")
SEED_OFFSET_TEST = 7
SEED_OFFSET_LABELS = 13
SEED_MNIST_TEST = 7    # the MNIST test images: one draw for every training set
SEED_TEACHER = 1234
SEED_HM_FEATURES = 11
HM_DIM = 5             # latent dimension d of the hidden manifold
HM_RHO = 0.5           # AR(1) correlation of the latents from one step to the next
MNIST_N0 = 98          # 7 rows x 14 pooled pixels per step
PULSE_TASKS = ("pulse", "random", "damped")
DAMPING, FREQUENCY = 0.2, 1.5   # the damped teacher exp(-DAMPING τ) cos(FREQUENCY τ), τ = k dt
SMOOTH_CORRELATION_TIME = 0.5   # τ_c of the smooth inputs, in units of physical time
SINE_AMPLITUDE, SINE_DAMPING, SINE_FREQUENCY = 1.5, 0.5, 2.0   # the sine teacher 1.5 exp(-τ/2) sin(2τ), τ = k dt


@dataclasses.dataclass(frozen=True)
class Data:
    """One data set.

    Attributes:
        ξ: (P, T, N0) training inputs ξ = x / sqrt(N0); ξ[p, t-1] is the input at time t.
        y: (P, T) training targets.
        ξ_test: (P_test, T, N0) test inputs.
        y_test: (P_test, T) noise-free test targets, or None when the labels are random (no teacher to test against).
        drive: (P, T) what the teacher filters on the training set, u . ξ(t) (hidden manifold: w . c(t) of the
            latents), so that y = sum_s c_{t-s} drive(s); None without a filtered teacher (random, mnist).
        u: (D,) the teacher vector that made y (D = N0; hidden manifold: w, D = d, on the latents); None without a
            filtered teacher. The theory reads it from here (PRX App. B.3, eq:lin-eps), so that it uses the teacher of the data.
    """

    ξ: np.ndarray
    y: np.ndarray
    ξ_test: np.ndarray
    y_test: np.ndarray | None
    drive: np.ndarray | None = None
    u: np.ndarray | None = None


def make_data(config: Config, mnist: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None) -> Data:
    """The training and test data of config.task, drawn from config.data_seed.

    Args:
        config: a Config; uses task, N0, P, P_test, T, dt, teacher_norm, teacher_damping, data_seed.
        mnist: only for task "mnist": (train_images, train_labels, test_images, test_labels) as read from
            data/mnist.pkl.gz; images (n, 784) in [0, 1], labels (n,) digits.

    Returns:
        Data with the shapes documented in `Data`.
    """
    _check_task(config, mnist)
    if config.task == "hm":
        return _hidden_manifold_data(config)

    if config.task == "mnist":
        return _mnist_data(config, *mnist)

    ξ_test = _gaussian_inputs(config.P_test, config, config.data_seed + SEED_OFFSET_TEST)
    if config.task == "random":
        y = np.random.default_rng(config.data_seed + SEED_OFFSET_LABELS).standard_normal((config.P, config.T))
        return Data(_gaussian_inputs(config.P, config, config.data_seed), y, ξ_test, None)

    if config.task == "sine" and config.teacher_norm == "drawn":
        ξ, u = _sine_inputs_and_teacher(config)
    else:
        ξ, u = _gaussian_inputs(config.P, config, config.data_seed), teacher_vector(config.input_dimension, config.teacher_norm)

    c = teacher_filter(config.task, config.T, config.dt, config.teacher_damping)
    return Data(ξ, filtered_teacher(ξ, u, c), ξ_test, filtered_teacher(ξ_test, u, c), drive=ξ @ u, u=u)


def teacher_filter(task: str, T: int, dt: float, damping: float = PRX_DAMPING) -> np.ndarray:
    """The teacher's filter c_k, k = 0..T-1, of a task (PRX Sec. IV, eq:teacher; Table I, App. B.4).

    Args:
        task: a task with a filter: pulse, seq, hm (r^k cos(π k/2)), smooth (r^k cos(π k dt)), slowint, delay, osc,
            leak, sine, damped.
        T: sequence length.
        dt: Euler step (the leak, sine, smooth and damped filters depend on it: they are set in physical time).
        damping: r of the damped teacher of the tasks in DAMPED_TASKS (Config.teacher_damping, default 0.85),
            0 < r < 1; the other tasks do not use it.

    Returns:
        (T,) filter values.
    """
    if not 0.0 < damping < 1.0:
        raise ValueError(f"damping must be in (0, 1), poles strictly inside the unit circle, got {damping}")

    if damping != PRX_DAMPING and task not in DAMPED_TASKS:
        raise ValueError(f"teacher_damping applies to the tasks {DAMPED_TASKS} only, got {damping} for {task!r}")

    k = np.arange(T)
    filters = {
        "cos": lambda: damping ** k * np.cos(np.pi * k / 2),
        "slowint": lambda: 0.95 ** k,
        "delay": lambda: (k == 3).astype(float),
        "osc": lambda: 0.85 ** k * np.cos(np.pi * k / 3),
        "leak": lambda: np.exp(-0.4 * k * dt),
        "smooth": lambda: damping ** k * np.cos(np.pi * k * dt),
        "damped": lambda: np.exp(-DAMPING * k * dt) * np.cos(FREQUENCY * k * dt),
        "sine": lambda: SINE_AMPLITUDE * np.exp(-SINE_DAMPING * k * dt) * np.sin(SINE_FREQUENCY * k * dt),
    }
    name = "cos" if task in ("pulse", "seq", "hm") else task
    if name not in filters:
        raise ValueError(f"task {task!r} has no teacher filter; tasks with one: pulse, seq, hm, slowint, delay, "
                         "osc, leak, sine, smooth, damped")

    return filters[name]()


def teacher_vector(dim: int, teacher_norm: str = "unit") -> np.ndarray:
    """The teacher direction u, a standard Gaussian draw from the fixed teacher seed, normalized or as drawn.

    u ~ N(0, I_dim) from seed 1234;  "unit": u -> u sqrt(dim)/|u|, so |u|^2 = dim;  "drawn": u as it comes (PRX App. F).

    Args:
        dim: its dimension, N0 (or the latent dimension of the hidden manifold).
        teacher_norm: "unit" or "drawn" (Config.teacher_norm).

    Returns:
        (dim,) vector.

    Notes:
        Not the teacher of the task "sine" with teacher_norm "drawn", which comes from the input generator
        (`make_data`); read the teacher of a data set from Data.u.
    """
    if teacher_norm not in TEACHER_NORMS:
        raise ValueError(f"teacher_norm must be one of {TEACHER_NORMS}, got {teacher_norm!r}")

    u = np.random.default_rng(SEED_TEACHER).standard_normal(dim)
    return u * np.sqrt(dim) / np.linalg.norm(u) if teacher_norm == "unit" else u


def filtered_teacher(signal: np.ndarray, u: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Teacher outputs y(t) = sum_{s <= t} c_{t-s} u . signal(s), a causal filter of one projection.

    Args:
        signal: (P, T, D) what the teacher reads (the inputs ξ, or the latents of the hidden manifold).
        u: (D,) teacher vector.
        c: (T,) filter, c[k] weights the signal k steps back.

    Returns:
        (P, T) outputs.
    """
    projection = signal @ u                                  # (P, T): u . signal(s)
    T = projection.shape[1]
    y = np.zeros_like(projection)
    for t in range(T):
        for s in range(t + 1):
            y[:, t] += c[t - s] * projection[:, s]
    return y


def _check_task(config: Config, mnist: tuple | None) -> None:
    """Raise ValueError when the task is unknown or its requirements are not met."""
    if config.task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {config.task!r}")

    if config.task == "mnist" and config.input_dimension != MNIST_N0:
        raise ValueError(f"task 'mnist' needs N0 = {MNIST_N0} (7 rows x 14 pooled pixels), got N0 = {config.input_dimension}")

    if config.task == "mnist" and mnist is None:
        raise ValueError("task 'mnist' needs the images: make_data(config, mnist=(train_x, train_y, test_x, test_y))")

    if config.input_scale != 1.0 and config.task != "smooth":
        raise ValueError(f"input_scale applies to the task 'smooth' only, got {config.input_scale} for {config.task!r}")

    if config.teacher_norm != "unit" and config.task in ("random", "mnist"):
        raise ValueError(f"teacher_norm applies to tasks with a teacher vector; {config.task!r} has none, "
                         f"leave teacher_norm = 'unit'")


def _gaussian_inputs(n: int, config: Config, seed: int) -> np.ndarray:
    """(n, T, N0) Gaussian inputs ξ = x / sqrt(N0); for single-pulse tasks only the first step is kept; for the smooth
    task the white draws are correlated in time (same draws as "seq")."""
    x = np.random.default_rng(seed).standard_normal((config.input_dimension, n, config.T))   # (N0, P, T) draw order
    if config.task in PULSE_TASKS:
        x[:, :, 1:] = 0.0                                                        # the pulse is at t = 1

    if config.task == "smooth":
        x = config.input_scale * (config.dt / 0.5) * x @ _smooth_factor(config.T, config.dt).T

    return np.transpose(x, (1, 2, 0)) / np.sqrt(config.input_dimension)


def _sine_inputs_and_teacher(config: Config) -> tuple[np.ndarray, np.ndarray]:
    """Training inputs (P, T, N0) and teacher u (N0,) of the task "sine" as drawn for PRX Fig. 3: one generator seeded
    by config.data_seed gives the inputs x in (P, T, N0) order, ξ = x/sqrt(N0), then u ~ N(0, I) as it comes."""
    rng = np.random.default_rng(config.data_seed)
    ξ = rng.standard_normal((config.P, config.T, config.input_dimension)) / np.sqrt(config.input_dimension)
    return ξ, rng.standard_normal(config.input_dimension)


def _smooth_factor(T: int, dt: float) -> np.ndarray:
    """(T, T) Cholesky factor of the correlation exp(-(τ - τ')^2 / (2 τ_c^2)) at τ = (t-1) dt (+1e-8 I: the
    correlation is nearly singular at small dt)."""
    τ = dt * np.arange(T)
    correlation = np.exp(-(τ[:, None] - τ[None, :]) ** 2 / (2 * SMOOTH_CORRELATION_TIME ** 2))
    return np.linalg.cholesky(correlation + 1e-8 * np.eye(T))


def _hidden_manifold_data(config: Config) -> Data:
    """Hidden manifold: inputs x(t) = tanh(F c(t) / sqrt(d)), standardized; teacher filters w . c(t) / sqrt(d)."""
    F = np.random.default_rng(SEED_HM_FEATURES).standard_normal((config.input_dimension, HM_DIM))
    latents = _ar1_latents(config.P, config.T, config.data_seed)
    latents_test = _ar1_latents(config.P_test, config.T, config.data_seed + SEED_OFFSET_TEST)
    x = np.tanh(latents @ F.T / np.sqrt(HM_DIM))                                 # (P, T, N0)
    x_test = np.tanh(latents_test @ F.T / np.sqrt(HM_DIM))
    scale = np.sqrt(np.mean(x ** 2))                                             # training inputs get mean x^2 = 1
    w = teacher_vector(HM_DIM, config.teacher_norm) / np.sqrt(HM_DIM)                 # |w|^2 = 1, or 0.78 as drawn
    c = teacher_filter("hm", config.T, config.dt, config.teacher_damping)
    return Data(x / scale / np.sqrt(config.input_dimension), filtered_teacher(latents, w, c),
                x_test / scale / np.sqrt(config.input_dimension), filtered_teacher(latents_test, w, c),
                drive=latents @ w, u=w)


def _ar1_latents(n: int, T: int, seed: int) -> np.ndarray:
    """(n, T, d) latents c(t): c(1) standard Gaussian, c(t) = ρ c(t-1) + sqrt(1 - ρ^2) z(t)."""
    rng = np.random.default_rng(seed)
    latents = np.zeros((HM_DIM, n, T))                                           # (d, P, T) draw order
    latents[:, :, 0] = rng.standard_normal((HM_DIM, n))
    for t in range(1, T):
        latents[:, :, t] = HM_RHO * latents[:, :, t - 1] + np.sqrt(1 - HM_RHO ** 2) * rng.standard_normal((HM_DIM, n))
    return np.transpose(latents, (1, 2, 0))


def mnist_training_images(config: Config, train_x: np.ndarray, train_y: np.ndarray) -> np.ndarray:
    """The pooled training images of sequential MNIST before centring and scaling, for drawing (PRX Fig. 2b).

    Args:
        config: uses P, T and data_seed (the same images as make_data).
        train_x: (n, 784) MNIST training images, values in [0, 1].
        train_y: (n,) their digits.

    Returns:
        (P, T, 98) pixel values in [0, 1]: step t holds rows 7(t-1)..7t-1, pooled in horizontal pairs.
    """
    return _image_sequences(train_x[_mnist_training_choice(config, train_y)], config.T)


def _mnist_training_choice(config: Config, train_y: np.ndarray) -> np.ndarray:
    """(P,) indices of the training images of zeros and ones, drawn from config.data_seed."""
    train = np.flatnonzero((train_y == 0) | (train_y == 1))
    return np.random.default_rng(config.data_seed).choice(train, config.P, replace=False)


def _mnist_data(config: Config, train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray,
                test_y: np.ndarray) -> Data:
    """Sequential MNIST (PRX App. D.1), digits 0 (+1) vs 1 (-1): P training and P_test test images, centred, scaled.

    The label is stored at every step; with Config.observed = "last" (the PRX) only the last step enters the
    likelihood and the errors. The training images are drawn from config.data_seed, the test images from the fixed SEED_MNIST_TEST, so every
    training set is evaluated on the same test images.
    """
    chosen = _mnist_training_choice(config, train_y)
    test = np.flatnonzero((test_y == 0) | (test_y == 1))
    chosen_test = np.random.default_rng(SEED_MNIST_TEST).choice(test, config.P_test, replace=False)
    x, x_test = _image_sequences(train_x[chosen], config.T), _image_sequences(test_x[chosen_test], config.T)
    mean = x.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.mean(np.sum((x - mean) ** 2, axis=2)) / MNIST_N0)         # mean |x(t)|^2 = N0 after scaling
    labels = np.where(train_y[chosen] == 0, 1.0, -1.0)
    labels_test = np.where(test_y[chosen_test] == 0, 1.0, -1.0)
    return Data((x - mean) / scale / np.sqrt(MNIST_N0), np.repeat(labels[:, None], config.T, axis=1),
                (x_test - mean) / scale / np.sqrt(MNIST_N0), np.repeat(labels_test[:, None], config.T, axis=1))


def _image_sequences(images: np.ndarray, T: int) -> np.ndarray:
    """(n, T, 98) sequences: step t shows image rows 7(t-1)..7t-1, pixels pooled in horizontal pairs.

    Raises:
        ValueError: T != 4 (the 28 rows make exactly four blocks of 7).
    """
    if T != 4:
        raise ValueError(f"sequential MNIST shows 7 of the 28 image rows per step, so it needs T = 4, got T = {T}")

    pooled = images.reshape(-1, 28, 28)
    pooled = 0.5 * (pooled[:, :, 0::2] + pooled[:, :, 1::2])                     # (n, 28, 14)
    return np.stack([pooled[:, 7 * t:7 * t + 7, :].reshape(len(images), MNIST_N0) for t in range(T)], axis=1)
