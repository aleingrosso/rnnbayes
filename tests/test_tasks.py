"""Tests of rnnbayes.tasks: the teacher identities, the inputs of each task and the seeds.
"""
import dataclasses

import numpy as np
import pytest

from rnnbayes import tasks
from rnnbayes.config import Config


# ---------------------------------------------------------------- identities

def test_filtered_teacher_is_a_causal_convolution():
    """y(t) = sum_{s<=t} c_{t-s} u . ξ(s) equals numpy's convolution truncated at T."""
    rng = np.random.default_rng(0)
    signal, u, c = rng.standard_normal((6, 5, 3)), rng.standard_normal(3), rng.standard_normal(5)
    projection = signal @ u
    expected = np.array([np.convolve(projection[p], c)[:5] for p in range(6)])
    np.testing.assert_allclose(tasks.filtered_teacher(signal, u, c), expected, rtol=1e-13)


def test_single_pulse_inputs_and_teacher():
    """Pulse at t = 1 only; then y(t) = c_{t-1} u . ξ(1), so y(t) / y(1) = c_{t-1} / c_0."""
    config = Config(N=30, P=8, task="pulse")
    data = tasks.make_data(config)
    assert np.all(data.ξ[:, 1:, :] == 0) and np.any(data.ξ[:, 0, :] != 0)
    c = tasks.teacher_filter("pulse", config.T, config.dt)
    np.testing.assert_allclose(data.y, np.outer(data.y[:, 0], c / c[0]), rtol=1e-13, atol=1e-15)


def test_input_scale_and_teacher_norm():
    """ξ = x / sqrt(N0) with standard Gaussian x, and |u|^2 = N0."""
    config = Config(N=400, P=400, task="seq")
    data = tasks.make_data(config)
    assert abs(np.mean(np.sum(data.ξ ** 2, axis=2)) - 1.0) < 0.01          # E |ξ(t)|^2 = 1
    u = tasks.teacher_vector(config.input_dimension)
    assert abs(u @ u - config.input_dimension) < 1e-9


def test_drawn_teacher_is_the_raw_draw():
    """teacher_norm "drawn" returns the standard Gaussian draw of seed 1234 unchanged (bit for bit), "unit" the same
    direction with |u|^2 = dim; the drawn norms are those App. F quotes (1.17-1.27 per input; 0.78 at d = 5)."""
    for dim in (5, 98, 100, 200):
        raw = np.random.default_rng(1234).standard_normal(dim)
        np.testing.assert_array_equal(tasks.teacher_vector(dim, "drawn"), raw)
        np.testing.assert_allclose(tasks.teacher_vector(dim, "unit"), raw * np.sqrt(dim) / np.linalg.norm(raw),
                                   rtol=1e-14)

    norms = {dim: tasks.teacher_vector(dim, "drawn") @ tasks.teacher_vector(dim, "drawn") / dim for dim in (5, 100, 200)}
    assert np.allclose([norms[100], norms[200], norms[5]], [1.2716, 1.1723, 0.7789], atol=5e-5)


@pytest.mark.parametrize("task", ["pulse", "seq", "smooth", "hm"])
def test_data_carry_the_teacher_that_made_the_targets(task):
    """Data.u is the teacher of y (hidden manifold: w on the latents), drawn or normalized as the config says."""
    for teacher_norm in ("unit", "drawn"):
        config = Config(N=20, P=6, T=6, task=task, teacher_norm=teacher_norm,
                        input_scale=0.575 if task == "smooth" else 1.0)
        data = tasks.make_data(config)
        dim = tasks.HM_DIM if task == "hm" else config.input_dimension
        expected = tasks.teacher_vector(dim, teacher_norm) / (np.sqrt(dim) if task == "hm" else 1.0)
        np.testing.assert_array_equal(data.u, expected)
        if task != "hm":                                   # the hidden manifold's teacher reads latents, not ξ
            np.testing.assert_allclose(data.drive, data.ξ @ data.u, atol=1e-14)


def test_teacher_norm_is_refused_without_a_teacher():
    with pytest.raises(ValueError, match="teacher_norm applies to tasks with a teacher vector"):
        tasks.make_data(Config(N=10, P=4, task="random", teacher_norm="drawn"))


def test_filters_of_the_task_suite():
    k = np.arange(5)
    assert np.allclose(tasks.teacher_filter("slowint", 5, 0.5), 0.95 ** k)
    assert np.allclose(tasks.teacher_filter("delay", 5, 0.5), k == 3)
    assert np.allclose(tasks.teacher_filter("osc", 5, 0.5), 0.85 ** k * np.cos(np.pi * k / 3))
    assert np.allclose(tasks.teacher_filter("leak", 5, 0.25), np.exp(-0.4 * k * 0.25))
    assert np.allclose(tasks.teacher_filter("seq", 5, 0.5), 0.85 ** k * np.cos(np.pi * k / 2))


def test_seeds_of_the_recipe():
    """Same seed, same data; another seed, other data; test inputs differ from training inputs."""
    config = Config(N=20, P=20, P_test=20, task="seq")
    a, b = tasks.make_data(config), tasks.make_data(config)
    assert np.array_equal(a.ξ, b.ξ) and np.array_equal(a.y_test, b.y_test)
    assert not np.array_equal(a.ξ, tasks.make_data(dataclasses.replace(config, seed=1)).ξ)


def test_seeds_per_α():
    """With seed_per_α the data seed is seed + 1000 round(100 α): two α have different test (and training) sets.
    Without it (the default) every α shares the seed: the test sets of two α are identical."""
    small, large = Config(N=20, P=10, P_test=20, task="seq"), Config(N=20, P=20, P_test=20, task="seq")
    np.testing.assert_array_equal(tasks.make_data(small).ξ_test, tasks.make_data(large).ξ_test)
    small, large = (dataclasses.replace(config, seed_per_α=True) for config in (small, large))
    assert not np.array_equal(tasks.make_data(small).ξ_test, tasks.make_data(large).ξ_test)
    np.testing.assert_array_equal(tasks.make_data(small).ξ,
                                  tasks.make_data(dataclasses.replace(small, seed=small.data_seed, seed_per_α=False)).ξ)


def test_random_labels_have_no_test_targets():
    data = tasks.make_data(Config(N=20, P=10, task="random"))
    assert data.y_test is None and data.y.shape == (10, 4)


def test_hidden_manifold_inputs_are_standardized():
    """Training inputs x(t) = tanh(F c(t)/sqrt(d)) / scale have mean x^2 = 1."""
    config = Config(N=50, P=40, task="hm")
    data = tasks.make_data(config)
    assert abs(np.mean((data.ξ * np.sqrt(config.input_dimension)) ** 2) - 1.0) < 1e-12


def test_mnist_sequences_on_synthetic_images():
    """Shapes, +-1 labels held at every step, and mean |x(t)|^2 = N0 (|ξ(t)|^2 = 1) on the training set."""
    rng = np.random.default_rng(0)
    images, digits = rng.random((60, 784)), rng.integers(0, 3, 60)
    config = Config(N=50, N0=98, P=12, P_test=6, task="mnist")
    data = tasks.make_data(config, mnist=(images, digits, images, digits))
    assert data.ξ.shape == (12, 4, 98) and data.ξ_test.shape == (6, 4, 98)
    assert set(np.unique(data.y)) <= {-1.0, 1.0} and np.all(data.y == data.y[:, :1])
    assert abs(np.mean(np.sum(data.ξ ** 2, axis=2)) - 1.0) < 1e-12


def test_mnist_test_images_do_not_depend_on_the_training_set():
    """Every training set is tested on the same images (fixed test seed); the training images differ."""
    rng = np.random.default_rng(0)
    images, digits = rng.random((80, 784)), rng.integers(0, 2, 80)
    first, second = (tasks.make_data(Config(N=50, N0=98, P=12, P_test=6, task="mnist", seed=seed),
                                     mnist=(images, digits, images, digits)) for seed in (0, 1))
    raw = lambda data: data.ξ_test - data.ξ_test[:1]        # differences: the centring by the training mean drops out
    assert np.allclose(np.corrcoef(raw(first).ravel(), raw(second).ravel())[0, 1], 1.0)
    assert not np.allclose(first.ξ, second.ξ)


def test_mnist_needs_four_steps():
    rng = np.random.default_rng(0)
    images, digits = rng.random((20, 784)), rng.integers(0, 2, 20)
    with pytest.raises(ValueError, match="needs T = 4"):
        tasks.make_data(Config(N=50, N0=98, P=4, P_test=2, T=5, task="mnist"), mnist=(images, digits, images, digits))


@pytest.mark.parametrize("settings, message", [
    (dict(task="spiral"), "task must be one of"),
    (dict(task="mnist", N0=100), "needs N0 = 98"),
    (dict(task="mnist", N0=98), "needs the images"),
])
def test_bad_tasks_are_refused_in_words(settings, message):
    with pytest.raises(ValueError, match=message):
        tasks.make_data(Config(N=50, P=10, **settings))


def test_smooth_inputs_are_correlated_in_physical_time():
    """Each input component is a Gaussian process with covariance s^2 (dt/0.5)^2 exp(-(τ-τ')^2/(2 τ_c^2)) over N0 P
    samples: the empirical covariance (N0 P = 40000 draws) agrees to 0.03 (≈ 5 standard errors)."""
    config = Config(N=200, P=200, T=10, task="smooth", input_scale=0.575, dt=0.5)
    x = tasks.make_data(config).ξ * np.sqrt(config.input_dimension)              # (P, T, N0), raw inputs
    samples = np.transpose(x, (0, 2, 1)).reshape(-1, config.T)
    τ = config.dt * np.arange(config.T)
    expected = 0.575 ** 2 * np.exp(-(τ[:, None] - τ[None, :]) ** 2 / (2 * tasks.SMOOTH_CORRELATION_TIME ** 2))
    assert np.max(np.abs(samples.T @ samples / len(samples) - expected)) < 0.03


def test_smooth_teacher_and_input_scale_rules():
    """At dt = 0.5 the smooth filter is the damped teacher of the single pulse; input_scale is refused for other
    tasks."""
    np.testing.assert_allclose(tasks.teacher_filter("smooth", 6, 0.5), tasks.teacher_filter("seq", 6, 0.5), atol=1e-15)
    with pytest.raises(ValueError, match="input_scale applies to the task 'smooth' only"):
        tasks.make_data(Config(N=10, P=4, task="seq", input_scale=0.5))


def test_damped_pulse_task():
    """One input at t = 1, filter exp(-0.2 τ) cos(1.5 τ) at τ = k dt (the same function for every dt)."""
    for dt in (0.5, 0.125):
        config = Config(N=20, P=6, T=int(8 / dt) + 1, dt=dt, task="damped")
        data = tasks.make_data(config)
        assert np.all(data.ξ[:, 1:] == 0) and np.all(data.ξ_test[:, 1:] == 0)
        τ = dt * np.arange(config.T)
        np.testing.assert_allclose(data.y, np.outer(data.y[:, 0], np.exp(-0.2 * τ) * np.cos(1.5 * τ)), atol=1e-13)


@pytest.mark.parametrize("task", ["pulse", "seq", "osc", "delay", "sine", "smooth", "hm"])
def test_targets_are_the_filtered_drive(task):
    """y = sum_s c_{t-s} drive(s) on the training set, for inputs read directly and for hidden-manifold latents."""
    config = Config(N=20, P=6, T=8, task=task, input_scale=0.575 if task == "smooth" else 1.0)
    data = tasks.make_data(config)
    c = tasks.teacher_filter(task, config.T, config.dt)
    np.testing.assert_allclose(data.y, tasks.filtered_teacher(data.drive[:, :, None], np.ones(1), c), atol=1e-13)


# ---------------------------------------------------------------- damped teacher (the only cosine teacher)

def test_damped_teacher_filter():
    """c_k = r^k cos(π k/2) for pulse, seq, hm and r^k cos(π k dt) for smooth, r = 0.85 by default (PRX Table I);
    r = 1 (poles on the unit circle) is refused."""
    k = np.arange(6)
    assert tasks.PRX_DAMPING == 0.85
    for task in ("pulse", "seq", "hm"):
        np.testing.assert_allclose(tasks.teacher_filter(task, 6, 0.5), 0.85 ** k * np.cos(np.pi * k / 2),
                                   rtol=0, atol=1e-15)
        np.testing.assert_allclose(tasks.teacher_filter(task, 6, 0.5, 0.5), 0.5 ** k * np.cos(np.pi * k / 2),
                                   rtol=0, atol=1e-15)

    np.testing.assert_allclose(tasks.teacher_filter("smooth", 6, 0.25), 0.85 ** k * np.cos(np.pi * k * 0.25),
                               rtol=0, atol=1e-15)
    with pytest.raises(ValueError, match="damping must be in"):
        tasks.teacher_filter("pulse", 6, 0.5, 1.0)


def test_damping_is_refused_for_the_other_tasks():
    """Only the damped teachers have a damping setting: the other filters are fixed by the task."""
    with pytest.raises(ValueError):
        tasks.teacher_filter("delay", 8, 0.5, 0.5)
    with pytest.raises(ValueError):
        Config(N=12, P=12, T=8, task="delay", teacher_damping=0.5)


def test_damped_targets_are_the_damped_filter_of_the_same_inputs():
    """Same seed, another r: the same inputs and teacher vector, targets filtered by r^k cos(π k/2) (1e-13)."""
    damped = tasks.make_data(Config(N=12, P=12, P_test=20, T=4, task="seq", teacher_damping=0.85, seed=3))
    plain = tasks.make_data(Config(N=12, P=12, P_test=20, T=4, task="seq", teacher_damping=0.5, seed=3))
    np.testing.assert_array_equal(damped.ξ, plain.ξ)
    np.testing.assert_array_equal(damped.u, plain.u)
    c = tasks.teacher_filter("seq", 4, 0.5, 0.85)
    np.testing.assert_allclose(damped.y, tasks.filtered_teacher(damped.ξ, damped.u, c), rtol=1e-13, atol=1e-14)


def test_mnist_training_images_are_the_inputs_before_centring_and_scaling():
    """tasks.mnist_training_images (drawn in PRX Fig. 2b) are the same images as make_data's, before centring and
    scaling: centring and scaling them gives make_data's ξ exactly (synthetic images, no file needed)."""
    rng = np.random.default_rng(3)
    train_x, test_x = rng.uniform(size=(60, 784)), rng.uniform(size=(30, 784))
    train_y, test_y = rng.integers(0, 3, 60), rng.integers(0, 2, 30)
    config = Config(N=100, N0=98, P=12, T=4, P_test=5, task="mnist", observed="last", seed=2)
    images = tasks.mnist_training_images(config, train_x, train_y)
    data = tasks.make_data(config, mnist=(train_x, train_y, test_x, test_y))
    mean = images.mean(axis=0, keepdims=True)
    scale = np.sqrt(np.mean(np.sum((images - mean) ** 2, axis=2)) / 98)
    np.testing.assert_allclose((images - mean) / scale / np.sqrt(98), data.ξ, rtol=0, atol=1e-12)
