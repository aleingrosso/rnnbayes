"""Tests of rnnbayes.config: derived quantities, validation, immutability and the stable key."""
import dataclasses

import numpy as np
import pytest

from rnnbayes.config import Config


def test_derived_quantities_follow_the_euler_map():
    """a = 1 - dt, g_tilde = dt g, α = P/N (PRX Sec. II, eq:model)."""
    config = Config(N=200, P=50, g=0.9, dt=0.5)
    assert config.a == 0.5
    assert config.g_tilde == 0.45
    assert config.α == 0.25


def test_input_dimension_defaults_to_N():
    assert Config(N=200, P=200).input_dimension == 200
    assert Config(N=200, P=200, N0=98).input_dimension == 98


def test_replace_does_not_carry_a_stale_N0():
    """N0 = N is stored as None, so changing N moves the input dimension with it, and
    the two ways of writing N0 = N are the same run with the same key; an N0 different from N is kept."""
    assert dataclasses.replace(Config(N=100), N=400).input_dimension == 400
    assert dataclasses.replace(Config(N=100, N0=98), N=400).input_dimension == 98
    assert Config(N=200, N0=200) == Config(N=200)
    assert Config(N=200, N0=200).key() == Config(N=200).key()


def test_config_is_frozen_and_replace_revalidates():
    config = Config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.g = 0.9
    assert dataclasses.replace(config, g=0.9).g == 0.9
    with pytest.raises(ValueError, match="units"):
        dataclasses.replace(config, units="tanh")


@pytest.mark.parametrize("settings, message", [
    (dict(units="tanh"), "units must be one of"),
    (dict(equivalence="surpop"), "equivalence must be one of"),
    (dict(teacher_norm="normalized"), "teacher_norm must be one of"),
    (dict(N=0), "N must be a positive integer"),
    (dict(P=0), "P must be a positive integer"),
    (dict(dt=0.0), "dt must be in"),
    (dict(dt=1.5), "dt must be in"),
    (dict(β=-1.0), "β must be positive"),
    (dict(κ=-0.1), "κ must be >= 0"),
    (dict(teacher_damping=0.0), "teacher_damping must be in"),
    (dict(teacher_damping=1.0), "teacher_damping must be in"),      # undamped: poles on the unit circle
    (dict(teacher_damping=1.2), "teacher_damping must be in"),
    (dict(task="delay", teacher_damping=0.5), "teacher_damping applies to the tasks"),
    (dict(observed="first"), "observed must be one of"),
])
def test_invalid_settings_are_refused_in_words(settings, message):
    with pytest.raises(ValueError, match=message):
        Config(**settings)


def test_key_identifies_the_settings():
    """Equal settings give equal keys; any change gives a different key."""
    config = Config(N=200, P=200, g=0.9)
    assert config.key() == Config(N=200, P=200, g=0.9).key()
    other_names = {"units": "erf", "task": "seq", "equivalence": "old", "teacher_norm": "drawn", "observed": "last"}
    for field in dataclasses.fields(Config):
        value = getattr(config, field.name)
        if value is None:                           # N0 = N: any other input dimension
            changed = config.N + 1
        elif isinstance(value, bool):               # seed_per_α
            changed = not value
        elif isinstance(value, str):
            changed = other_names[field.name]
        elif isinstance(value, int):
            changed = value + 1
        elif field.name == "teacher_damping":       # in (0, 1): the default 0.85 can only move inside
            changed = value - 0.25
        else:
            changed = value + 0.25                  # not value / 2: κ = 0 would not change

        assert dataclasses.replace(config, **{field.name: changed}).key() != config.key(), field.name


def test_key_is_pinned():
    """The key must not change between sessions or machines: stored results are found by it.

    If this fails after a change to Config, results stored under the old keys are no longer found. A setting written
    out at its default gives the same key as leaving it out.
    """
    assert Config(N=200, P=200, g=0.9).key() == "436091ef7aec"
    assert Config(N=200, P=200).key() == "436091ef7aec"
    assert Config(N=200, P=200, task="seq").key() == "13ff13d9cf20"
    assert Config(N=200, P=200, task="delay").key() == "f1de9be04fa6"


def test_default_gain_is_the_prx_gain():
    """g = 0.9 by default (the gain of the PRX experiments; new runs never use g = 1)."""
    assert Config().g == 0.9


def test_a_new_field_at_its_default_keeps_the_keys():
    """Settings at their default are left out of the hash, so a Config with one more field (at its default) has the
    same keys as before; a non-default value of the new field gives a new key."""
    Extended = dataclasses.make_dataclass("Extended", [("new_option", float, dataclasses.field(default=0.0))],
                                          bases=(Config,), frozen=True)
    config = Config(N=200, P=200, g=0.9)
    assert Extended(N=200, P=200, g=0.9).key() == config.key()
    assert Extended(N=200, P=200, g=0.9, new_option=1.0).key() != config.key()


def test_teacher_norm_at_its_default_keeps_the_pinned_keys():
    """teacher_norm at its default "unit" leaves every key as pinned; "drawn"
    is a new key."""
    assert Config(N=200, P=200, teacher_norm="unit").key() == "436091ef7aec"
    assert Config(N=200, P=200, teacher_norm="drawn").key() != "436091ef7aec"


def test_observed_steps_at_their_default_keep_the_pinned_keys():
    """observed at its default "all" leaves every key as pinned; "last" is a
    new key."""
    assert Config(N=200, P=200, observed="all").key() == "436091ef7aec"
    assert Config(N=200, P=200, observed="last").key() != "436091ef7aec"


def test_damping_enters_the_key_only_for_damped_teachers():
    """teacher_damping is hashed only for the tasks that use it: another r is another key for the pulse, and the
    keys of the other tasks do not depend on it (they must keep the default)."""
    assert Config(N=200, P=200, teacher_damping=0.5).key() != "436091ef7aec"
    assert Config(N=200, P=200, task="leak").key() == Config(N=200, P=200, task="leak", teacher_damping=0.85).key()


def test_seeds_per_α():
    """seed_per_α off (the default): the data seed is the seed at every α and the key is unchanged; on: seed +
    1000 round(100 α) for the data and 10^5 round(100 α) for the chains, and a new key."""
    assert Config(N=200, P=100, seed=2).data_seed == 2
    assert Config(N=200, P=100, seed=2).chain_seed_offset == 0
    on = Config(N=200, P=100, seed=2, seed_per_α=True)
    assert (on.data_seed, on.chain_seed_offset) == (2 + 1000 * 50, 10 ** 5 * 50)
    assert Config(N=200, P=200, seed_per_α=False).key() == "436091ef7aec"
    assert Config(N=200, P=200, seed_per_α=True).key() != "436091ef7aec"


def test_observed_steps():
    """Array indices t - 1 of the steps with a target: all T, or only t = T (sequential MNIST, PRX App. D.1)."""
    np.testing.assert_array_equal(Config(N=10, P=10, T=5).observed_steps, np.arange(5))
    np.testing.assert_array_equal(Config(N=10, P=10, T=5, observed="last").observed_steps, [4])
