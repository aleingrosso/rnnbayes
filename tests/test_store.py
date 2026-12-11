"""Tests of rnnbayes.store: round trip of every value type, lookup by config, several rows per key, the cache,
scans, refusals (bad names, unstorable values, a key whose settings differ), and appends from parallel processes.
All tables live in pytest's temporary directory; nothing is written to results/."""
import dataclasses
import json
import multiprocessing
import os
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
import pytest

from rnnbayes import store
from rnnbayes.config import Config


class _Result(NamedTuple):
    F: float
    θ: np.ndarray


def test_every_value_type_comes_back(tmp_path):
    values = {"F": -1.25, "n": 3, "name": "erf", "missing": None, "ok": True,
              "Q": np.arange(6.0).reshape(2, 3), "λ_J": np.array([1 + 2j, -0.5j]), "jax": jnp.ones(2),
              "scalar": np.float64(0.1), "nested": {"list": [1, np.array([2.0])]}, "result": _Result(0.5, np.zeros(2))}
    store.save("theory", Config(), values, str(tmp_path))
    (back,) = store.load("theory", Config(), str(tmp_path))
    assert back["F"] == -1.25 and back["n"] == 3 and back["name"] == "erf" and back["missing"] is None and back["ok"]
    np.testing.assert_array_equal(back["Q"], values["Q"])
    np.testing.assert_array_equal(back["λ_J"], values["λ_J"])
    np.testing.assert_array_equal(back["jax"], np.ones(2))
    assert back["scalar"] == 0.1 and back["nested"]["list"][0] == 1
    np.testing.assert_array_equal(back["nested"]["list"][1], [2.0])
    assert back["result"]["F"] == 0.5 and back["result"]["θ"].shape == (2,)


def test_rows_are_found_by_config_and_accumulate(tmp_path):
    root = str(tmp_path)
    for chain in range(3):
        store.save("mala", Config(N=50), {"chain": chain}, root)

    store.save("mala", Config(N=60), {"chain": 9}, root)
    assert [row["chain"] for row in store.load("mala", Config(N=50), root)] == [0, 1, 2]
    assert store.load("mala", Config(N=70), root) == []
    assert store.load("hmc", Config(N=50), root) == []


def test_cached_computes_once(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"θ": np.array([0.1, 0.2])}

    first = store.cached("theory", Config(g=0.9), compute, str(tmp_path))
    second = store.cached("theory", Config(g=0.9), compute, str(tmp_path))
    assert len(calls) == 1
    assert type(first["θ"]) is np.ndarray and np.array_equal(first["θ"], second["θ"])


def test_load_all_returns_the_configs(tmp_path):
    configs = [Config(N=40, P=40 * k, g=0.9) for k in (1, 2)]
    for config in configs:
        store.save("theory", config, {"P": config.P}, str(tmp_path))

    rows = store.load_all("theory", str(tmp_path))
    assert [config for config, _ in rows] == configs and rows[1][1]["P"] == 80


def test_a_key_with_other_settings_is_refused(tmp_path):
    """A row whose settings do not match its key (collision or changed default) is reported, not returned."""
    row = {"key": Config().key(), "config": dataclasses.asdict(Config(N=7)),
           "date": "2026-12-04T00:00:00+00:00", "values": {}}
    (tmp_path / "theory.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has key"):
        store.load("theory", Config(), str(tmp_path))


def test_bad_names_and_values_are_refused(tmp_path):
    with pytest.raises(ValueError, match="table names"):
        store.save("../outside", Config(), {}, str(tmp_path))

    with pytest.raises(TypeError, match="cannot store"):
        store.save("theory", Config(), {"f": lambda: 0}, str(tmp_path))

    assert not (tmp_path / "theory.jsonl").exists()


def _append_rows(arguments):
    root, worker = arguments
    for i in range(50):
        store.save("chains", Config(seed=worker), {"i": i, "padding": np.zeros(200)}, root)


def test_parallel_appends_do_not_interleave(tmp_path):
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        pool.map(_append_rows, [(str(tmp_path), worker) for worker in range(4)])

    rows = store.load_all("chains", str(tmp_path))
    assert len(rows) == 200
    for worker in range(4):
        assert sorted(row["i"] for row in store.load("chains", Config(seed=worker), str(tmp_path))) == list(range(50))


def test_merge_appends_the_missing_rows_once(tmp_path):
    """Rows of a job's root reach the main tables; rows already there and a second merge add nothing."""
    main, job = str(tmp_path / "main"), str(tmp_path / "job")
    shared, other = Config(N=10), Config(N=20)
    store.save("hmc_chain", shared, {"x": 1.0}, root=main)
    with open(os.path.join(main, "hmc_chain.jsonl"), encoding="utf-8") as file:
        first_line = file.read()

    os.makedirs(job)
    with open(os.path.join(job, "hmc_chain.jsonl"), "w", encoding="utf-8") as file:
        file.write(first_line)                                     # a row the main table already has

    store.save("hmc_chain", shared, {"x": 2.0}, root=job)
    store.save("hmc_final", other, {"y": 3.0}, root=job)
    assert store.merge(job, main) == 2
    assert store.merge(job, main) == 0
    assert [row["x"] for row in store.load("hmc_chain", shared, root=main)] == [1.0, 2.0]
    assert store.load("hmc_final", other, root=main) == [{"y": 3.0}]


def test_default_root_is_results_at_the_repository_root():
    """results/ next to the package folder, unless RNNBAYES_RESULTS names another folder."""
    repository = os.path.dirname(os.path.dirname(os.path.abspath(store.__file__)))
    assert store.RESULTS == os.environ.get("RNNBAYES_RESULTS", os.path.join(repository, "results"))


def test_rows_from_before_a_new_field_are_found(tmp_path):
    """A row written without a field of Config (as before the field was added) is the row of that field's default:
    found by load, without a settings mismatch."""
    root = str(tmp_path)
    config = Config(N=7, P=3)
    store.save("theory", config, {"F": 1.0}, root)
    path = os.path.join(root, "theory.jsonl")
    row = json.loads(open(path).read())
    del row["config"]["teacher_norm"]
    with open(path, "w") as file:
        file.write(json.dumps(row) + "\n")

    assert store.load("theory", config, root) == [{"F": 1.0}]
    assert store.load("theory", dataclasses.replace(config, teacher_norm="drawn"), root) == []
