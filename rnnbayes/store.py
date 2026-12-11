"""Results on disk: tables of rows, one row per computed result, found again by the hash of its Config.

A table is one JSON-lines file, `<root>/<table>.jsonl` (e.g. "theory", "mala"). Each row is

    {"key": config.key(), "config": {every setting}, "date": ISO time (UTC), "values": {what was computed}}

Several rows may share a key: every chain of a sampler is its own row, and statistics are formed over them
(results are judged by converged statistics across chains, not by reproducing a seed). Rows are only appended,
never rewritten, one line per write, so parallel runs can share a table.

Values are JSON: numbers, strings, lists, dicts, and arrays (numpy or JAX, real or complex), which come back as numpy
arrays; NamedTuples (e.g. theory.TheoryResult) are stored as dicts of their fields.

This is the only module of the package that reads or writes files. The default root is `results/` (inside the
repository), or the folder named by the environment variable RNNBAYES_RESULTS.

Deliberately not here: binary formats (npz) for very large arrays (added when a figure needs them); the code version
that produced a row (the git history of the figure scripts records it).

Public, in reading order:
    RESULTS     the default root directory
    save        append one row to a table
    load        the values of every row of a table with this config
    cached      the stored values of a config, or compute, save and return them
    load_all    every row of a table, as (Config, values) pairs, for scans
    merge       append the rows of another root's tables (e.g. one cluster job's) that a table does not have yet
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import os
import re
from typing import Any, Callable

import jax
import numpy as np

from rnnbayes.config import Config

# results/ at the repository root, or the folder named by the environment variable RNNBAYES_RESULTS
RESULTS = os.environ.get("RNNBAYES_RESULTS",
                         os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"))


def save(table: str, config: Config, values: dict, root: str = RESULTS) -> None:
    """Append the row {key, config, date, values} to `<root>/<table>.jsonl`, creating the file if needed.

    Args:
        table: table name, letters, digits and _ only.
        config: the settings the values were computed with.
        values: what was computed (see the module docstring for the allowed types).
        root: directory of the tables.
    """
    row = {"key": config.key(), "config": dataclasses.asdict(config),
           "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "values": _encode(values)}
    line = json.dumps(row, ensure_ascii=False) + "\n"
    os.makedirs(root, exist_ok=True)
    with open(_path(table, root), "a", encoding="utf-8") as file:
        file.write(line)                       # one write per row: appends from parallel runs do not interleave


def load(table: str, config: Config, root: str = RESULTS) -> list[dict]:
    """The values of every row of `table` computed with `config`, oldest first.

    Args:
        table: table name.
        config: the settings to look up.
        root: directory of the tables.

    Returns:
        List of values dicts (arrays as numpy arrays); empty if there is none or the table does not exist.

    Raises:
        ValueError: a row has this key but different settings (a hash collision, or a changed default; see Config.key).
    """
    settings = dataclasses.asdict(config)
    matches = [row for row in _rows(table, root) if row["key"] == config.key()]
    for row in matches:
        if _settings(row) != settings:
            raise ValueError(f"table {table!r}: row dated {row['date']} has key {row['key']} but settings "
                             f"{row['config']}, not {settings}")

    return [_decode(row["values"]) for row in matches]


def cached(table: str, config: Config, compute: Callable[[], dict], root: str = RESULTS) -> dict:
    """The stored values of `config` in `table` if there are any (the newest row), else compute(), saved first.

    For deterministic results (theory); for chains, call `save` once per chain and `load` them all.

    Args:
        table: table name.
        config: the settings.
        compute: () -> values, run only when nothing is stored.
        root: directory of the tables.

    Returns:
        Values dict, as `load` returns it (also when just computed, so both paths give the same types).
    """
    stored = load(table, config, root)
    if stored:
        return stored[-1]

    save(table, config, compute(), root)
    return load(table, config, root)[-1]


def load_all(table: str, root: str = RESULTS) -> list[tuple[Config, dict]]:
    """Every row of a table as (Config, values) pairs, oldest first (for scans over settings).

    Args:
        table: table name.
        root: directory of the tables.

    Returns:
        List of (Config, values); empty if the table does not exist.
    """
    return [(Config(**_settings(row)), _decode(row["values"])) for row in _rows(table, root)]


def merge(source: str, root: str = RESULTS) -> int:
    """Append every row of every table in `source` that is not already, line for line, in the same table of `root`.

    For results written by separate jobs to their own roots (one writer per file, safe on shared file systems).
    Merging twice adds nothing the second time.

    Args:
        source: directory of the tables to merge.
        root: directory of the tables to merge into.

    Returns:
        Number of rows appended.
    """
    appended = 0
    for name in sorted(os.listdir(source)):
        table, extension = os.path.splitext(name)
        if extension != ".jsonl":
            continue

        path = _path(table, root)
        present = set()
        if os.path.exists(path):
            with open(path, encoding="utf-8") as file:
                present = {line.rstrip("\n") for line in file}

        with open(os.path.join(source, name), encoding="utf-8") as file:
            new = [line.rstrip("\n") for line in file if line.strip() and line.rstrip("\n") not in present]

        os.makedirs(root, exist_ok=True)
        with open(path, "a", encoding="utf-8") as file:
            file.writelines(line + "\n" for line in new)

        appended += len(new)

    return appended


def _settings(row: dict) -> dict:
    """The settings of a row, with every Config field the row was written without at its default.

    A field added to Config later is left out of the key at its default (Config.key), so a row written before the
    field existed is the row of that default and is found by it.
    """
    defaults = {field.name: field.default for field in dataclasses.fields(Config)}
    return {**defaults, **row["config"]}


def _path(table: str, root: str) -> str:
    """`<root>/<table>.jsonl`, after checking that the name cannot leave the directory."""
    if not re.fullmatch(r"[A-Za-z0-9_]+", table):
        raise ValueError(f"table names use letters, digits and _ only, got {table!r}")

    return os.path.join(root, table + ".jsonl")


def _rows(table: str, root: str) -> list[dict]:
    """The parsed rows of a table; [] if its file does not exist."""
    path = _path(table, root)
    if not os.path.exists(path):
        return []

    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _encode(value: Any) -> Any:
    """A JSON-ready copy: arrays -> {"array": real part, "imag": imaginary part or None}, NamedTuples -> dicts."""
    if hasattr(value, "_asdict"):
        return _encode(value._asdict())

    if isinstance(value, dict):
        return {str(name): _encode(item) for name, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]

    if isinstance(value, (np.ndarray, jax.Array, np.generic, complex)):
        array = np.asarray(value)
        if np.iscomplexobj(array):
            return {"array": array.real.tolist(), "imag": array.imag.tolist()}

        return {"array": array.tolist(), "imag": None}

    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    raise TypeError(f"cannot store a value of type {type(value).__name__}; use numbers, strings, lists, dicts or arrays")


def _decode(value: Any) -> Any:
    """Inverse of _encode: {"array", "imag"} -> numpy arrays (0-d for scalars), NamedTuples stay dicts."""
    if isinstance(value, dict) and set(value) == {"array", "imag"}:
        array = np.array(value["array"])
        return array if value["imag"] is None else array + 1j * np.array(value["imag"])

    if isinstance(value, dict):
        return {name: _decode(item) for name, item in value.items()}

    if isinstance(value, list):
        return [_decode(item) for item in value]

    return value
