"""Tests of the platform and precision choice (rnnbayes/__init__.py) and of the guards that depend on it.

The platform is fixed when rnnbayes is imported, so the choice itself is tested in fresh Python processes. The guards
(theory refuses, sampling needs --float32 without float64) are tested in this process by switching
rnnbayes.DOUBLE_PRECISION off, as on an Apple GPU. The tests on a GPU are marked (mps, cuda), left out of a plain
`pytest`, and run with `pytest -m mps` or `pytest -m cuda` where that GPU answers (skipped otherwise).
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import rnnbayes
from rnnbayes import tasks, theory
from rnnbayes.config import Config
from figures import runs

REPOSITORY = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMALL = Config(N=6, P=4, T=3, units="erf", task="seq", P_test=5)


def _in_fresh_process(code: str, platforms: str | None) -> dict:
    """Run `code` (which prints one JSON line last) in a new Python with JAX_PLATFORMS set (None: unset)."""
    environment = {name: value for name, value in os.environ.items() if name != "JAX_PLATFORMS"}
    if platforms is not None:
        environment["JAX_PLATFORMS"] = platforms

    result = subprocess.run([sys.executable, "-c", code], cwd=REPOSITORY, env=environment, capture_output=True,
                            text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


CHOICE = """
import json, jax, rnnbayes
print(json.dumps(dict(platform=rnnbayes.PLATFORM, double=rnnbayes.DOUBLE_PRECISION, x64=jax.config.jax_enable_x64,
                      backend=jax.default_backend())))
"""


def _require_device(platform: str) -> None:
    """Skip the test unless a device of `platform` answers in a fresh process (plugin installed, GPU present)."""
    try:
        _in_fresh_process("import json, jax; jax.devices(); print(json.dumps({}))", platform)
    except (AssertionError, subprocess.TimeoutExpired):
        pytest.skip(f"no {platform} device on this machine")


def test_the_default_platform_is_the_cpu_in_double_precision():
    """Without JAX_PLATFORMS the package runs on the CPU in float64, even with a GPU plugin installed."""
    choice = _in_fresh_process(CHOICE, None)
    assert choice == dict(platform="cpu", double=True, x64=True, backend="cpu")


def test_a_chosen_platform_is_kept():
    """JAX_PLATFORMS=cpu is used as given."""
    assert _in_fresh_process(CHOICE, "cpu")["platform"] == "cpu"


def test_without_float64_the_theory_refuses(monkeypatch):
    """With DOUBLE_PRECISION off (Apple GPU), the saddle point and the prediction raise and name the CPU route."""
    monkeypatch.setattr(rnnbayes, "DOUBLE_PRECISION", False)
    data = tasks.make_data(SMALL)
    with pytest.raises(RuntimeError, match="float64"):
        theory.solve(SMALL, data)

    with pytest.raises(RuntimeError, match="JAX_PLATFORMS=cpu"):
        theory.prediction(SMALL, data, np.zeros(6))


def test_without_float64_sampling_needs_float32(monkeypatch):
    """With DOUBLE_PRECISION off, float64 chains (no --float32, or MALA) are refused; --float32 HMC chains pass."""
    monkeypatch.setattr(rnnbayes, "DOUBLE_PRECISION", False)

    class Options:
        batch_chains, float32 = True, False

    jobs = [runs.ChainJob(SMALL, c) for c in range(4)]
    with pytest.raises(RuntimeError, match="--float32"):
        runs.sampling_units(jobs, Options())

    Options.float32 = True
    assert [len(unit) for unit in runs.sampling_units(jobs, Options())] == [4]
    with pytest.raises(RuntimeError, match="MALA"):
        runs.sampling_units(jobs + [runs.ChainJob(SMALL, 0, sampler="mala", start="map")], Options())


def test_a_stored_chain_records_its_platform(tmp_path):
    """Every stored chain says where it ran; the platform is not part of the identity of the chain."""
    job = runs.ChainJob(SMALL, 0, 60, record_every=20)
    row = runs.hmc_chain(job, str(tmp_path))
    assert row["platform"] == rnnbayes.PLATFORM == "cpu"
    assert "platform" not in row["settings"]


ON_GPU = """
import json, sys, numpy as np, rnnbayes
from rnnbayes import tasks, theory
from rnnbayes.config import Config
from figures import runs
small = Config(N=6, P=4, T=3, units="erf", task="seq", P_test=5)
try:
    θ = [float(x) for x in theory.solve(small, tasks.make_data(small)).θ]
except RuntimeError:
    θ = None
precision = "float64" if rnnbayes.DOUBLE_PRECISION else "float32"
jobs = [runs.ChainJob(small, c, 60, record_every=20, precision=precision) for c in range(4)]
rows = runs.hmc_chains(jobs, "{root}")
print(json.dumps(dict(platform=rnnbayes.PLATFORM, double=rnnbayes.DOUBLE_PRECISION, θ=θ,
                      platforms=[row["platform"] for row in rows],
                      finite=bool(all(np.all(np.isfinite(row["test_error"])) for row in rows)))))
"""


@pytest.mark.mps
def test_on_the_apple_gpu_float32_chains_run_and_the_theory_refuses(tmp_path):
    """On JAX_PLATFORMS=mps: float32 everywhere, the theory refuses, and a batch of four float32 HMC chains (60
    iterations) runs, with finite test errors, stored with platform "mps"."""
    _require_device("mps")
    result = _in_fresh_process(ON_GPU.replace("{root}", str(tmp_path)), "mps")
    assert result == dict(platform="mps", double=False, θ=None, platforms=["mps"] * 4, finite=True)


@pytest.mark.cuda
def test_on_an_nvidia_gpu_the_theory_matches_the_cpu_and_float64_chains_run(tmp_path):
    """On JAX_PLATFORMS=cuda: float64, the saddle point equals the CPU's (1e-6: L-BFGS-B stops at gradient 1e-6, and
    GPU reductions round differently), and a batch of four float64 HMC chains (60 iterations) runs, with finite test
    errors, stored with platform "cuda"."""
    _require_device("cuda")
    on_gpu = _in_fresh_process(ON_GPU.replace("{root}", str(tmp_path / "cuda")), "cuda")
    on_cpu = _in_fresh_process(ON_GPU.replace("{root}", str(tmp_path / "cpu")), "cpu")
    assert (on_gpu["platform"], on_gpu["double"], on_gpu["platforms"], on_gpu["finite"]) == ("cuda", True,
                                                                                                ["cuda"] * 4, True)
    np.testing.assert_allclose(on_gpu["θ"], on_cpu["θ"], rtol=1e-6, atol=1e-6)
