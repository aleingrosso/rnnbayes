"""Tests of figures.runs: the identity of a cached chain (sampler settings and recorded observables), and the
cache of optimization results by their number of starts.

A stored chain must match the sampler settings and record every observable a request reads (a chain without
eigenvalues never serves a request for them). Rows are staged in a temporary table; no chain is run.
"""
import numpy as np
import pytest

from rnnbayes import store
from rnnbayes.config import Config
from figures import runs

CONFIG = Config(N=6, P=3, T=2)


def _stage(job: runs.ChainJob, root: str, **fields) -> dict:
    """Store a row as hmc_chain would for `job`, with the given recorded fields."""
    values = dict(settings=runs.hmc_settings(job), records=runs.hmc_records(job), acceptance=0.7, step_size=0.01,
                  test_error=np.array([1.0]), **fields)
    store.save("hmc_chain", job.config, values, root)
    return values


def test_a_chain_without_eigenvalues_does_not_serve_a_request_for_them(tmp_path):
    root = str(tmp_path)
    _stage(runs.ChainJob(CONFIG, 0), root)
    assert runs.stored_chains(CONFIG, root=root, with_spectrum=True) == []
    assert len(runs.stored_chains(CONFIG, root=root)) == 1


def test_a_chain_with_more_records_serves_a_request_for_fewer(tmp_path):
    root = str(tmp_path)
    staged = _stage(runs.ChainJob(CONFIG, 0, with_spectrum=True, with_backward_covariance=True), root,
                    λ_J=np.ones((1, 6), complex), Q=np.eye(2)[None])
    assert len(runs.stored_chains(CONFIG, root=root, with_spectrum=True)) == 1
    assert runs.hmc_chain(runs.ChainJob(CONFIG, 0), root=root)["acceptance"] == staged["acceptance"]   # loaded, not run
    assert runs.stored_chains(CONFIG, root=root, with_gains=True) == []


def test_probe_outputs_and_recorded_outputs_are_matched_by_identity(tmp_path):
    root = str(tmp_path)
    probe = np.random.default_rng(0).standard_normal((1, 2, 6))
    _stage(runs.ChainJob(CONFIG, 0, probe=probe, record_outputs=(3,)), root, probe_outputs=np.zeros((1, 1, 2)),
           outputs=np.zeros((1, 1, 2)))
    assert len(runs.stored_chains(CONFIG, root=root, probe=probe.copy(), record_outputs=(3,))) == 1
    assert runs.stored_chains(CONFIG, root=root, probe=probe + 1e-9) == []
    assert runs.stored_chains(CONFIG, root=root, record_outputs=(4,)) == []


def test_probe_hash_depends_on_values_and_shape():
    probe = np.arange(12.0).reshape(1, 2, 6)
    assert runs.probe_hash(None) is None
    assert runs.probe_hash(probe) == runs.probe_hash(probe.astype(np.float32))
    assert runs.probe_hash(probe) != runs.probe_hash(probe.reshape(2, 1, 6))


def test_rows_stored_without_records_count_by_their_fields(tmp_path):
    """Rows written before "records" existed: a field present serves its request; outputs and probe never do."""
    root = str(tmp_path)
    job = runs.ChainJob(CONFIG, 0)
    store.save("hmc_chain", CONFIG, dict(settings=runs.hmc_settings(job), test_error=np.array([1.0]),
                                         λ_J=np.ones((1, 6), complex)), root)
    assert len(runs.stored_chains(CONFIG, root=root, with_spectrum=True)) == 1
    assert runs.stored_chains(CONFIG, root=root, record_outputs=(0,)) == []


def test_hmc_settings_of_the_paper_chains():
    """The settings of a default HMC chain are the dict every stored chain carries (no "sampler" entry), so new jobs
    find the chains already run; an explicit start equal to the shared one is the same chain."""
    expected = dict(n_steps=12000, n_leapfrog=20, burn_in=4000, record_every=100, step_size=1e-3, chain=2, start="prior")
    assert runs.hmc_settings(runs.ChainJob(CONFIG, 2)) == expected
    assert runs.hmc_settings(runs.ChainJob(CONFIG, 2, start="prior")) == expected
    assert runs.hmc_settings(runs.ChainJob(CONFIG, 2, start="map"))["start"] == "map"


def test_mala_chains_and_other_starts_are_other_chains(tmp_path):
    """A MALA chain (Fig. 3) or a MAP start where the shared start is a prior draw (Fig. 7) never serves, and
    is never served by, the shared HMC chain of the same index."""
    root = str(tmp_path)
    hmc, mala = runs.ChainJob(CONFIG, 2), runs.ChainJob(CONFIG, 2, 4800, sampler="mala", start="map", record_every=32)
    _stage(hmc, root)
    assert runs.stored_job_chains([mala], root) == []
    assert runs.stored_job_chains([runs.ChainJob(CONFIG, 2, start="map")], root) == []
    _stage(mala, root)
    assert runs.stored_job_chains([mala], root)[0]["settings"]["sampler"] == "mala"
    assert len(runs.stored_job_chains([hmc, mala], root)) == 2
    assert runs.hmc_settings(mala)["burn_in"] == 1600 and runs.hmc_settings(mala)["step_size"] == runs.MALA_STEP_SIZE


def test_bad_samplers_and_starts_are_refused():
    for job, message in ((runs.ChainJob(CONFIG, 0, sampler="nuts"), "sampler must be one of"),
                         (runs.ChainJob(CONFIG, 0, start="mode"), "start must be one of")):
        with pytest.raises(ValueError, match=message):
            runs.hmc_settings(job)


def test_a_row_with_fewer_starts_does_not_serve_a_request_for_more(tmp_path):
    """cached_with_starts: a 1-start row serves 1 start, not 4; the 4-start row then serves both."""
    root, calls = str(tmp_path), []

    def compute(n: int):
        def values() -> dict:
            calls.append(n)
            return dict(F=float(-n), n_starts=n)

        return values

    assert runs.cached_with_starts("theory", CONFIG, compute(1), 1, root)["F"] == -1.0
    assert runs.cached_with_starts("theory", CONFIG, compute(4), 4, root)["F"] == -4.0
    assert runs.cached_with_starts("theory", CONFIG, compute(4), 4, root)["F"] == -4.0
    assert runs.cached_with_starts("theory", CONFIG, compute(1), 1, root)["F"] == -4.0
    assert calls == [1, 4]


def test_finite_width_spectrum_is_computed_once_and_cached(tmp_path):
    """A tiny linear single pulse: nothing stored before; one row with 80 networks of N eigenvalues after; the second
    call loads it (same eigenvalues). Theory and spectrum go to the temporary root."""
    root = str(tmp_path)
    config = Config(N=8, P=6, T=3, g=0.9, β=4.0, task="pulse", P_test=10)
    assert runs.stored_finite_width(config, root) is None
    first = runs.finite_width_spectrum(config, root=root)
    assert first["λ_J"].shape == (runs.FINITE_WIDTH["n_keep"], 8)
    assert first["θ"].shape == (runs.FINITE_WIDTH["n_keep"], 6)
    again = runs.finite_width_spectrum(config, root=root)
    np.testing.assert_array_equal(again["λ_J"], first["λ_J"])
    assert len(store.load("finite_width", config, root)) == 1
    assert len(store.load("theory", config, root)) == 1


def test_chain_seeds_per_α():
    """Chain keys 1000 c + seed by default (the same at every α); with seed_per_α offset by 10^5 round(100 α)
    so two α never share a chain key."""
    small, large = Config(N=20, P=10, seed=1), Config(N=20, P=20, seed=1)
    assert runs.chain_seed(runs.ChainJob(small, 2)) == runs.chain_seed(runs.ChainJob(large, 2)) == 2001
    small, large = Config(N=20, P=10, seed=1, seed_per_α=True), Config(N=20, P=20, seed=1, seed_per_α=True)
    assert runs.chain_seed(runs.ChainJob(small, 2)) == 2001 + 10 ** 5 * 50
    assert runs.chain_seed(runs.ChainJob(small, 2)) != runs.chain_seed(runs.ChainJob(large, 2))


def test_a_chain_without_its_mean_output_does_not_serve_a_request_for_it(tmp_path):
    root = str(tmp_path)
    _stage(runs.ChainJob(CONFIG, 0), root)
    assert runs.stored_chains(CONFIG, root=root, with_mean_output=True) == []
    _stage(runs.ChainJob(CONFIG, 1, with_mean_output=True), root, mean_output_error=0.5,
           mean_output_deviation=np.zeros((2, 2)))
    assert len(runs.stored_job_chains([runs.ChainJob(CONFIG, 1, with_mean_output=True)], root)) == 1


def test_posterior_mean_prediction_is_the_error_of_the_mean_output():
    """ε_test = error of the mean output + variance over records (the decomposition of eq:eps), on the observed
    steps only (MNIST: the last step)."""
    rng = np.random.default_rng(0)
    outputs, y = rng.standard_normal((50, 4, 3)), rng.standard_normal((4, 3))
    for observed in ("all", "last"):
        config = Config(N=6, P=3, T=3, observed=observed)
        steps = config.observed_steps
        result = runs.posterior_mean_prediction(outputs, y, config)
        per_record = np.mean(((outputs - y)[:, :, steps]) ** 2)
        variance = np.mean(np.var(outputs, axis=0)[:, steps])
        assert np.isclose(result["mean_output_error"] + variance, per_record, rtol=1e-12)
        assert result["mean_test_outputs"].shape == (4, 3)
        assert np.isclose(np.mean(result["mean_output_deviation"] ** 2), result["mean_output_error"], rtol=1e-12)


def test_cross_chain_mean_error_is_the_mean_over_pairs_and_removes_the_variance_bias():
    """The closed form equals the mean over pairs A != B of d_A d_B; on chains whose mean outputs scatter around a
    common bias b, it estimates b^2 without the scatter variance s^2 that the error of one chain's mean output adds."""
    rng = np.random.default_rng(1)
    d = [rng.standard_normal((3, 2)) for _ in range(4)]
    pairs = [np.mean(d[A] * d[B]) for A in range(4) for B in range(4) if A != B]
    assert np.isclose(runs.cross_chain_mean_error(d), np.mean(pairs), rtol=1e-12)
    b, s = 0.3, 1.0
    chains = [b + s * rng.standard_normal((20000, 1)) for _ in range(4)]
    assert abs(runs.cross_chain_mean_error(chains) - b ** 2) < 0.03
    assert abs(np.mean([np.mean(c ** 2) for c in chains]) - (b ** 2 + s ** 2)) < 0.05
    with pytest.raises(ValueError):
        runs.cross_chain_mean_error(d[:1])


SMALL = Config(N=6, P=4, T=3, units="erf", task="seq", P_test=5)


def test_chains_run_together_are_stored_as_the_chains_run_alone(tmp_path):
    """hmc_chains on the four chains of a set (MAP and prior starts) stores what hmc_chain stores for each, to
    rounding (1e-8), on a short run (240 iterations, a record every 20)."""
    jobs = [runs.ChainJob(SMALL, c, 240, with_spectrum=True, with_mean_output=True, record_every=20)
            for c in range(len(runs.CHAIN_STARTS))]
    together = runs.hmc_chains(jobs, str(tmp_path / "together"))
    for job, row in zip(jobs, together):
        alone = runs.hmc_chain(job, str(tmp_path / "alone"))
        assert row["settings"] == alone["settings"] and row["records"] == alone["records"]
        for field in ("test_error", "λ_J", "first_training_outputs", "mean_output_error", "step_size"):
            np.testing.assert_allclose(row[field], alone[field], rtol=1e-8, atol=1e-10)


def test_float32_chains_are_marked_and_serve_the_figures(tmp_path):
    """A float32 chain runs in single precision, stores precision "float32" in its settings, and is found by the
    float64 request of a figure (same law); MALA refuses float32."""
    root = str(tmp_path)
    job = runs.ChainJob(SMALL, 0, 60, record_every=20, precision="float32")
    row = runs.hmc_chain(job, root)
    assert row["settings"]["precision"] == "float32" and np.all(np.isfinite(row["test_error"]))
    assert len(runs.stored_job_chains([job._replace(precision="float64")], root)) == 1
    assert "precision" not in runs.hmc_settings(job._replace(precision="float64"))
    with pytest.raises(ValueError, match="precision"):
        runs.hmc_settings(job._replace(sampler="mala"))


def test_sampling_units_group_the_hmc_chains_of_a_set():
    """--batch-chains groups the HMC chains of each set; MALA and probe chains stay alone; --float32 marks HMC only."""
    class Options:
        batch_chains, float32 = True, True

    other = Config(N=6, P=3, T=2, seed=1)
    jobs = [runs.ChainJob(CONFIG, c) for c in range(4)] + [runs.ChainJob(other, c) for c in range(4)]
    jobs += [runs.ChainJob(CONFIG, 0, sampler="mala", start="map"), runs.ChainJob(CONFIG, 1, probe=np.ones((1, 2, 6)))]
    units = runs.sampling_units(jobs, Options())
    assert [len(unit) for unit in units] == [4, 4, 1, 1]
    assert [job.precision for job in units[0]] == ["float32"] * 4 and units[2][0].precision == "float64"
