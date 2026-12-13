"""The runs shared by the figure scripts: data, cached theory points, cached HMC chains, parallel workers.

    load_data        tasks.make_data, with data/mnist.pkl.gz read for the task "mnist"
    mnist_available  whether that file is present
    mnist_training_images  the raw pooled MNIST training images (Fig. 2b)
    cached_with_starts  a cached optimization result computed with at least the requested number of starts
    theory_point     theory.solve on one training set, cached in the table "theory" (pulse: ε_test by App. B.3, eq:lin-eps)
    posterior_mean_theory   the theory's error of the posterior-mean prediction and posterior variance (Fig. 11)
    FINITE_WIDTH     the settings of the finite-width theory spectra (Figs. 4, 5b, 7b, 12c; App. B.2, F)
    finite_width_spectrum  eigenvalues of networks of the finite-width theory, cached in the table "finite_width"
    stored_finite_width    the same, only if already stored (None otherwise)
    ChainJob         one chain to run: config, chain index, length, sampler and start, what to record
    hmc_settings     the sampler settings of a chain (its identity in the table)
    MALA_STARTS_FIG3 the starts of the 8 MALA chains of Fig. 3
    hmc_records      what a chain records (λ_J, gains, outputs, Q, probe hash), stored with it
    probe_hash       hash of the probe inputs
    satisfies        whether a stored chain has the settings and every record a job needs
    chain_seed       the seed of a chain's keys (one per α with config.seed_per_α)
    hmc_chain        run (or load) one chain of the full network (HMC or MALA), cached in the table "hmc_chain"
    hmc_chains       the same for the HMC chains of one training set, run together (samplers.run_hmc_chains)
    posterior_mean_prediction  the mean output of a chain on the test sequences and its error (Fig. 11)
    cross_chain_mean_error     the unbiased error of the posterior-mean prediction from independent chains (Fig. 11)
    final_weights    the last sampled network of a chain run with keep_final, from the table "hmc_final"
    stored_chains    the chains of one training set already stored, without running any
    stored_job_chains  the stored chains of a list of jobs, without running any
    SimulatedPoint   the simulations at one α: mean ± s.e. over sets, range over chains, agreement
    simulated_point  SimulatedPoint from the stored chains of several training sets
    run_parallel     function(job) for every job in spawned worker processes
    add_job_options  the options --job and --list-jobs of a figure script, for cluster job arrays
    run_job_option   do what --job or --list-jobs asks; whether the script should stop there
    sample           run the missing chains of a figure (--sample), one at a time or set by set (--batch-chains)
    sampling_units   the chains grouped as they are run (alone, or the chains of one set with --batch-chains)
    run_unit         run (or load) the chains of one such unit
    merge_jobs       merge the tables of every finished cluster job into results

Cluster job arrays: `script.py --list-jobs` numbers the HMC chains of a figure; `script.py --job i` runs chain i alone
and writes it to results/jobs/<figure>_<i>/ (one writer per file: appends from many nodes to one shared file
are not safe on network file systems); `python -c "from figures import runs; runs.merge_jobs()"` then merges
them into the main tables.

HMC with the settings of the paper (App. F): 4 chains per training set, 2 from
a MAP start (Adam) and 2 from prior draws; 20 leapfrog steps per iteration, burn-in a third of the run, a record of
the test error every 100 iterations. A ChainJob can ask for other starts and for MALA
(Fig. 3: 8 chains, App. F); The likelihood and the recorded errors use the observed steps of the config (sequential MNIST: the last step).
Initial leapfrog step 1e-3, adapted during burn-in, step jitter ±20%, float64.

Two options of every figure script change how chains run, not what they sample. --batch-chains runs the four chains
of a training set together on one device (samplers.run_hmc_chains: the same chains up to rounding, stored as if run
one by one; with --job, i then numbers training sets). --float32 samples in single precision, for GPUs that are slow
in double precision (the theory stays in float64); such chains store precision "float32" in their settings, and a
figure reads them like any other chain of its set.

Seeds: by default every α of a figure uses the same data seed and chain keys (common random numbers across α). Config(seed_per_α=True) draws an independent data set and independent chain keys at every α
(data seed + 1000 round(100 α), chain keys + 10^5 round(100 α)); its rows have their own keys, so both kinds of runs can live in the same tables.
"""
import argparse
import dataclasses
import functools
import gzip
import hashlib
import multiprocessing
import os
import pickle
import shutil
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

import rnnbayes
from rnnbayes import network, observables, samplers, store, tasks, theory
from rnnbayes.config import Config

JOBS = os.path.join(store.RESULTS, "jobs")
MERGED_JOBS = os.path.join(store.RESULTS, "jobs_merged")
MNIST_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "mnist.pkl.gz")
CHAIN_STARTS = ("map", "map", "prior", "prior")
STARTS = ("map", "prior")
SAMPLERS = ("hmc", "mala")
PRECISIONS = ("float64", "float32")
MALA_STARTS_FIG3 = CHAIN_STARTS + CHAIN_STARTS   # two batches of 4 chains, each 2 MAP + 2 prior starts (Fig. 3)
# MALA of Fig. 3: initial step 1e-5, adapted every 100 iterations toward acceptance 0.57
MALA_STEP_SIZE, MALA_ADAPT_EVERY, MALA_TARGET_ACCEPTANCE = 1e-5, 100, 0.57
AGREEMENT = 0.2            # chains of a set agree if (max - min) / mean of their test errors <= 0.2


def mnist_available() -> bool:
    """Whether data/mnist.pkl.gz exists (written by python data/get_mnist.py)."""
    return os.path.exists(MNIST_FILE)


def load_data(config: Config) -> tasks.Data:
    """tasks.make_data(config), reading the MNIST images (data/mnist.pkl.gz) for the task "mnist"."""
    if config.task != "mnist":
        return tasks.make_data(config)

    with gzip.open(MNIST_FILE) as file:
        train, _, test = pickle.load(file, encoding="latin1")       # (images, labels) for train, validation, test

    return tasks.make_data(config, mnist=(train[0], train[1], test[0], test[1]))


def mnist_training_images(config: Config) -> np.ndarray:
    """tasks.mnist_training_images from data/mnist.pkl.gz: (P, T, 98) raw pooled pixels, for drawing."""
    with gzip.open(MNIST_FILE) as file:
        train, _, _ = pickle.load(file, encoding="latin1")

    return tasks.mnist_training_images(config, train[0], train[1])


def cached_with_starts(table: str, config: Config, compute: Callable[[], dict], n_starts: int,
                       root: str = store.RESULTS) -> dict:
    """The newest row of `table` for config computed with at least n_starts optimizer starts, else compute(), saved.

    Like store.cached, but a row computed with fewer starts (field "n_starts"; rows without it count as one start)
    never serves a request for more: a single start can miss the global minimum that more starts would find.

    Args:
        table: table name.
        config: the settings.
        compute: () -> values; must store n_starts among the values.
        n_starts: the number of starts the caller asks for.
        root: directory of the tables.

    Returns:
        Values dict, as store.load returns it.
    """
    enough = [row for row in store.load(table, config, root) if int(row.get("n_starts", 1)) >= n_starts]
    if enough:
        return enough[-1]

    values = compute()
    if int(values.get("n_starts", 1)) < n_starts:
        raise ValueError(f"compute() must store n_starts >= {n_starts}, got {values.get('n_starts')}")

    store.save(table, config, values, root)
    return store.load(table, config, root)[-1]


def theory_point(config: Config, n_starts: int = 1, root: str = store.RESULTS) -> dict:
    """The saddle point and test errors of one training set (TheoryResult as a dict), cached in "theory".

    A row computed with fewer starts than n_starts is not used (`cached_with_starts`).
    """

    def compute() -> dict:
        result = theory.solve(config, load_data(config), n_starts=n_starts)
        return dict(result._asdict(), n_starts=n_starts)

    return cached_with_starts("theory", config, compute, n_starts, root)


@functools.lru_cache(maxsize=None)
def posterior_mean_theory(config: Config, θ: tuple[float, ...]) -> dict:
    """The theory's error of the posterior-mean prediction and its posterior variance at a stored θ (Fig. 11).

    ε_test = mean_error + variance (eq:eps): theory.prediction gives the mean and variance of the Gaussian-process
    prediction on the observed test outputs; mean_error = ε_test - mean(variance) (= mean((mean - y_test)^2)). Not for the task "pulse" of linear units, whose ε_test is the analytic average.

    Args:
        config: the settings of the stored row (the data are redrawn from it).
        θ: the saddle point as a tuple (θ = zeros: the infinite-width limit).

    Returns:
        dict(mean_error, variance, test_error), scalars.
    """
    if config.units == "lin" and config.task == "pulse":
        raise ValueError("the single-pulse test error of linear units is the analytic average over test pulses; "
                         "posterior_mean_theory is for test batches")

    _, variance, test_error = theory.prediction(config, load_data(config), jnp.array(θ))
    variance = float(jnp.mean(variance))
    return dict(mean_error=float(test_error) - variance, variance=variance, test_error=float(test_error))


# finite-width theory spectra (Figs. 4, 5b, 7b, 12c; App. B.2, F): 80 networks, one every 25 MALA iterations of θ after
# 500 of burn-in
FINITE_WIDTH = dict(n_keep=80, thin=25, burn_in=500, seed=0)


def finite_width_spectrum(config: Config, n_starts: int = 1, root: str = store.RESULTS,
                          gaussian_equivalence: bool = False, sampler_seed: int = FINITE_WIDTH["seed"]) -> dict:
    """Eigenvalues of J/sqrt(N) of FINITE_WIDTH["n_keep"] linear networks of the finite-width theory, cached in the
    table "finite_width" (one row per config and settings; ~1-20 min per training set on the CPU, more at long T).

    θ is sampled from the exact finite-N posterior (observables.finite_width_θ, MALA from the mode of E, found from the
    saddle point of `theory_point`), and one network is drawn given each kept θ (observables.finite_width_spectra).

    Args:
        config: linear units (nonlinear units with gaussian_equivalence: Fig. 7b).
        n_starts: starts of the saddle point used as the start of the search for the mode.
        root: directory of the tables.
        gaussian_equivalence: for nonlinear units, sample θ with the Ψ of the Gaussian equivalence (observables.finite_width_θ).
        sampler_seed: seed of the keys of the θ chain and of the networks (Fig. 5b: one per α).

    Returns:
        Values dict: λ_J (n_keep, N) complex, θ (n_keep, T(T+1)/2), mode, saddle (θ*), acceptance, step_size, settings.
    """
    stored = stored_finite_width(config, root, sampler_seed)
    if stored is not None:
        return stored

    settings = dict(FINITE_WIDTH, seed=sampler_seed)
    saddle = np.asarray(theory_point(config, n_starts, root)["θ"])
    key_chain, key_networks = jax.random.split(jax.random.PRNGKey(sampler_seed))
    sample = observables.finite_width_θ(config, load_data(config), key_chain, saddle, FINITE_WIDTH["n_keep"],
                                        FINITE_WIDTH["thin"], FINITE_WIDTH["burn_in"], gaussian_equivalence)
    λ_J = observables.finite_width_spectra(sample.θ, key_networks, config.N, config.T)
    values = dict(settings=settings, λ_J=λ_J, θ=sample.θ, mode=sample.mode, saddle=saddle,
                  acceptance=sample.acceptance, step_size=sample.step_size)
    store.save("finite_width", config, values, root)
    return store.load("finite_width", config, root)[-1]


def stored_finite_width(config: Config, root: str = store.RESULTS,
                        sampler_seed: int = FINITE_WIDTH["seed"]) -> dict | None:
    """The stored finite-width theory spectrum of config with the settings FINITE_WIDTH and the sampler seed, or None
    (nothing is run)."""
    settings = dict(FINITE_WIDTH, seed=sampler_seed)
    rows = [row for row in store.load("finite_width", config, root) if row["settings"] == settings]
    return rows[-1] if rows else None


class ChainJob(NamedTuple):
    """One chain: chain c of training set config, n_steps iterations, and what to record besides the test error.

    sampler: "hmc" (every figure of the paper but Fig. 3) or "mala" (Fig. 3); start: "map" or "prior", None for the shared
    CHAIN_STARTS[c]; record_every: iterations between records (HMC: 100); precision: "float64" (the paper) or
    "float32" (--float32, HMC only).
    with_spectrum: the eigenvalues of J/sqrt(N) at every record; with_gains: the measured gains on the test sequences
    at every record (observables.measured_gains); record_outputs: indices of test sequences whose outputs are recorded
    at every record; with_kernel: the kernel Q = w w^T / N of the network at every record (observables.network_kernel,
    V of shape (N,)); probe: (m, T, N0) inputs outside the data set whose outputs are recorded at every record as
    "probe_outputs" (m, T); keep_final: the last network, in its own table "hmc_final" (a few MB per chain, kept out
    of "hmc_chain", which every figure reads); with_mean_output: the outputs on every test sequence averaged over the
    records of the chain, stored as its deviation from the target on the observed steps, "mean_output_deviation", and
    the squared error of this posterior-mean prediction, "mean_output_error" (Fig. 11, App. D; a mean over the
    records after burn-in, 80 per chain at 12000 iterations).
    """

    config: Config
    c: int
    n_steps: int = 12000
    with_spectrum: bool = False
    with_gains: bool = False
    record_outputs: tuple = ()
    with_kernel: bool = False
    probe: np.ndarray | None = None
    keep_final: bool = False
    with_mean_output: bool = False
    sampler: str = "hmc"
    start: str | None = None
    record_every: int = 100
    precision: str = "float64"


def hmc_settings(job: ChainJob) -> dict:
    """The sampler settings of a chain, stored with it and used to find it again.

    HMC: length, leapfrog steps, burn-in, record spacing, initial step size, chain index and start (and the precision
    when it is float32). MALA: sampler "mala", its step-size adaptation (MALA_*), no leapfrog steps.
    """
    start = _start(job)
    if job.precision not in PRECISIONS or (job.precision != "float64" and job.sampler != "hmc"):
        raise ValueError(f"precision must be one of {PRECISIONS} (float32 for HMC only), got {job.precision!r}")

    if job.sampler == "hmc":
        settings = dict(n_steps=job.n_steps, n_leapfrog=20, burn_in=job.n_steps // 3, record_every=job.record_every,
                        step_size=1e-3, chain=job.c, start=start)
        return settings if job.precision == "float64" else dict(settings, precision=job.precision)

    return dict(sampler="mala", n_steps=job.n_steps, burn_in=job.n_steps // 3, record_every=job.record_every,
                step_size=MALA_STEP_SIZE, adapt_every=MALA_ADAPT_EVERY, target_acceptance=MALA_TARGET_ACCEPTANCE,
                chain=job.c, start=start)


def _start(job: ChainJob) -> str:
    """The start of a chain, "map" or "prior": job.start, or the shared CHAIN_STARTS[c]; checks sampler and start."""
    if job.sampler not in SAMPLERS:
        raise ValueError(f"sampler must be one of {SAMPLERS}, got {job.sampler!r}")

    start = CHAIN_STARTS[job.c] if job.start is None else job.start
    if start not in STARTS:
        raise ValueError(f"start must be one of {STARTS} (or None for CHAIN_STARTS[c]), got {start!r}")

    return start


def hmc_records(job: ChainJob) -> dict:
    """What a chain records besides the test error and the first training outputs, stored with it as "records".

    probe is a hash of the probe inputs (`probe_hash`), so outputs on one probe are never read as outputs on another.
    """
    return dict(λ_J=job.with_spectrum, gains=job.with_gains, outputs=[int(i) for i in job.record_outputs],
                Q=job.with_kernel, probe=probe_hash(job.probe), mean_output=job.with_mean_output)


def probe_hash(probe: np.ndarray | None) -> str | None:
    """A 12-character hash of the probe inputs (shape and float64 values); None without a probe."""
    if probe is None:
        return None

    array = np.ascontiguousarray(probe, dtype=np.float64)
    return hashlib.sha1(str(array.shape).encode() + array.tobytes()).hexdigest()[:12]


def satisfies(row: dict, job: ChainJob) -> bool:
    """Whether a stored chain is the chain `job` asks for: the same sampler settings, and every record the job needs.

    A row may record more than the job needs (a Fig. 4 chain with spectra serves a Fig. 2 request without them), never
    less. Rows stored without "records" count as recording only what their fields show (no outputs, no probe).
    """
    if _without_precision(row["settings"]) != _without_precision(hmc_settings(job)):    # same law in either precision
        return False

    stored, needed = row.get("records", {}), hmc_records(job)
    fields = all(name in row for name in ("λ_J", "gains", "Q") if needed[name])
    fields = fields and (not needed["mean_output"] or "mean_output_deviation" in row)
    outputs = not needed["outputs"] or stored.get("outputs") == needed["outputs"]
    probe = needed["probe"] is None or stored.get("probe") == needed["probe"]
    return fields and outputs and probe


def chain_seed(job: ChainJob) -> int:
    """Seed of the keys of chain c: 1000 c + seed, plus 10^5 round(100 α) with config.seed_per_α (distinct chain seeds at
    every α; Config.chain_seed_offset)."""
    return 1000 * job.c + job.config.seed + job.config.chain_seed_offset


def hmc_chain(job: ChainJob, root: str = store.RESULTS) -> dict:
    """One chain of the full network (J, U, V) on one training set, HMC (or MALA if job.sampler = "mala"), cached in
    the table "hmc_chain" of root (both samplers: rows differ in their settings).

    Chain c starts from prior draw c (key `chain_seed(job)`), moved by Adam to the MAP start if its start is "map".
    Records the test error and the outputs on the first training sequence (Fig. 2), and the spectra, gains, outputs,
    kernels, outputs on probe inputs and last network as the job asks (ChainJob).
    """
    settings = hmc_settings(job)
    stored = [row for row in store.load("hmc_chain", job.config, root) if satisfies(row, job)]
    if stored and (not job.keep_final or final_weights(job, root) is not None):
        return stored[0]

    data, energy_and_gradient, record = _chain_problem(job)
    x0, key_chain = _chain_start(job, energy_and_gradient)
    chain = _run_sampler(energy_and_gradient, x0, key_chain, record, settings)
    return _save_chain(job, chain, data, root)


def hmc_chains(jobs: list[ChainJob], root: str = store.RESULTS) -> list[dict]:
    """The HMC chains of one training set (jobs that differ only in c and start), run together on one device.

    Each chain is the chain hmc_chain(job) runs (same start, key and settings; samplers.run_hmc_chains), up to
    rounding, and is stored in the same way; chains already stored are loaded, not run again.
    """
    if any(job.sampler != "hmc" or job.probe is not None for job in jobs) or len(
            {job._replace(c=0, start=None) for job in jobs}) > 1:
        raise ValueError("hmc_chains runs HMC chains of one training set that differ only in c and start (no probe)")

    missing = [job for job in jobs if not _stored(job, root)]
    if missing:
        data, energy_and_gradient, record = _chain_problem(missing[0])
        starts = [_chain_start(job, energy_and_gradient) for job in missing]
        settings = hmc_settings(missing[0])
        common = {name: settings[name] for name in ("n_steps", "burn_in", "record_every", "step_size", "n_leapfrog")}
        chains = samplers.run_hmc_chains(energy_and_gradient, [x0 for x0, _ in starts], [key for _, key in starts],
                                         record=record, **common)
        for job, chain in zip(missing, chains):
            _save_chain(job, chain, data, root)

    return [hmc_chain(job, root) for job in jobs]                      # all stored now: loads them


def _stored(job: ChainJob, root: str) -> bool:
    """Whether the chain `job` is stored (with its last network, if the job keeps it)."""
    stored = any(satisfies(row, job) for row in store.load("hmc_chain", job.config, root))
    return stored and (not job.keep_final or final_weights(job, root) is not None)


def _without_precision(settings: dict) -> dict:
    return {name: value for name, value in settings.items() if name != "precision"}


def _chain_problem(job: ChainJob) -> tuple[tasks.Data, Callable, Callable]:
    """The data (in the job's precision), the jitted energy and gradient on them, and the record function of a chain.

    Records: the test error and the outputs on the first training sequence (Fig. 2), and the spectra, gains, outputs,
    kernels, outputs on probe inputs and outputs on every test sequence as the job asks (ChainJob).
    """
    config, data = job.config, _in_precision(load_data(job.config), job.precision)
    energy_and_gradient = jax.jit(lambda w: network.energy_and_gradient(w, data.ξ, data.y, config))

    def record(w: network.Weights) -> dict:
        values = {"test_error": observables.error(w, data.ξ_test, data.y_test, config),
                  "first_training_outputs": network.outputs(w, data.ξ[:1], config)[0]}
        if job.with_spectrum:
            values["λ_J"] = observables.spectrum(w.J)

        if job.with_gains:
            values["gains"] = observables.measured_gains(w, data.ξ_test, config)

        if job.record_outputs:
            values["outputs"] = network.outputs(w, data.ξ_test[np.array(job.record_outputs)], config)

        if job.with_kernel:
            values["Q"] = observables.network_kernel(w, config)

        if job.probe is not None:
            values["probe_outputs"] = network.outputs(w, job.probe, config)

        if job.with_mean_output:
            values["test_outputs"] = network.outputs(w, data.ξ_test, config)

        return values

    return data, energy_and_gradient, record


def _chain_start(job: ChainJob, energy_and_gradient: Callable) -> tuple[network.Weights, jax.Array]:
    """The start of chain c, prior draw c (moved by Adam to the MAP start if its start is "map"), and its key."""
    key_start, key_chain = jax.random.split(jax.random.PRNGKey(chain_seed(job)))
    x0 = network.prior_weights(key_start, job.config.N, job.config.input_dimension)
    x0 = jax.tree.map(lambda leaf: leaf.astype(job.precision), x0)
    if _start(job) == "map":
        x0 = samplers.map_start(energy_and_gradient, x0)

    return x0, key_chain


def _in_precision(data: tasks.Data, precision: str) -> tasks.Data:
    """The data with its input and target arrays in the given float precision (float64: unchanged)."""
    if precision == "float64":
        return data

    cast = lambda array: None if array is None else np.asarray(array, dtype=precision)
    return dataclasses.replace(data, ξ=cast(data.ξ), y=cast(data.y), ξ_test=cast(data.ξ_test), y_test=cast(data.y_test))


def _save_chain(job: ChainJob, chain: samplers.Chain, data: tasks.Data, root: str) -> dict:
    """Store a finished chain in the table "hmc_chain" (and its last network in "hmc_final" if the job keeps it)."""
    settings, config = hmc_settings(job), job.config
    records = jax.tree.map(lambda leaf: np.asarray(leaf, dtype=np.float64) if np.isrealobj(leaf) else leaf,
                           dict(chain.records))
    if job.with_mean_output:
        mean = posterior_mean_prediction(records.pop("test_outputs"), data.y_test, config)
        records["mean_output_error"] = mean["mean_output_error"]
        records["mean_output_deviation"] = mean["mean_output_deviation"]   # for the cross-chain estimate of Fig. 11

    values = dict(settings=settings, records=hmc_records(job), acceptance=chain.acceptance, step_size=chain.step_size,
                  platform=rnnbayes.PLATFORM, **records)          # where it ran: provenance, not part of its identity
    store.save("hmc_chain", config, values, root)
    if job.keep_final:
        store.save("hmc_final", config, dict(settings=settings, **chain.final._asdict()), root)

    return values


def posterior_mean_prediction(test_outputs: np.ndarray, y_test: np.ndarray, config: Config) -> dict:
    """The posterior-mean prediction of a chain and its error (Fig. 11, App. D).

    mean_test_outputs = mean over records of y(t) on each test sequence; mean_output_deviation = mean_test_outputs - y*
    on the observed steps; mean_output_error = mean over test sequences and observed steps of its square. The test
    error ε_test (eq:eps) is this error plus the variance of the outputs over the records.

    Notes:
        The error of one chain's mean output is biased upward by the posterior variance over the effective number of
        records; Fig. 11 uses cross_chain_mean_error on the deviations of independent chains instead.

    Args:
        test_outputs: (n_records, P_test, T) outputs on the test sequences at each record.
        y_test: (P_test, T) noise-free test targets.
        config: uses observed_steps.

    Returns:
        dict(mean_test_outputs (P_test, T), mean_output_deviation (P_test, n_observed), mean_output_error scalar).
    """
    mean = np.mean(test_outputs, axis=0)
    deviation = (mean - np.asarray(y_test))[:, config.observed_steps]
    return dict(mean_test_outputs=mean, mean_output_deviation=deviation, mean_output_error=float(np.mean(deviation ** 2)))


def cross_chain_mean_error(deviations: list[np.ndarray]) -> float:
    """Unbiased estimate of the error of the posterior-mean prediction from independent chains (Fig. 11).

    ε_mean = mean over pairs of chains A != B of mean_entries (ȳ_A - y*)(ȳ_B - y*)
           = mean_entries [(Σ_A d_A)^2 - Σ_A d_A^2] / (C (C - 1)),   d_A = ȳ_A - y*.
    The chains are independent, so E[d_A d_B] = (E ȳ - y*)^2: the posterior variance that biases the error of one
    chain's mean output, (E ȳ - y*)^2 + Var/n_eff, cancels.

    Args:
        deviations: C >= 2 arrays (P_test, n_observed), the mean_output_deviation of each chain of one training set.

    Returns:
        Scalar estimate (it can be slightly negative when the error is small against the noise).
    """
    if len(deviations) < 2:
        raise ValueError(f"the cross-chain estimate needs at least two chains, got {len(deviations)}")

    d = np.stack(deviations)
    C = len(d)
    return float(np.mean(d.sum(axis=0) ** 2 - (d ** 2).sum(axis=0)) / (C * (C - 1)))


def _run_sampler(energy_and_gradient: Callable, x0: network.Weights, key: jax.Array, record: Callable,
                 settings: dict) -> samplers.Chain:
    """samplers.run_hmc, or samplers.run_mala for settings with sampler "mala", with the settings of hmc_settings."""
    common = {name: settings[name] for name in ("n_steps", "burn_in", "record_every", "step_size")}
    if settings.get("sampler", "hmc") == "mala":
        return samplers.run_mala(energy_and_gradient, x0, key, record=record, adapt_every=settings["adapt_every"],
                                 target_acceptance=settings["target_acceptance"], **common)

    return samplers.run_hmc(energy_and_gradient, x0, key, record=record, n_leapfrog=settings["n_leapfrog"], **common)


def final_weights(job: ChainJob, root: str = store.RESULTS) -> network.Weights | None:
    """The last sampled network (J, U, V) of the chain `job`, if it was run with keep_final; None otherwise."""
    settings = hmc_settings(job)
    stored = [row for row in store.load("hmc_final", job.config, root) if row["settings"] == settings]
    if not stored:
        return None

    return network.Weights(*(stored[0][name] for name in network.Weights._fields))


def stored_chains(config: Config, n_steps: int = 12000, root: str = store.RESULTS, **needed) -> list[dict]:
    """The chains of one training set already stored, in chain order (without running any).

    Args:
        config: the training set.
        n_steps: iterations per chain.
        root: directory of the tables.
        needed: the records the caller reads, as ChainJob fields (with_spectrum=True, probe=..., ...); only chains
            that recorded them are returned (`satisfies`).
    """
    return stored_job_chains([ChainJob(config, c, n_steps, **needed) for c in range(len(CHAIN_STARTS))], root)


def stored_job_chains(jobs: list[ChainJob], root: str = store.RESULTS) -> list[dict]:
    """The stored chain of each job that has one, in job order (without running any).

    For chains other than the shared 4 HMC chains of a set (other starts, MALA, more chains): pass the jobs the
    figure runs, and compare the length of the result with len(jobs) to see whether all are there.
    """
    chains = []
    for job in jobs:
        chains += [row for row in store.load("hmc_chain", job.config, root) if satisfies(row, job)][:1]

    return chains


class SimulatedPoint(NamedTuple):
    """The simulations at one α: mean ± s.e. over sets, the range over all chains, and whether chains agree."""

    α: float
    mean: float
    error: float
    low: float
    high: float
    agree: bool


def simulated_point(α: float, configs: list[Config], n_steps: int = 12000, field: str = "test_error",
                    **needed) -> SimulatedPoint | None:
    """The point at α from the stored chains of the training sets `configs`; None unless all chains exist.

    field: "test_error" (the mean over records of the error of each sampled network, eq:eps, averaged over the
    chains of a set) or "mean_output_error" (the error of the posterior-mean prediction, Fig. 11, from the chains
    of a set by cross_chain_mean_error; needs with_mean_output=True in `needed`). needed: the records the chains must
    have (as in `stored_chains`). The agreement of the chains (low, high, agree) is judged on test_error either way.
    """
    if field not in ("test_error", "mean_output_error"):
        raise ValueError(f"field must be 'test_error' or 'mean_output_error', got {field!r}")

    rows = [stored_chains(config, n_steps, **needed) for config in configs]
    if any(len(chains) < len(CHAIN_STARTS) for chains in rows):
        return None

    per_set = [[np.mean(row["test_error"]) for row in chains] for chains in rows]
    if field == "test_error":
        set_means = np.array([np.mean(chains) for chains in per_set])
    else:
        set_means = np.array([cross_chain_mean_error([row["mean_output_deviation"] for row in chains]) for chains in rows])

    every_chain = np.concatenate(per_set)
    agree = all((max(chains) - min(chains)) / np.mean(chains) <= AGREEMENT for chains in per_set)
    return SimulatedPoint(α, set_means.mean(), set_means.std(ddof=1) / np.sqrt(len(configs)),
                          every_chain.min(), every_chain.max(), agree)


def run_parallel(function: Callable, jobs: list, workers: int) -> None:
    """function(job) for every job, in `workers` processes (spawned: JAX does not survive a fork)."""
    if workers == 1:
        for job in jobs:
            function(job)

        return

    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for _ in pool.imap_unordered(function, jobs):
            pass


def add_job_options(parser: argparse.ArgumentParser) -> None:
    """--job i (run HMC chain i of the figure alone, for one task of a cluster job array) and --list-jobs."""
    parser.add_argument("--job", type=int, help="run only HMC chain JOB (0-based, see --list-jobs) into its own "
                                                "directory under results/jobs/, then stop")
    parser.add_argument("--list-jobs", action="store_true", help="print the numbered HMC chains of the figure and stop")
    parser.add_argument("--batch-chains", action="store_true", help="run the HMC chains of each training set together "
                        "on one device (then --job and --list-jobs number training sets); same chains, stored as usual")
    parser.add_argument("--float32", action="store_true", help="sample the HMC chains in single precision (GPUs); the "
                        "theory stays in float64")


def run_job_option(arguments: argparse.Namespace, jobs: list[ChainJob], figure: str) -> bool:
    """Do what --list-jobs or --job asks; True if one of them was given (the script then stops).

    The numbered units are the chains, or with --batch-chains the training sets (`sampling_units`), so give the same
    options to --list-jobs and --job. --job i skips a unit already in the main tables, else runs it with results in
    JOBS/<figure>_<i>/.
    """
    units = sampling_units(jobs, arguments)
    if arguments.list_jobs:
        for i, unit in enumerate(units):
            job = unit[0]
            print(f"{i:4d}  key {job.config.key()}  chains {[job.c for job in unit]}  {job.n_steps} iterations  "
                  f"{job.precision}  {job.config}")

        print(f"{len(units)} jobs (array indices 0-{len(units) - 1})")
        return True

    if arguments.job is None:
        return False

    if not 0 <= arguments.job < len(units):
        raise ValueError(f"--job must be in 0..{len(units) - 1}, got {arguments.job}")

    unit = units[arguments.job]
    if all(_stored(job, store.RESULTS) for job in unit):
        print(f"job {arguments.job}: already in {store.RESULTS}, skipped")
        return True

    run_unit(unit, root=os.path.join(JOBS, f"{figure}_{arguments.job:04d}"))
    print(f"job {arguments.job}: done")
    return True


def sample(jobs: list[ChainJob], arguments: argparse.Namespace) -> None:
    """Run the missing chains of a figure (--sample), with the options --batch-chains, --float32 and --workers."""
    run_parallel(run_unit, sampling_units(jobs, arguments), arguments.workers)


def sampling_units(jobs: list[ChainJob], arguments: argparse.Namespace) -> list[list[ChainJob]]:
    """The chains as they are run: each alone, or with --batch-chains the HMC chains of one training set together
    (MALA chains and chains with probe inputs stay alone); with --float32 the HMC chains in single precision.
    On a platform without float64 (rnnbayes.DOUBLE_PRECISION False: Apple GPUs) every chain must be float32."""
    if getattr(arguments, "float32", False):
        jobs = [job._replace(precision="float32") if job.sampler == "hmc" else job for job in jobs]

    double = [job for job in jobs if job.precision == "float64"]
    if double and not rnnbayes.DOUBLE_PRECISION:
        raise RuntimeError(f"the platform {rnnbayes.PLATFORM!r} has no float64: sample with --float32 (HMC only; "
                           f"{sum(job.sampler == 'mala' for job in double)} of these chains are MALA, which needs float64)")

    if not getattr(arguments, "batch_chains", False):
        return [[job] for job in jobs]

    units: dict = {}
    for i, job in enumerate(jobs):
        together = job.sampler == "hmc" and job.probe is None
        units.setdefault(job._replace(c=0, start=None) if together else i, []).append(job)

    return list(units.values())


def run_unit(unit: list[ChainJob], root: str = store.RESULTS) -> None:
    """Run (or load) the chains of one unit of `sampling_units`: hmc_chain for one chain, hmc_chains for several."""
    if len(unit) == 1:
        hmc_chain(unit[0], root)
    else:
        hmc_chains(unit, root)


def merge_jobs() -> None:
    """Merge the tables of every directory in JOBS into the main tables, then move the directory to MERGED_JOBS."""
    if not os.path.isdir(JOBS):
        print(f"nothing to merge: {JOBS} does not exist")
        return

    os.makedirs(MERGED_JOBS, exist_ok=True)
    for name in sorted(os.listdir(JOBS)):
        source = os.path.join(JOBS, name)
        if os.path.isdir(source):
            print(f"{name}: {store.merge(source, store.RESULTS)} rows")
            shutil.move(source, os.path.join(MERGED_JOBS, name))
