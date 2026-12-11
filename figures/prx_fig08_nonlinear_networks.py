"""PRX Fig. 8 (fig:gep, gep_dense_b100.pdf): generalization error of trained nonlinear networks against α, β = 100.

Theory on the training sets (solid, band: s.e. over sets; nonlinear units through the fixed-data Gaussian equivalence "sur"),
infinite-width limit (dashed), trained networks (filled circles: mean over the two training sets, bars: s.e. over
sets; where the four chains of a set differ by more than 20% of their mean, the bar spans all chains). α <= 2.
    (a), (b) erf (blue) and rectified (red) units, N = 100, T = 4, g = 0.9, damped cosine teacher
        c_k = 0.85^k cos(πk/2) (PRX Table I); single pulse, inputs at every step
    (c) sequential MNIST (N0 = 98, label ±1 as target at the last step only, PRX App. D.1), linear (orange) and erf
        (blue) units, g = 0.9
The cosine teachers are used as drawn (PRX App. F; Config.teacher_norm = "drawn":
|u⋆|^2/N0 = 1.27 at N0 = 100); sequential MNIST has labels, no teacher.

Runs (M3 Ultra, CPU, idle machine): theory ~5 min with 8 workers; sampling only with --sample, 192 chains (+96 for
MNIST) of 12000 iterations (ReLU 24000), several tens of CPU-hours. Every chain also stores its posterior-mean
prediction on the test sequences, for Fig. 11 (prx_fig11_posterior_mean.py). JAX jobs that share the CPU slow down ~200x:
keep --workers 1 when other jobs run.
Panel (c) needs data/mnist.pkl.gz (data/get_mnist.sh, SHA-256 checked); without it the panel says so.

Run from the repository root:
    JAX_PLATFORMS=cpu python -m figures.prx_fig08_nonlinear_networks [--sample] [--workers 1]
Output: output/gep_dense_b100.pdf.
"""
import argparse
from typing import NamedTuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is chosen)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from rnnbayes.config import Config  # noqa: E402
from figures import runs  # noqa: E402
from figures import style  # noqa: E402

β = 100.0
α_MAX = 2.0                  # largest α drawn
α_TICKS = (0.25, 0.5, 1, 2)


class Curve(NamedTuple):
    """One learning curve: units and task, the network, the α values and how it is drawn."""

    units: str
    task: str
    color: str
    N: int = 100
    T: int = 4
    g: float = 0.9
    theory_loads: tuple = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    simulation_loads: tuple = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
    n_starts: int = 1
    n_steps: int = 12000


MNIST = dict(simulation_loads=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0))
PANELS = [
    ("(a) single pulse", [Curve("erf", "pulse", "C0"), Curve("relu", "pulse", "C3", n_steps=24000)]),
    ("(b) inputs at every step", [Curve("erf", "seq", "C0"), Curve("relu", "seq", "C3", n_steps=24000)]),
    ("(c) sequential MNIST", [Curve("lin", "mnist", "C1", **MNIST), Curve("erf", "mnist", "C0", **MNIST)]),
]
CURVES = [curve for _, curves in PANELS for curve in curves]
SETS = range(2)


def config(curve: Curve, α: float, seed: int) -> Config:
    """The settings of one (curve, α, training set); P = round(α N), 200 test sequences; cosine teacher as drawn and
    damped (PRX Table I), MNIST observed at the last step only (App. D.1)."""
    mnist = curve.task == "mnist"
    return Config(N=curve.N, N0=98 if mnist else None, P=int(round(α * curve.N)), T=curve.T, g=curve.g, β=β,
                  units=curve.units, task=curve.task, teacher_norm="unit" if mnist else "drawn",
                  observed="last" if mnist else "all", seed=seed)


def available(curve: Curve) -> bool:
    """Whether the data of a curve can be built (MNIST needs its file)."""
    return curve.task != "mnist" or runs.mnist_available()


def theory_point(job: tuple[Curve, float, int]) -> dict:
    """The theory of one (curve, α, set), cached."""
    curve, α, seed = job
    return runs.theory_point(config(curve, α, seed), n_starts=curve.n_starts)


def theory_jobs() -> list[tuple[Curve, float, int]]:
    """Every theory point of the available curves, the costly ones first."""
    jobs = [(curve, α, seed) for curve in CURVES if available(curve) for α in curve.theory_loads for seed in SETS]
    return sorted(jobs, key=lambda job: -job[0].T * job[0].N * job[1])


def chain_jobs() -> list[runs.ChainJob]:
    """Every HMC chain of the available curves, largest runs first; each also records its posterior-mean prediction
    on the test sequences (PRX Fig. 11, prx_fig11_posterior_mean.py)."""
    jobs = [runs.ChainJob(config(curve, α, seed), c, curve.n_steps, with_mean_output=True)
            for curve in CURVES if available(curve)
            for α in curve.simulation_loads for seed in SETS for c in range(len(runs.CHAIN_STARTS))]
    return sorted(jobs, key=lambda job: -job.config.P * job.config.T * job.n_steps)


def theory_values(curve: Curve, α: float, seed: int, mean: bool) -> tuple[float, float]:
    """(theory, infinite-width limit) at one (curve, α, set): the test error ε_test (PRX eq:eps), or with mean the
    error of the posterior-mean prediction (PRX Fig. 11; runs.posterior_mean_theory at θ* and at θ = 0)."""
    row = theory_point((curve, α, seed))
    if not mean:
        return row["test_error"], row["test_error_lazy"]

    task_config, θ = config(curve, α, seed), tuple(np.asarray(row["θ"]).tolist())
    return (runs.posterior_mean_theory(task_config, θ)["mean_error"],
            runs.posterior_mean_theory(task_config, (0.0,) * len(θ))["mean_error"])


def draw_curve(axis, curve: Curve, mean: bool = False) -> None:
    """Theory (mean over sets; band: s.e., Fig. 8 only), infinite-width limit (dashed), simulated points, for α <= α_MAX.

    mean = False: ε_test (Fig. 8); bars: s.e. over sets, or the range over all chains where the chains of a set
    disagree. mean = True: the error of the posterior-mean prediction (Fig. 11; trained networks: the cross-chain
    estimate of each set, runs.cross_chain_mean_error, bars: s.e. over sets).
    """
    loads = np.array([α for α in curve.theory_loads if α <= α_MAX])
    values = np.array([[theory_values(curve, α, seed, mean) for seed in SETS] for α in loads])  # (α, set, 2)
    theory, lazy = values.mean(axis=1).T
    axis.plot(loads, theory, "-", color=curve.color, lw=1.2)
    if not mean:
        error = values[:, :, 0].std(axis=1, ddof=1) / np.sqrt(len(SETS))
        axis.fill_between(loads, theory - error, theory + error, color=curve.color, alpha=0.15, lw=0)

    axis.plot(loads, lazy, "--", color=curve.color, lw=0.9, alpha=0.85, dashes=(4, 2))
    field = "mean_output_error" if mean else "test_error"
    needed = dict(with_mean_output=True)     # Figs. 8 and 11 read the same stored chains
    for α in (α for α in curve.simulation_loads if α <= α_MAX):
        point = runs.simulated_point(α, [config(curve, α, seed) for seed in SETS], curve.n_steps, field, **needed)
        if point is None:
            continue

        bar = point.error if (point.agree or mean) else [[point.mean - point.low], [point.high - point.mean]]
        axis.errorbar(α, point.mean, yerr=bar, fmt="o", color=curve.color, ms=3.5, mew=1, elinewidth=0.8)


def color_legend(axis, items: list[tuple[str, str]]) -> None:
    """Which color is which units."""
    axis.legend([Line2D([], [], color=color, lw=1.4) for color, _ in items], [label for _, label in items],
                loc="lower left", fontsize=6.3, frameon=False, handlelength=1.4)


def readable_log_ticks(axis) -> None:
    """Plain-number y ticks 1, 2, 5 x 10^k inside the panel's range (1, 2, 3, 5 if fewer than three); minor ticks unlabelled."""
    low, high = axis.get_ylim()
    decades = 10.0 ** np.arange(np.floor(np.log10(low)), np.ceil(np.log10(high)) + 1)
    ticks = [v for v in np.outer(decades, [1, 2, 5]).ravel() if low <= v <= high]
    if len(ticks) < 3:
        ticks = [v for v in np.outer(decades, [1, 2, 3, 5]).ravel() if low <= v <= high]
    axis.set_yticks(ticks, [f"{v:g}" for v in ticks])
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.set_ylim(low, high)


def report_missing_chains() -> None:
    """Print how many HMC chains of the figure are not stored (their points are not drawn; run with --sample)."""
    jobs = chain_jobs()
    missing = len(jobs) - len(runs.stored_job_chains(jobs))
    if missing:
        print(f"  missing: {missing} of {len(jobs)} HMC chains; their points are not drawn (run with --sample)")


FILENAME = "gep_dense_b100.pdf"
LEGEND = ["theory", "infinite-width limit", "trained networks"]


def plot(mean: bool = False, filename: str = FILENAME, legend: list[str] = LEGEND) -> None:
    """One row of three panels: ε_test (Fig. 8), or with mean the error of the posterior-mean prediction (Fig. 11)."""
    style.use_paper_style()
    figure, axes = plt.subplots(1, len(PANELS), figsize=(7.0, 2.5))
    for axis, (title, curves) in zip(axes, PANELS):
        for curve in curves:
            if available(curve):
                draw_curve(axis, curve, mean)
            else:
                axis.text(0.5, 0.5, "needs\ndata/mnist.pkl.gz", transform=axis.transAxes, ha="center", fontsize=6.5,
                          color="0.4")

        axis.set_title(title, fontsize=8, loc="left")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xticks(α_TICKS, [f"{α:g}" for α in α_TICKS])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel(r"$\alpha$", labelpad=1)
        axis.tick_params(labelsize=7)

    color_legend(axes[0], [("C0", "erf"), ("C3", "rectified")])
    color_legend(axes[2], [("C1", "linear"), ("C0", "erf")])
    for axis in axes:  # each panel has its own range: its own label and readable ticks
        readable_log_ticks(axis)
        axis.set_ylabel("posterior-mean error" if mean else r"$\varepsilon_{\rm test}$", labelpad=1)
    handles = [Line2D([], [], color="0.25", lw=1.2), Line2D([], [], color="0.25", lw=0.9, ls="--", dashes=(4, 2)),
               Line2D([], [], color="0.25", marker="o", ls="none", ms=3.5)]
    figure.legend(handles, legend, loc="upper center", ncol=3, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, 1.0),
                  columnspacing=1.4)
    figure.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.4)
    figure.savefig(style.output_path(filename))
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", action="store_true", help="run the missing HMC chains")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (JAX: keep 1 on a shared CPU)")
    runs.add_job_options(parser)
    arguments = parser.parse_args()
    if runs.run_job_option(arguments, chain_jobs(), "fig08"):
        raise SystemExit

    runs.run_parallel(theory_point, theory_jobs(), arguments.workers)
    if arguments.sample:
        runs.sample(chain_jobs(), arguments)

    plot()
    print(f"saved {style.output_path(FILENAME)}")
    report_missing_chains()
