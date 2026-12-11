"""PRX Fig. 4 (fig:tasks, tasks_b500.pdf): what trained linear networks learn.

Four columns: the single pulse (damped oscillation 0.85^k cos(π k/2)), sequential MNIST (linear units, label at the
last step, β = 100), delayed recall (g = 0.5) and leaky integration at g = 0.4 and 0.9 (pole outside and inside the
bulk). Every column but MNIST at β = 500.
    top     eigenvalues of J/sqrt(N): trained networks (dots, larger outside the display edge 1 + 2.1/sqrt(N)), the
            finite-width theory at the same width (80 networks drawn from the exact finite-N law of the kernel,
            PRX App. B.2; runs.finite_width_spectrum), summarized as in App. B.2: black rings where the same isolated
            outlier appears in these networks, contours around the spread groups (observables.outlier_groups);
            teacher poles (crosses), unit disc (grey) and the stability boundary |a + g̃ λ_J| = 1 of one mode
            (dotted, one per gain); single pulse at α = 2 on its own training set with the teacher as drawn
            (PULSE_SPECTRUM), MNIST at α = 3 and the other tasks at α = 4, training set 0; a note where neither the
            theory nor the trained networks have an outlier (MNIST)
    bottom  generalization error against α: theory (solid, mean ± s.e. over training sets), infinite-width limit
            (dashed, θ = 0), trained networks (filled symbols, mean ± s.e. over sets; a cross with the range over
            chains where the chains of a set disagree by more than 20%)

Settings (PRX App. B.4, Table I; App. D.1 for MNIST; App. F):
    pulse  N = N0 = 200, T = 4, g = 0.9, filter 0.85^k cos(π k/2), 300 test sequences (for the trained networks; the
           theory's test error is the analytic average over test pulses, PRX App. B.3, eq:lin-eps); theory on 24 sets,
           simulations on 3 (sets 0-2 of the theory); an independent training set and independent chain keys at
           every α (Config.seed_per_α); teacher |u⋆|^2 = N0
    pulse spectrum  a separate training set (App. F): α = 2, seed 0, 200 test sequences,
           teacher as drawn (|u⋆|^2/N0 = 1.17; Config.teacher_norm = "drawn"); the same set as Fig. 5(b)
    MNIST  N = 100, N0 = 98, T = 4, g = 0.9, β = 100, labels ±1 compared at the last step only (Config.observed =
           "last"), 2 sets, theory with 1 start
    tasks  N = N0 = 200, T = 8, 200 test sequences, 2 sets; theory with 4 starts; teacher |u⋆|^2 = N0
    HMC    on (J, U, V), 4 chains per set: 2 from a MAP start (Adam), 2 from prior draws; 12000 iterations of 20
           leapfrog steps, burn-in 4000, a record every 100 iterations (80 per chain); spectra: the last 50 records of
           each chain (iterations 7000-12000), 200 networks from four chains
    finite-width theory  MALA on the Arnoldi coordinates θ, 500 burn-in + 80 x 25 iterations (runs.FINITE_WIDTH)

Runs (M3 Ultra, CPU):
    theory    pulse 0.3-1.3 s per point (744 points), tasks 1-30 s per point, MNIST ~1 s per point; ~6 min with 14
              workers; finite-width spectra ~1-20 min per panel (one job at a time)
    sampling  one gradient ~20 ms at T = 8, α = 4 and ~4 times less at T = 4; ~80 min per chain at α = 4. Only with
              --sample.
Everything is cached in results/ (tables "theory", "finite_width" and "hmc_chain", via figures/runs.py); a
rerun computes what is missing; --plot-only computes nothing and draws what is stored (and says what is missing).
The MNIST column needs data/mnist.pkl.gz.

Run from the repository root:
    JAX_PLATFORMS=cpu python -m figures.prx_fig04_what_networks_learn [--plot-only] [--sample] [--workers 1]
Output: output/tasks_b500.pdf.
"""
import argparse
from typing import NamedTuple

import matplotlib
import matplotlib.ticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is chosen)
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from rnnbayes import observables, store  # noqa: E402
from rnnbayes.config import PRX_DAMPING, Config  # noqa: E402
from figures import runs  # noqa: E402
from figures import style  # noqa: E402

dt = 0.5
SPECTRUM_RECORDS = 50      # networks per chain in a sampled spectrum: the last 50 records (iterations 7000-12000)

PULSE_SIMULATION_LOADS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
# 24 log-spaced α and the simulated ones, one α per P = round(200 α) (3.002 and 3.0 are the same training set)
PULSE_THEORY_LOADS = tuple(sorted({round(200 * α) / 200 for α in np.geomspace(0.1, 5.0, 24)} | set(PULSE_SIMULATION_LOADS)))
TEMPORAL_SIMULATION_LOADS = (0.5, 1.0, 2.0, 4.0)   # simulations of delayed recall and leaky integration
MNIST_Y_TICKS = (0.15, 0.3, 0.6)
MNIST_THEORY_LOADS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
MNIST_SIMULATION_LOADS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
TASK_LOADS = (0.25, 0.5, 1.0, 2.0, 4.0)
FILENAME = "tasks_b500.pdf"

# the single-pulse spectrum of (a): its own training set, teacher as drawn (PRX App. F; also Fig. 5(b))
PULSE_SPECTRUM = Config(N=200, P=400, T=4, g=0.9, dt=dt, β=500.0, P_test=200, task="pulse", teacher_norm="drawn",
                        teacher_damping=PRX_DAMPING, seed=0)
CONTOUR_MASS = 0.8         # a spread group of the finite-width theory is drawn as the contour enclosing 80% of it


class Curve(NamedTuple):
    """One learning curve of the figure: a task at one gain, its runs, and how it is drawn."""

    task: str
    g: float
    color: str
    marker: str = "o"                      # simulated points
    line_width: float = 1.2
    N: int = 200
    T: int = 8
    P_test: int = 200
    theory_loads: tuple = TASK_LOADS
    simulation_loads: tuple = TASK_LOADS
    theory_sets: range = range(2)
    simulation_sets: range = range(2)
    spectrum_load: float = 4.0
    n_starts: int = 4
    β: float = 500.0
    teacher_damping: float = PRX_DAMPING
    observed: str = "all"
    seed_per_α: bool = False               # an independent training set and chain keys at every α (single pulse)


class Column(NamedTuple):
    """One column: a spectrum over a learning curve, for one or more curves."""

    title: str
    curves: tuple


PULSE = Curve("pulse", 0.9, "C2", N=200, T=4, P_test=300, theory_loads=PULSE_THEORY_LOADS,
              simulation_loads=PULSE_SIMULATION_LOADS, theory_sets=range(24), simulation_sets=range(3),
              spectrum_load=2.0, n_starts=1, seed_per_α=True)
MNIST = Curve("mnist", 0.9, "C5", N=100, T=4, theory_loads=MNIST_THEORY_LOADS, simulation_loads=MNIST_SIMULATION_LOADS,
              spectrum_load=3.0, n_starts=1, β=100.0, observed="last")
DELAY = Curve("delay", 0.5, "C1", simulation_loads=TEMPORAL_SIMULATION_LOADS)
LEAK_INSIDE = Curve("leak", 0.9, "k", marker="s", line_width=2.8,       # pole inside the bulk
                    simulation_loads=TEMPORAL_SIMULATION_LOADS)
LEAK_OUTSIDE = Curve("leak", 0.4, "#9b30d9", line_width=1.0,              # pole outside the bulk
                     simulation_loads=TEMPORAL_SIMULATION_LOADS)

COLUMNS = (
    Column("single pulse", (PULSE,)),
    Column("sequential MNIST", (MNIST,)),
    Column("delayed recall", (DELAY,)),
    Column("leaky integration", (LEAK_INSIDE, LEAK_OUTSIDE)),
)
TASK_CURVES = tuple(curve for column in COLUMNS for curve in column.curves if curve.task not in ("pulse", "mnist"))


def config(curve: Curve, α: float, seed: int) -> Config:
    """The settings of one (curve, α, training set); P = round(α N) (MNIST: N0 = 98, labels instead of a teacher)."""
    N0 = 98 if curve.task == "mnist" else None
    return Config(N=curve.N, N0=N0, P=int(round(α * curve.N)), T=curve.T, g=curve.g, dt=dt, β=curve.β,
                  P_test=curve.P_test, task=curve.task, teacher_damping=curve.teacher_damping, observed=curve.observed,
                  seed=seed, seed_per_α=curve.seed_per_α)


def spectrum_config(curve: Curve) -> Config:
    """The training set of the spectrum panel: PULSE_SPECTRUM for the pulse, else set 0 at the curve's spectrum α."""
    return PULSE_SPECTRUM if curve.task == "pulse" else config(curve, curve.spectrum_load, 0)


def curve_of(task_config: Config) -> Curve:
    """The curve a configuration belongs to (PULSE_SPECTRUM belongs to PULSE)."""
    return next(curve for column in COLUMNS for curve in column.curves
                if (curve.task, curve.g) == (task_config.task, task_config.g))


def available(curve: Curve) -> bool:
    """Whether the data of a curve can be built (MNIST needs its file)."""
    return curve.task != "mnist" or runs.mnist_available()


def theory_point(task_config: Config) -> dict:
    """The theory of one training set (runs.theory_point with the curve's number of starts)."""
    return runs.theory_point(task_config, n_starts=curve_of(task_config).n_starts)


def stored_theory_point(task_config: Config) -> dict | None:
    """The theory of one training set if already stored with enough starts, else None (nothing is computed)."""
    n_starts = curve_of(task_config).n_starts
    rows = [row for row in store.load("theory", task_config) if int(row.get("n_starts", 1)) >= n_starts]
    return theory_point(task_config) if rows else None


def finite_width_spectrum(task_config: Config) -> dict:
    """The finite-width theory spectrum of a spectrum set (runs.finite_width_spectrum, the curve's starts)."""
    return runs.finite_width_spectrum(task_config, n_starts=curve_of(task_config).n_starts)


def theory_configs(columns: tuple = COLUMNS) -> list[Config]:
    """Every (curve, α, set) of the theory of the columns (pulse: also its spectrum set)."""
    curves = [curve for column in columns for curve in column.curves if available(curve)]
    configs = [config(curve, α, seed) for curve in curves for α in curve.theory_loads for seed in curve.theory_sets]
    return configs + [PULSE_SPECTRUM for curve in curves if curve.task == "pulse"]


def spectrum_configs(columns: tuple = COLUMNS) -> list[Config]:
    """The spectrum set of every available curve of the columns."""
    return [spectrum_config(curve) for column in columns for curve in column.curves if available(curve)]


def chain_jobs(columns: tuple = COLUMNS) -> list[runs.ChainJob]:
    """Every chain of the simulations of the columns, largest α first (they take longest); spectra on the spectrum sets."""
    curves = [curve for column in columns for curve in column.curves if available(curve)]
    configs = [config(curve, α, seed) for curve in curves for α in curve.simulation_loads for seed in curve.simulation_sets]
    configs += [PULSE_SPECTRUM for curve in curves if curve.task == "pulse"]
    spectra = set(c.key() for c in spectrum_configs(columns))
    jobs = [runs.ChainJob(c, chain, with_spectrum=c.key() in spectra) for c in configs
            for chain in range(len(runs.CHAIN_STARTS))]
    return sorted(jobs, key=lambda job: -job.config.P * job.config.T)


def theory_curve(curve: Curve, field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """α, mean and standard error over training sets of a theory field ("test_error" or "test_error_lazy"), at the α
    where every set is stored."""
    loads, means, errors = [], [], []
    for α in curve.theory_loads:
        points = [stored_theory_point(config(curve, α, seed)) for seed in curve.theory_sets]
        if all(point is not None for point in points):
            values = np.array([point[field] for point in points])
            loads.append(α)
            means.append(values.mean())
            errors.append(values.std(ddof=1) / np.sqrt(len(values)))

    return np.array(loads), np.array(means), np.array(errors)


def simulated_points(curve: Curve) -> list[runs.SimulatedPoint]:
    """The simulated points of a curve, at the α values where every set has all its chains."""
    points = [runs.simulated_point(α, [config(curve, α, seed) for seed in curve.simulation_sets])
              for α in curve.simulation_loads]
    return [point for point in points if point is not None]


def sampled_spectrum(curve: Curve) -> np.ndarray:
    """Eigenvalues of J/sqrt(N) of the recorded networks of the spectrum set (empty if its chains are not stored).

    The last SPECTRUM_RECORDS records of each of the four chains: 200 networks (PRX Fig. 4 caption).
    """
    chains = runs.stored_chains(spectrum_config(curve), with_spectrum=True)
    if not chains:
        return np.zeros(0, complex)

    return np.concatenate([row["λ_J"][-SPECTRUM_RECORDS:].ravel() for row in chains])


def draw_spectrum(axis, curve: Curve, missing: list[str]) -> None:
    """Sampled eigenvalues (dots), the finite-width theory (rings and contours, `draw_theory_outliers`) and teacher
    poles (crosses) of one curve; what is not stored is appended to `missing`."""
    task_config = spectrum_config(curve)
    edge = observables.outlier_edge(task_config.N)
    λ_J = sampled_spectrum(curve)
    if len(λ_J) == 0:
        missing.append(f"sampled spectrum {curve.task} g={curve.g} (chains: --sample)")

    networks = len(λ_J) // task_config.N
    if 0 < networks < len(runs.CHAIN_STARTS) * SPECTRUM_RECORDS:
        missing.append(f"sampled spectrum {curve.task} g={curve.g}: {networks} of "
                       f"{len(runs.CHAIN_STARTS) * SPECTRUM_RECORDS} networks (chains: --sample)")

    outside = np.abs(λ_J) > edge
    axis.plot(λ_J[~outside].real, λ_J[~outside].imag, ".", color=curve.color, ms=1.0, alpha=0.25, mew=0,
              rasterized=True)
    axis.plot(λ_J[outside].real, λ_J[outside].imag, ".", color=curve.color, ms=2.6, alpha=0.8, mew=0,
              rasterized=True, zorder=8)
    theory = runs.stored_finite_width(task_config)
    if theory is None:
        missing.append(f"finite-width theory {curve.task} g={curve.g} (run without --plot-only)")
    else:
        draw_theory_outliers(axis, np.asarray(theory["λ_J"]), edge)

    no_outliers = theory is not None and len(λ_J) and not outside.any() and not (np.abs(theory["λ_J"]) > edge).any()
    if curve.task == "mnist" and no_outliers:
        axis.text(0.97, 0.97, "no outliers in theory\nor trained networks", transform=axis.transAxes, ha="right",
                  va="top", fontsize=6.2, color="0.25", bbox=dict(facecolor="w", edgecolor="none", pad=0.6), zorder=10)

    if curve.task != "mnist":                                       # MNIST has labels, no teacher filter
        poles = observables.teacher_eigenvalues(curve.task, task_config)
        axis.plot(poles.real, poles.imag, "x", color="k", ms=5, mew=1.1, zorder=6)


def draw_theory_outliers(axis, λ_theory: np.ndarray, edge: float) -> None:
    """The outliers of the finite-width networks (n_networks, N) as in PRX App. B.2: a black ring at the mean of
    each isolated outlier, and the contour of a Gaussian kernel density estimate that encloses CONTOUR_MASS of each
    spread group (observables.outlier_groups)."""
    for group in observables.outlier_groups(λ_theory, edge):
        if group.kind == "ring":
            axis.plot(group.center.real, group.center.imag, "o", mfc="none", mec="k", ms=6, mew=0.9, zorder=7)
            continue

        points = np.c_[group.points.real, group.points.imag].T
        density = gaussian_kde(points)
        level = np.quantile(density(points), 1 - CONTOUR_MASS)
        x = np.linspace(points[0].min() - 0.4, points[0].max() + 0.4, 160)
        y = np.linspace(points[1].min() - 0.4, points[1].max() + 0.4, 160)
        X, Y = np.meshgrid(x, y)
        axis.contour(X, Y, density(np.c_[X.ravel(), Y.ravel()].T).reshape(X.shape), [level], colors="k",
                     linewidths=0.8, zorder=7)


def draw_stability_boundary(axis, curve: Curve) -> None:
    """|a + g̃ λ_J| = 1, where a single mode of A = a + g̃ J/sqrt(N) is marginal: the circle of radius 1/g̃ centred at
    -a/g̃ (dotted, the curve's color for several gains in one panel)."""
    task_config = spectrum_config(curve)
    angle = np.linspace(0, 2 * np.pi, 400)
    a, g_tilde = task_config.a, task_config.g_tilde
    color = curve.color if curve.task == "leak" else "0.3"
    axis.plot(-a / g_tilde + np.cos(angle) / g_tilde, np.sin(angle) / g_tilde, color=color, lw=0.7, ls=(0, (1, 1.5)),
              zorder=4)


def draw_errors(axis, curve: Curve, missing: list[str]) -> bool:
    """Learning curve of one curve: theory band, infinite-width limit (dashed), simulated points; whether anything
    was stored to draw."""
    loads, mean, error = theory_curve(curve, "test_error")
    if len(loads) < len(curve.theory_loads):
        missing.append(f"theory {curve.task} g={curve.g}: {len(loads)} of {len(curve.theory_loads)} α")

    axis.plot(loads, mean, "-", color=curve.color, lw=curve.line_width, zorder=3 if curve.line_width < 1.5 else 2)
    axis.fill_between(loads, mean - error, mean + error, color=curve.color, alpha=0.15, lw=0)
    loads, lazy, _ = theory_curve(curve, "test_error_lazy")
    axis.plot(loads, lazy, "--", color=curve.color, lw=0.9, dashes=(4, 2), alpha=0.85)
    points = simulated_points(curve)
    if not points:
        missing.append(f"simulations {curve.task} g={curve.g} (chains: --sample)")

    for point in points:
        if point.agree:
            axis.errorbar(point.α, point.mean, yerr=point.error, fmt=curve.marker, color=curve.color,
                          mfc=curve.color, ms=3.5, mew=1, elinewidth=0.8)
        else:
            axis.errorbar(point.α, point.mean, yerr=[[point.mean - point.low], [point.high - point.mean]], fmt="x",
                          color=curve.color, ms=4, mew=1, elinewidth=0.8, capsize=1.5)

    return len(mean) > 0 or len(points) > 0


def setup_spectrum_axis(axis, title: str) -> None:
    """Unit disc (the spectrum of the random network), equal aspect, title."""
    angle = np.linspace(0, 2 * np.pi, 200)
    axis.fill(np.cos(angle), np.sin(angle), color="0.9", lw=0, zorder=0)
    axis.plot(np.cos(angle), np.sin(angle), color="0.45", lw=0.6, zorder=5)  # outline above the sampled bulk
    axis.set_aspect("equal")
    axis.set_title(title, fontsize=7.5, pad=3)
    axis.set_xlabel(r"Re $\lambda_J$", labelpad=1)
    axis.tick_params(labelsize=6.5)


def setup_error_axis(axis, keep_range: bool, drawn: bool = True) -> None:
    """Log axes, α ticks as fractions; keep_range: the α range of the data, not widened to the ticks; drawn: whether
    the panel has data (a panel with nothing stored keeps a linear y axis)."""
    ticks = [0.25, 0.5, 1, 2, 4]
    if not drawn:
        axis.set_xlim(0.2, 5.0)                           # an empty panel has no positive data range of its own

    axis.set_xscale("log", base=2)
    if drawn:
        axis.set_yscale("log")

    data_range = axis.get_xlim()
    axis.set_xticks(ticks)
    if keep_range:
        axis.set_xlim(data_range)

    axis.set_xticklabels([f"1/{round(1 / t)}" if t < 1 else f"{t:g}" for t in ticks])
    axis.set_xlabel(r"$\alpha$", labelpad=1)
    axis.tick_params(labelsize=6.5)


def square_limits(axis, column: Column) -> None:
    """Equal limits on both axes, at least ±2.3 (single pulse ±2.6, leaky integration ±2.75: the g = 0.4 stability
    boundary reaches Re λ_J = 2.5), fixed before the stability boundaries are drawn so that they do not widen them."""
    least = {"single pulse": 2.6, "leaky integration": 2.75}.get(column.title, 2.3)
    limit = max(least, np.max(np.abs(np.r_[axis.get_xlim(), axis.get_ylim()])))
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)


def plot(columns: tuple = COLUMNS, size: tuple[float, float] = (7.0, 3.6), filename: str = FILENAME) -> list[str]:
    """The 2 x len(columns) figure: spectra over learning curves. Returns what was missing from the cache."""
    style.use_paper_style()
    figure, axes = plt.subplots(2, len(columns), figsize=size, gridspec_kw=dict(height_ratios=[1.12, 1.0]),
                                squeeze=False)
    missing = []
    for j, column in enumerate(columns):
        setup_spectrum_axis(axes[0, j], column.title)
        curves = [curve for curve in column.curves if available(curve)]
        if len(curves) < len(column.curves):
            missing.append(f"{column.title}: needs data/mnist.pkl.gz")

        drawn = False
        for curve in curves:
            draw_spectrum(axes[0, j], curve, missing)
            drawn = draw_errors(axes[1, j], curve, missing) or drawn

        square_limits(axes[0, j], column)
        for curve in curves:
            draw_stability_boundary(axes[0, j], curve)

        setup_error_axis(axes[1, j], keep_range=column.title == "single pulse", drawn=drawn)
        if column.title == "sequential MNIST" and drawn:
            axes[1, j].set_yticks(MNIST_Y_TICKS, [f"{v:g}" for v in MNIST_Y_TICKS])
            axes[1, j].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        if len(column.curves) > 1:
            axes[1, j].legend([Line2D([], [], color=c.color, lw=1.4) for c in column.curves[::-1]],
                              [f"$g={c.g}$" for c in column.curves[::-1]], fontsize=6, loc="lower left",
                              handlelength=1.4)

    finish(figure, axes, filename)
    return missing


def finish(figure, axes, filename: str) -> None:
    """Labels, panel letters, legend, save."""
    axes[0, 0].set_ylabel(r"Im $\lambda_J$", labelpad=1)
    axes[1, 0].set_ylabel(r"$\varepsilon_{\rm test}$", labelpad=1)
    for k, axis in enumerate(axes.ravel()):
        axis.text(-0.22, 1.04, f"({'abcdefghijkl'[k]})", transform=axis.transAxes, fontsize=8)

    theory_handle = (Line2D([], [], color="0.25", lw=1.2),
                     Line2D([], [], color="k", marker="o", mfc="none", ls="none", ms=5.5, mew=0.9))
    handles = [theory_handle, Line2D([], [], color="0.25", lw=0.9, ls="--", dashes=(4, 2)),
               Line2D([], [], color="0.35", marker="o", ls="none", ms=3.5),
               Line2D([], [], color="k", marker="x", ls="none", ms=4.5),
               Line2D([], [], color="0.3", lw=0.7, ls=(0, (1, 1.5)))]
    labels = ["theory (lines, rings, contours)", "infinite-width limit", "trained networks (dots)",
              "teacher poles", "stability boundary"]
    n_columns = 5 if axes.shape[1] >= 4 else 2
    figure.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)}, loc="upper center",
                  ncol=n_columns, fontsize=6.5, bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.0)
    figure.tight_layout(rect=(0, 0, 1, 0.95 if n_columns == 5 else 0.87), h_pad=0.5, w_pad=0.4)
    figure.savefig(style.output_path(filename), dpi=300)
    plt.close(figure)


def compute(columns: tuple, workers: int, sample: argparse.Namespace | None) -> None:
    """The missing theory points (in parallel), finite-width spectra (one at a time: JAX) and, with the options of
    --sample, the chains."""
    runs.run_parallel(theory_point, theory_configs(columns), workers)
    for task_config in spectrum_configs(columns):
        finite_width_spectrum(task_config)

    if sample:
        runs.sample(chain_jobs(columns), sample)


def report(missing: list[str], filename: str) -> None:
    """Print where the figure was saved and what it lacks."""
    print(f"saved {style.output_path(filename)}")
    for item in missing:
        print(f"  missing: {item}")


def parse_arguments(description: str) -> argparse.Namespace:
    """--plot-only, --sample, --workers and the cluster job options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--plot-only", action="store_true", help="compute nothing; draw what is stored")
    parser.add_argument("--sample", action="store_true", help="run the missing HMC chains (~130 CPU-hours in all)")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes for the theory and the chains "
                        "(1 on a shared machine: JAX slows down when jobs share the CPU)")
    runs.add_job_options(parser)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments(__doc__.splitlines()[0])
    if runs.run_job_option(arguments, chain_jobs(), "fig04"):
        raise SystemExit

    if not arguments.plot_only:
        compute(COLUMNS, arguments.workers, arguments if arguments.sample else None)

    missing = plot()
    report(missing, FILENAME)
