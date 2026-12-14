"""Fig. 5 (fig:threshold, threshold_main_b500.pdf): the spectral threshold of the single pulse.

Single pulse with the damped cosine teacher c_k = 0.85^k cos(πk/2) (Table I),
T = 4, g = 0.9, a = 0.5, N0 = N; λ_c is the leading learned eigenvalue (App. B.1, eq:lin-restr).
    (a) |λ_c| against α at β = 500, one line per training set (10 sets at each of N = 200, 400, 800, independent
        across widths: data seed s + 1000 N; nested sets: the
        first P sequences of one draw, P from 0.03 N to 0.9 N in steps of N/200), and the large-N limit (dashed)
    (b) path of the learned outlier in the upper half plane as α grows (color), for one teacher as drawn
        (|u⋆|^2/N0 = 1.17, App. F) at N = 200, with a training set drawn from seed 0 at each α (the pulse spectrum
        set of Fig. 4(a) at α = 2): at each α, the mean ± s.d. of the outliers (beyond 1 + 2.1/sqrt(N), upper half
        plane) of the 80 networks drawn from the finite-width law of the backward covariance (runs.finite_width_spectrum, sampler
        seed i + 1 at the i-th α), shown where at least half of the
        networks have such an outlier; toward the teacher's pole (cross), over the eigenvalues of J/sqrt(N) of the
        Fig. 4(a) chains at α = 2 (grey: bulk; diamond: mean ± s.d. of the sampled outlier, 200 networks from four
        chains); a legend names every marker
    (c) α_c against β: large-N limit (line, region above shaded), high-temperature law κ_c/β (dotted), zero-temperature
        limit (dashed), and the first crossing on 6 nested training sets at N = 400 (mean ± s.d.)

The large-N energies are in rnnbayes.threshold. Every large-N maximization (the curve of (a), α_c(β) in (c) and the
high-temperature limit) starts from the prior backward covariance θ = 0 and three random ones (N_STARTS = 4, App. B.1), and
the script warns when the starts do not reach the same free energy (relative tolerance START_AGREEMENT); the rows
record how many maximizations disagreed ("starts_disagree").

Runs (M3 Ultra, CPU, 14 workers on an idle machine): ~15 min in all, plus the 15 finite-width spectra of the path
(~1-5 min each, one at a time), cached in results/ (tables "threshold_scan", "threshold_large_N",
"threshold_limits", "threshold_crossing", "theory" and "finite_width"). No HMC here: panel (b) uses the chains of
Fig. 4, which must be sampled first (fig04_what_networks_learn.py --sample); until then (b) has no sampled
bulk and no diamond, and the script says so.

Run from the repository root:
    JAX_PLATFORMS=cpu python -m figures.fig05_threshold [--workers 1]
Output: output/threshold_main_b500.pdf.
"""
import argparse
import dataclasses

import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is chosen)
from matplotlib.lines import Line2D  # noqa: E402

from figures import fig04_what_networks_learn as fig4  # noqa: E402  (the α = 2 pulse spectrum set)
from figures import runs  # noqa: E402
from figures import style  # noqa: E402
from rnnbayes import backward, observables, store, tasks, theory, threshold  # noqa: E402
from rnnbayes.config import TEACHER_DAMPING, Config  # noqa: E402

PULSE = Config(T=4, g=0.9, dt=0.5, task="pulse", P_test=1,      # N, P, β, seed set per run; one test sequence (unused)
               teacher_damping=TEACHER_DAMPING)
c = jnp.array(tasks.teacher_filter("pulse", PULSE.T, PULSE.dt, PULSE.teacher_damping))
β_SCAN = 500.0

SCAN_WIDTHS = {200: "C1", 400: "C2", 800: "C0"}
SCAN_SETS = range(10)
SCAN_LOADS = (0.03, 0.9)
WIDTH_SEED = 1000            # data seed of set s at width N: s + 1000 N (independent sets across widths)

PATH_LOADS = [0.08, 0.1, 0.12, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]

CURVE_βS = list(np.geomspace(0.5, 500, 16))
CROSSING_βS = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0]
CROSSING_N, CROSSING_SETS = 400, range(6)
LARGE_N_CURVE = np.geomspace(0.012, 0.96, 60)       # α of the dashed line in (a)

N_STARTS = 4                 # large-N maximizations: the prior backward covariance and three random ones (App. B.1)
ZERO_TEMPERATURE_STARTS = 5
START_AGREEMENT = 1e-6       # starts agree when their free energies differ by less than this, relative to the best


def nested_radii(config: Config, P_values: np.ndarray) -> np.ndarray:
    """|λ_c| at the finite-data saddle point on the first P sequences of the data set of config, for each P."""
    data = tasks.make_data(config)
    radii = []
    for P in P_values:
        basis = threshold.thin_pulse_basis(jnp.array(data.ξ[:P]), jnp.array(data.y[:P]))
        config_P = dataclasses.replace(config, P=int(P))
        F = lambda θ: theory.free_energy(θ, config_P, lambda θ: theory.pulse_energy(backward.backward_covariance(θ, config_P),
                                                                                    basis, config.β))
        θ = theory.saddle_point(F, backward.n_θ(config.T)).θ
        radii.append(abs(threshold.leading_eigenvalue(θ, config.T)))

    return np.array(radii)


def scan(job: tuple[int, int]) -> dict:
    """Panel (a): |λ_c| on nested sets of one training set, cached in "threshold_scan" (config = the largest set)."""
    N, seed = job
    config = dataclasses.replace(PULSE, N=N, P=int(SCAN_LOADS[1] * N), β=β_SCAN, seed=seed + WIDTH_SEED * N)
    P_values = np.arange(int(SCAN_LOADS[0] * N), config.P + 1, N // 200)
    return store.cached("threshold_scan", config, lambda: dict(P=P_values, radius=nested_radii(config, P_values)))


def starts_agree(saddle, label: str, disagreements: list[str]) -> bool:
    """Whether every start of a maximization reached the free energy of the best one (to START_AGREEMENT, relative);
    if not, print a warning and append label to disagreements."""
    F = np.array(saddle.F_starts)
    agree = bool(np.all(np.abs(F - saddle.F) <= START_AGREEMENT * max(1.0, abs(saddle.F))))
    if not agree:
        print(f"warning: starts disagree at {label}: F per neuron = {np.array2string(F, precision=10)}")
        disagreements.append(label)

    return agree


def checked_radius(energy, n_starts: int, label: str, disagreements: list[str]) -> float:
    """|λ_c| at the large-N saddle point of energy (Q -> Ψ/N), from n_starts starts that are checked to agree."""
    saddle = threshold.large_N_saddle_point(energy, PULSE, n_starts=n_starts)
    starts_agree(saddle, label, disagreements)
    return abs(threshold.leading_eigenvalue(saddle.θ, PULSE.T))


def large_N_radius(α: float, β: float, disagreements: list[str]) -> float:
    """|λ_c| at the large-N saddle point (Marchenko-Pastur energy), N_STARTS starts."""
    label = f"large N, α = {α:.6g}, β = {β:.6g}"
    return checked_radius(lambda Q: threshold.large_N_energy(Q, α, β, c), N_STARTS, label, disagreements)


def large_N_threshold(β: float) -> dict:
    """α_c(β) of the large-N limit, cached in "threshold_large_N" (N and P of the config unused)."""
    config = dataclasses.replace(PULSE, β=float(β))
    grid = np.geomspace(0.01, 200, 40)

    def compute() -> dict:
        disagreements = []
        α_c = threshold.first_crossing(lambda α: large_N_radius(α, β, disagreements), grid)
        return dict(α_c=α_c, n_starts=N_STARTS, starts_disagree=len(disagreements))

    return runs.cached_with_starts("threshold_large_N", config, compute, N_STARTS)


def limits(_: None = None) -> dict:
    """κ_c of the high-temperature law α_c = κ_c/β, α_c at β -> ∞, and the large-N line of (a) at β = 500."""

    def compute() -> dict:
        disagreements = []
        high = lambda κ: checked_radius(lambda Q: threshold.high_temperature_energy(Q, κ, c), N_STARTS,
                                        f"high temperature, κ = {κ:.6g}", disagreements)
        zero = lambda α: checked_radius(lambda Q: threshold.zero_temperature_energy(Q, α, c), ZERO_TEMPERATURE_STARTS,
                                        f"zero temperature, α = {α:.6g}", disagreements)
        return dict(κ_c=threshold.first_crossing(high, np.geomspace(0.5, 100, 30)),
                    α_c_zero_temperature=threshold.first_crossing(zero, np.linspace(0.02, 0.6, 30)),
                    curve_α=LARGE_N_CURVE,
                    curve_radius=np.array([large_N_radius(α, β_SCAN, disagreements) for α in LARGE_N_CURVE]),
                    n_starts=N_STARTS, starts_disagree=len(disagreements))

    return runs.cached_with_starts("threshold_limits", dataclasses.replace(PULSE, β=β_SCAN), compute, N_STARTS)


def crossing(job: tuple[float, int]) -> dict:
    """Panel (c): first crossing of |λ_c| = 1 on nested sets at N = 400, P from 0.4 to 2.5 times the large-N α_c,
    by linear interpolation between the grid points; cached in "threshold_crossing"."""
    β, seed = job
    α_c = large_N_threshold(β)["α_c"]
    P_values = np.unique(np.round(np.geomspace(0.4 * α_c, 2.5 * α_c, 30) * CROSSING_N).astype(int))
    config = dataclasses.replace(PULSE, N=CROSSING_N, P=int(P_values[-1]), β=float(β), seed=seed)

    def compute() -> dict:
        radii = nested_radii(config, P_values)
        α = P_values / CROSSING_N
        k = np.flatnonzero((radii[:-1] < 1) & (radii[1:] >= 1))
        first = α[k[0]] + (1 - radii[k[0]]) * (α[k[0] + 1] - α[k[0]]) / (radii[k[0] + 1] - radii[k[0]]) if len(k) \
            else np.nan
        return dict(P=P_values, radius=radii, α_c=float(first))

    return store.cached("threshold_crossing", config, compute)


def path_config(α: float) -> Config:
    """Panel (b): the pulse spectrum setting of Fig. 4(a) (N = 200, seed 0, teacher as drawn) with P = round(α N).

    Notes:
        The inputs are drawn with shape (N0, P, T), so changing P reassigns the
        random numbers to sequences: each α has its own training set from the same seed, not the first P sequences
        of one set. The teacher direction is the same at every α. Nested sets would need the largest set drawn once and sliced, as in
        nested_radii.
    """
    return dataclasses.replace(fig4.PULSE_SPECTRUM, P=int(round(α * fig4.PULSE_SPECTRUM.N)))


def path_spectrum(α: float) -> dict:
    """Panel (b): the 80 networks of the finite-width theory at α (table "finite_width"), sampler seed i + 1 at the
    i-th α of PATH_LOADS."""
    return runs.finite_width_spectrum(path_config(α), sampler_seed=PATH_LOADS.index(α) + 1)


def path_outlier(α: float) -> tuple[complex, complex] | None:
    """Mean and s.d. (real + i imaginary) of the upper-half-plane outliers of the path networks at α, beyond the
    display edge 1 + 2.1/sqrt(N); None unless at least half of the networks have one (nothing is computed)."""
    row = runs.stored_finite_width(path_config(α), sampler_seed=PATH_LOADS.index(α) + 1)
    if row is None:
        return None

    λ_J = np.asarray(row["λ_J"])
    edge = observables.outlier_edge(λ_J.shape[1])
    upper = [λ[(np.abs(λ) > edge) & (λ.imag > 0)] for λ in λ_J]
    if np.mean([len(λ) > 0 for λ in upper]) < 0.5:
        return None

    outliers = np.concatenate(upper)
    return complex(outliers.mean()), complex(outliers.real.std(), outliers.imag.std())


def compute_all(workers: int) -> None:
    """Everything the figure needs, in dependency order (the crossings need the large-N α_c)."""
    runs.run_parallel(large_N_threshold, sorted(set(CURVE_βS) | set(CROSSING_βS)), workers)
    jobs = [(β, seed) for β in CROSSING_βS for seed in CROSSING_SETS]
    runs.run_parallel(crossing, sorted(jobs, key=lambda job: job[0]), workers)
    runs.run_parallel(scan, [(N, seed) for N in SCAN_WIDTHS for seed in SCAN_SETS], workers)
    for α in PATH_LOADS:
        path_spectrum(α)                                     # one at a time: JAX

    limits()
    report_starts()


def report_starts() -> None:
    """Print how many large-N maximizations had starts that disagree (stored with the rows; 0 everywhere = App. B.1)."""
    rows = [large_N_threshold(β) for β in sorted(set(CURVE_βS) | set(CROSSING_βS))] + [limits()]
    disagreeing = sum(int(row["starts_disagree"]) for row in rows)
    print(f"large-N maximizations with {N_STARTS} starts: {disagreeing} with disagreeing starts "
          f"(tolerance {START_AGREEMENT:g} relative)")


def plot_scans(axis) -> None:
    """(a) One line per training set and width, and the large-N limit."""
    for N, color in SCAN_WIDTHS.items():
        for seed in SCAN_SETS:
            row = scan((N, seed))
            axis.plot(row["P"] / N, row["radius"], "-", color=color, lw=0.5, alpha=0.6,
                      label=f"$N={N}$" if seed == 0 else None)

    line = limits()
    axis.plot(line["curve_α"], line["curve_radius"], "k--", lw=1, label=r"large-$N$ limit")
    axis.axhline(1, color="0.5", lw=0.6, ls=":")
    axis.set_xlim(*SCAN_LOADS)
    axis.set_ylim(0.3, 2.6)
    axis.set_xlabel(r"$\alpha$")
    axis.set_ylabel(r"$|\lambda_{\rm c}|$ of the learned eigenvalue")
    axis.legend(fontsize=7)
    axis.set_title(r"(a) $\beta=500$: one line per training set", fontsize=8)


def plot_path(figure, axis) -> None:
    """(b) Path of the learned outlier of the finite-width theory over the sampled spectrum at α = 2, with a legend."""
    angle = np.linspace(0, np.pi, 100)
    axis.plot(np.cos(angle), np.sin(angle), color="0.5", lw=0.8)
    axis.fill_between(np.cos(angle), 0, np.sin(angle), color="0.95", lw=0)
    λ_J = fig4.sampled_spectrum(fig4.PULSE)
    if len(λ_J) == 0:
        print("  missing: sampled spectrum of Fig. 4(a) at α = 2 (fig04_what_networks_learn.py --sample)")

    λ_J = λ_J[λ_J.imag > 0]
    outside = np.abs(λ_J) > observables.outlier_edge(fig4.PULSE_SPECTRUM.N)
    axis.plot(λ_J[~outside].real, λ_J[~outside].imag, ".", color="0.45", ms=1.1, alpha=0.45, mew=0, rasterized=True)
    if outside.any():
        mean = λ_J[outside].mean()
        axis.errorbar(mean.real, mean.imag, xerr=λ_J[outside].real.std(), yerr=λ_J[outside].imag.std(), fmt="D",
                      color="k", mfc="w", ms=4.5, mew=1.0, lw=0.8, capsize=0, zorder=7)

    shown = [(α, path_outlier(α)) for α in PATH_LOADS]
    if any(runs.stored_finite_width(path_config(α), sampler_seed=PATH_LOADS.index(α) + 1) is None for α in PATH_LOADS):
        print("  missing: finite-width spectra of the path (run the script without arguments)")

    shown = [(α, outlier) for α, outlier in shown if outlier is not None]
    if shown:
        loads = np.array([α for α, _ in shown])
        mean = np.array([outlier[0] for _, outlier in shown])
        spread = np.array([outlier[1] for _, outlier in shown])
        axis.plot(mean.real, mean.imag, "-", color="0.6", lw=0.6, zorder=1)
        axis.errorbar(mean.real, mean.imag, xerr=spread.real, yerr=spread.imag, fmt="none", ecolor="0.5",
                      elinewidth=0.6, zorder=2)
        points = axis.scatter(mean.real, mean.imag, c=np.log10(loads), cmap="viridis", s=18, zorder=3,
                              edgecolors="k", linewidths=0.3)
        colorbar_axis = axis.inset_axes([0.56, 0.9, 0.4, 0.045])
        tick_loads = [loads.min(), 1, loads.max()]                     # the colour bar covers the plotted range
        colorbar = figure.colorbar(points, cax=colorbar_axis, orientation="horizontal", ticks=np.log10(tick_loads))
        colorbar.ax.set_xticklabels([f"{load:g}" for load in tick_loads])
        colorbar.ax.tick_params(labelsize=6, length=2, pad=1)
        colorbar.ax.set_title(r"$\alpha$", fontsize=6.5, pad=2)

    pole = observables.teacher_eigenvalues("pulse", PULSE)[0]
    axis.plot(pole.real, abs(pole.imag), "+", color="C3", ms=11, mew=0.9, zorder=6)
    handles = [Line2D([], [], ls="-", marker="o", color="0.6", mfc=plt.cm.viridis(0.6), mec="k", mew=0.3, ms=4.5, lw=0.6),
               Line2D([], [], ls="none", marker="D", color="k", mfc="w", ms=4, mew=1.0),
               Line2D([], [], ls="none", marker=".", color="0.45", ms=4),
               Line2D([], [], ls="none", marker="+", color="C3", ms=8, mew=0.9)]
    axis.legend(handles, ["theory", "sampled outlier", "sampled bulk", "teacher pole"], fontsize=5.6, loc="lower left",
                frameon=False, handlelength=1.6, borderaxespad=0.2, labelspacing=0.35)
    axis.set_xlim(-3.0, 1.1)
    axis.set_ylim(0, 2.6)
    axis.set_aspect("equal")
    axis.set_xlabel(r"Re $\lambda_J$", fontsize=8.5)
    axis.set_ylabel(r"Im $\lambda_J$", fontsize=8.5)
    axis.set_title(r"(b) path toward the pole, $\beta=500$", fontsize=8)


def plot_phase_diagram(axis) -> None:
    """(c) α_c against β with its two limits and the finite-data crossings."""
    α_c = np.array([large_N_threshold(β)["α_c"] for β in CURVE_βS])
    line = limits()
    axis.fill_between(CURVE_βS, α_c, 100, color="C0", alpha=0.10, lw=0)
    axis.loglog(CURVE_βS, α_c, "k-", label=r"$\alpha_c$, large-$N$ limit")
    axis.loglog(CURVE_βS, line["κ_c"] / np.array(CURVE_βS), "k:", lw=0.8, label=r"$\alpha_c\propto1/\beta$")
    axis.axhline(line["α_c_zero_temperature"], color="0.5", lw=0.6, ls="--")
    crossings = np.array([[crossing((β, seed))["α_c"] for seed in CROSSING_SETS] for β in CROSSING_βS])
    for β, row in zip(CROSSING_βS, crossings):
        if np.isnan(row).any():
            print(f"warning: β = {β}: {np.isnan(row).sum()} of {len(row)} training sets do not cross |λ_c| = 1 on "
                  "their P grid; the circle is the mean of the others")

    axis.errorbar(CROSSING_βS, np.nanmean(crossings, axis=1), np.nanstd(crossings, axis=1), fmt="o", ms=3,
                  mfc="white", color="C1", lw=0.7, capsize=1.5, label=f"training sets, $N={CROSSING_N}$")
    axis.text(0.62, 25, "outlier outside the bulk", fontsize=7.5)
    axis.text(0.62, 0.17, "no outlier", fontsize=7.5)
    axis.set_xlim(min(CURVE_βS), max(CURVE_βS))
    axis.set_ylim(0.002, 60)
    axis.set_xlabel(r"$\beta$")
    axis.set_ylabel(r"$\alpha$")
    axis.legend(fontsize=5.6, loc="lower left", frameon=True, framealpha=0.95, edgecolor="none", borderaxespad=0.3,
                handlelength=1.6)
    axis.set_title(r"(c) spectral threshold against $\beta$", fontsize=8)


def plot() -> None:
    """The three panels, placed as in the paper."""
    style.use_paper_style()
    figure = plt.figure(figsize=(7.0, 2.9))
    scans = figure.add_axes([0.07, 0.16, 0.27, 0.72])
    path = figure.add_axes([0.40, 0.16, 0.24, 0.72])
    phase = figure.add_axes([0.73, 0.16, 0.25, 0.72])
    plot_scans(scans)
    plot_path(figure, path)
    plot_phase_diagram(phase)
    for axis in (scans, path, phase):
        axis.tick_params(labelsize=7.5)

    figure.savefig(style.output_path("threshold_main_b500.pdf"), dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (JAX: keep 1 on a shared CPU)")
    compute_all(parser.parse_args().workers)
    plot()
    print(f"saved {style.output_path('threshold_main_b500.pdf')}")
