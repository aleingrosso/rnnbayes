"""Fig. 11 (fig:ct, ct_pulse.pdf, App. E): continuum limit of a linear network trained on a single pulse.

Teacher defined in physical time, the damped oscillation exp(-0.2 τ) cos(1.5 τ) for τ = (t - 1) Δt <= 8 (task "damped");
g = 0.9, α = 2, β = 1000 Δt (the likelihood has a limit as Δt -> 0); the Euler step Δt = 0.5 ... 0.0625 is refined at
fixed physical time, T = 8/Δt + 1. Theory at N = 400 on 2 training sets (its cost does not grow with N), simulations
at N = 200 on training set 0 at Δt = 0.25 and 0.125.
    (a) predicted response to the test pulse with the largest projection on the teacher direction, divided by that
        projection: theory at the largest step (dots) and the smallest (line, band ± s.d.), the teacher (dashed), and
        the sampled networks at Δt = 0.125 (diamonds, mean ± s.d. over records and chains, every 8th step).
    (b) activities h_i(τ) of the four neurons of largest late-time (τ > 1.5) variance in the last sampled network of
        chain 0 at Δt = 0.125, same pulse and normalization.
    (c) the learned pair of J/sqrt(N) at the sampled steps: the theory at the width and on the training set of the
        sampled networks (N = 200, set 0), the mean of the upper outliers (|λ_J| > 1.15) of the networks drawn from the
        finite-width law of the backward covariance (runs.finite_width_spectrum, App. B.2; isolated, s.d. ~1e-3: open rings,
        colour = Δt); the teacher pole of each sampled step (small +) and of continuous time, (1 + s)/g with
        s = -0.2 + 1.5i (large +), sampled outliers (diamonds, mean ± s.d.) and the sampled bulk (grey), the unit
        circle (dashed). No learned eigenvalue λ_c is drawn.
    (d) test error against Δt: theory at N = 400 (solid, mean over sets), theory at the width and on the training set
        of the sampled networks, N = 200, set 0 (squares, at 1.12 Δt: shifted slightly right), infinite-width limit
        (dashed), sampled networks (circles, mean over chains; a cross with the range over chains if they differ by
        more than 20%).

Theory with 3 starts; teacher normalized to |u⋆|^2 = N0 (App. F). The chains are the shared ones of runs.py (4 chains, 2 MAP and 2 prior starts, 12000
iterations); the test pulse is chosen among all 200 test pulses.

Runs (M3 Ultra, CPU, idle machine): theory ~5 min; finite-width rings (MALA on θ at N = 200, T = 33 and 65) up to
an hour or more; sampling only with --sample, 4 chains at each sampled step, ~1.0 and 1.8 s per
iteration at Δt = 0.25 and 0.125 (3.3 h and 6 h per chain, ~37 h serial). JAX jobs that share the CPU slow down ~200x: keep --workers 1 when other
jobs run.

Run from the repository root:
    JAX_PLATFORMS=cpu python -m figures.fig11_continuum_limit [--sample] [--workers 1]
Output: output/ct_pulse.pdf.
"""
import argparse

import matplotlib
import matplotlib.colors  # noqa: F401  (Normalize for the colour of the rings)
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is chosen)
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from rnnbayes import backward, network, observables, tasks, theory  # noqa: E402
from rnnbayes.config import Config  # noqa: E402
from figures import runs  # noqa: E402
from figures import style  # noqa: E402

HORIZON = 8.0               # physical time τ covered by the sequence
STEPS = (0.5, 0.25, 0.125, 0.0625)
SAMPLED_STEPS = (0.25, 0.125)
SETS = range(2)
THEORY_N, SIMULATION_N = 400, 200
OUTLIER = 1.15              # |λ_J| beyond which a sampled eigenvalue counts as the outlier
EVERY = 8                   # sampled responses drawn at every 8th step in (a)
SQUARE_SHIFT = 1.12         # the N = 200 theory squares of (d) at 1.12 Δt, beside the sampled circles
COLORMAP = plt.get_cmap("viridis")


def config(dt: float, N: int, seed: int = 0) -> Config:
    """The run at Euler step dt: T = 8/dt + 1, β = 1000 dt, α = 2."""
    return Config(N=N, P=2 * N, T=int(round(HORIZON / dt)) + 1, g=0.9, dt=dt, β=1000.0 * dt, task="damped", seed=seed)


def theory_point(job: tuple[float, int] | tuple[float, int, int]) -> dict:
    """The theory at (dt, set) at N = THEORY_N, or at (dt, set, N), cached; 3 starts."""
    dt, seed, N = job if len(job) == 3 else (*job, THEORY_N)
    return runs.theory_point(config(dt, N, seed), n_starts=3)


def theory_jobs() -> list[tuple]:
    """Every theory point, the longest sequences first: N = THEORY_N on SETS at every step, and N = SIMULATION_N on
    set 0 (the training set of the sampled networks) at the sampled steps."""
    width_matched = [(dt, 0, SIMULATION_N) for dt in sorted(SAMPLED_STEPS)]
    return [(dt, seed) for dt in sorted(STEPS) for seed in SETS] + width_matched


def shown_pulse(configuration: Config) -> int:
    """The test pulse with the largest projection |u⋆ . ξ(1)| on the teacher direction (y(1) = u⋆ . ξ(1))."""
    return int(np.argmax(np.abs(runs.load_data(configuration).y_test[:, 0])))


def chain_jobs() -> list[runs.ChainJob]:
    """4 chains at each sampled step: spectra and outputs on the shown pulse recorded, the last network kept."""
    jobs = []
    for dt in SAMPLED_STEPS:
        configuration = config(dt, SIMULATION_N)
        jobs += [runs.ChainJob(configuration, c, with_spectrum=True, record_outputs=(shown_pulse(configuration),),
                               keep_final=True) for c in range(len(runs.CHAIN_STARTS))]

    return sorted(jobs, key=lambda job: -job.config.T)


def step_color(dt: float):
    """Colour of a step on the log2 scale from the smallest to the largest step."""
    return COLORMAP((np.log2(dt) - np.log2(min(STEPS))) / (np.log2(max(STEPS)) - np.log2(min(STEPS))))


def predicted_response(dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """τ, mean and s.d. of the theory's prediction on the shown pulse (set 0), divided by its projection."""
    configuration = config(dt, THEORY_N)
    data, i = runs.load_data(configuration), shown_pulse(configuration)
    Q = backward.backward_covariance(theory_point((dt, 0))["θ"], configuration)
    mean, variance, _ = theory.pulse_prediction(Q, theory.pulse_basis(data.ξ, data.y), data.ξ, data.ξ_test[i:i + 1],
                                                data.y_test[i:i + 1], configuration.β)
    projection = data.y_test[i, 0]
    return dt * np.arange(configuration.T), np.asarray(mean) / projection, np.sqrt(np.maximum(variance, 0)) / abs(projection)


def draw_response(axis) -> None:
    """(a) response to a pulse: theory at the largest and smallest step, teacher, sampled networks."""
    τ = np.linspace(0, HORIZON, 400)
    axis.plot(τ, np.exp(-tasks.DAMPING * τ) * np.cos(tasks.FREQUENCY * τ), color="k", lw=0.8, ls=(0, (3, 2)), zorder=5,
              label="teacher")
    τ_steps, mean, _ = predicted_response(max(STEPS))
    axis.plot(τ_steps, mean, "o", color=step_color(max(STEPS)), mec="k", mew=0.3, ms=3.2,
              label=rf"theory, $\Delta t={max(STEPS):g}$")
    τ_steps, mean, sd = predicted_response(min(STEPS))
    axis.plot(τ_steps, mean, "-", color=step_color(min(STEPS)), lw=1.6, label=rf"theory, $\Delta t={min(STEPS):g}$")
    axis.fill_between(τ_steps, mean - sd, mean + sd, color=step_color(min(STEPS)), alpha=0.2, lw=0)
    configuration = config(0.125, SIMULATION_N)
    chains = runs.stored_chains(configuration, record_outputs=(shown_pulse(configuration),))
    if chains:
        projection = runs.load_data(configuration).y_test[shown_pulse(configuration), 0]
        outputs = np.concatenate([np.asarray(chain["outputs"])[:, 0] for chain in chains]) / projection     # (records, T)
        τ_steps = 0.125 * np.arange(configuration.T)
        axis.errorbar(τ_steps[2::EVERY], outputs.mean(axis=0)[2::EVERY], outputs.std(axis=0)[2::EVERY], fmt="D",
                      color="k", mfc="w", ms=3.2, mew=0.8, lw=0.7, capsize=0, zorder=7, label=r"sampled, $\Delta t=0.125$")

    axis.set_xlabel(r"physical time $\tau$")
    axis.set_ylabel("impulse response")
    axis.set_ylim(-0.8, 2.6)
    axis.legend(fontsize=6.5, loc="upper right", handlelength=1.6, borderaxespad=0.1, ncol=2, columnspacing=0.8)


def draw_activities(axis) -> None:
    """(b) activities of the four neurons of largest late-time variance in one sampled network."""
    configuration = config(0.125, SIMULATION_N)
    weights = runs.final_weights(runs.ChainJob(configuration, 0))
    axis.set_xlabel(r"physical time $\tau$")
    axis.set_ylabel(r"$h_i(\tau)/u_\star\cdot\xi$")
    if weights is None:
        axis.text(0.5, 0.5, "needs --sample", transform=axis.transAxes, ha="center", fontsize=6.5, color="0.4")
        return

    data, i = runs.load_data(configuration), shown_pulse(configuration)
    h = np.asarray(network.activities(weights, data.ξ_test[i:i + 1], configuration))[0] / data.y_test[i, 0]   # (T, N)
    τ = 0.125 * np.arange(configuration.T)
    shown = np.argsort(-h[τ > 1.5].std(axis=0))[:4]
    for neuron, color in zip(shown, ("C0", "C1", "C2", "C4")):
        axis.plot(τ, h[:, neuron], "-", color=color, lw=1.1)

    axis.axhline(0, color="0.6", lw=0.4)


def draw_learned_pair(figure, axis) -> None:
    """(c) learned pair of J/sqrt(N) at the sampled steps: finite-width theory rings, teacher poles, sampled outliers
    and bulk."""
    angle = np.linspace(0, np.pi, 100)
    axis.plot(np.cos(angle), np.sin(angle), color="0.5", lw=0.6, ls=(0, (2, 2)), zorder=2)
    for dt in SAMPLED_STEPS:
        chains = runs.stored_chains(config(dt, SIMULATION_N), with_spectrum=True)
        if not chains:
            continue

        λ_J = np.concatenate([np.ravel(chain["λ_J"]) for chain in chains])
        outlier = λ_J[(np.abs(λ_J) > OUTLIER) & (λ_J.imag > 0)]
        bulk = λ_J[(np.abs(λ_J) <= OUTLIER) & (λ_J.imag >= 0)]
        axis.plot(bulk.real, bulk.imag, ".", color="0.55", ms=0.8, alpha=0.35, zorder=1, rasterized=True)
        axis.errorbar(outlier.real.mean(), outlier.imag.mean(), xerr=outlier.real.std(), yerr=outlier.imag.std(),
                      fmt="D", color="k", mfc="w", ms=6.5, mew=0.9, lw=0.8, capsize=0, zorder=7)

    logs = np.log2(STEPS)
    norm = matplotlib.colors.Normalize(logs.min(), logs.max())
    for dt in SAMPLED_STEPS:
        theory_spectrum = runs.stored_finite_width(config(dt, SIMULATION_N))           # computed in __main__
        if theory_spectrum is None:
            continue

        ring = observables.half_plane_means(np.asarray(theory_spectrum["λ_J"]), OUTLIER)[0]
        axis.scatter([ring.real], [ring.imag], s=60, zorder=8, facecolors="none",
                     edgecolors=[COLORMAP(norm(np.log2(dt)))], linewidths=1.3)
        pole = observables.teacher_eigenvalues("damped", config(dt, SIMULATION_N))[0]
        # on top of the rings, with a white edge, so that they stay visible
        axis.plot(pole.real, pole.imag, "+", color="C3", ms=7, mew=1.0, zorder=9,
                  path_effects=[patheffects.withStroke(linewidth=1.9, foreground="w")])

    continuum = (1 - tasks.DAMPING + 1j * tasks.FREQUENCY) / 0.9
    axis.plot(continuum.real, continuum.imag, "+", color="C3", ms=12, mew=1.3, zorder=6)
    color_bar = axis.inset_axes([0.04, 0.16, 0.30, 0.04])
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=COLORMAP)
    bar = figure.colorbar(mappable, cax=color_bar, orientation="horizontal", ticks=[logs.min(), logs.max()])
    bar.ax.set_xticklabels([f"{min(STEPS):g}", f"{max(STEPS):g}"])
    bar.ax.tick_params(labelsize=6, length=1.5, pad=1)
    color_bar.text(0.5, 1.9, r"Euler step $\Delta t$", transform=color_bar.transAxes, ha="center", va="bottom",
                   fontsize=6.5)
    handles = [Line2D([], [], marker="o", color=COLORMAP(0.5), mfc="none", mew=1.2, ms=6, ls="none"),
               Line2D([], [], marker="D", color="k", mfc="w", ms=4, ls="none"),
               Line2D([], [], marker=".", color="0.55", ms=3, ls="none"),
               Line2D([], [], marker="+", color="C3", ms=6, mew=0.9, ls="none"),
               Line2D([], [], marker="+", color="C3", ms=9, mew=1.3, ls="none")]
    axis.legend(handles, [rf"theory, $N={SIMULATION_N}$", "sampled outlier", "sampled bulk", "teacher, per step",
                          "teacher, continuum"],
                fontsize=6.3, loc="upper left", bbox_to_anchor=(0.0, 1.02), handletextpad=0.3, borderaxespad=0.1,
                labelspacing=0.3)
    axis.set_aspect("equal")
    axis.set_xlim(-2.9, 1.4)
    axis.set_ylim(0, 2.3)
    axis.set_xlabel(r"Re $\lambda_J$")
    axis.set_ylabel(r"Im $\lambda_J$")


def draw_errors(axis) -> None:
    """(d) test error against the step: theory, infinite-width limit, sampled networks."""
    steps = np.array(STEPS)
    for field, line, width, label in (("test_error", "-", 1.2, rf"theory, $N={THEORY_N}$"),
                                      ("test_error_lazy", "--", 0.8, "infinite width")):
        values = [np.mean([theory_point((dt, seed))[field] for seed in SETS]) for dt in steps]
        axis.plot(steps, values, line, color="C2", lw=width, label=label)

    width_matched = [theory_point((dt, 0, SIMULATION_N))["test_error"] for dt in SAMPLED_STEPS]
    axis.plot(SQUARE_SHIFT * np.array(SAMPLED_STEPS), width_matched, "s", color="C2", ms=3.0, mew=0, ls="none",
              label=rf"theory, $N={SIMULATION_N}$")

    for dt in SAMPLED_STEPS:
        chains = runs.stored_chains(config(dt, SIMULATION_N))
        if len(chains) < len(runs.CHAIN_STARTS):
            continue

        errors = np.array([np.mean(chain["test_error"]) for chain in chains])
        if (errors.max() - errors.min()) / errors.mean() <= runs.AGREEMENT:
            axis.plot(dt, errors.mean(), "o", color="C2", mfc="white", ms=3.5, mew=1)
        else:
            axis.errorbar(dt, errors.mean(), yerr=[[errors.mean() - errors.min()], [errors.max() - errors.mean()]],
                          fmt="x", color="C2", ms=4, mew=1, elinewidth=0.8, capsize=1.5)

    axis.plot([], [], "o", color="C2", mfc="white", ms=3.5, mew=1, ls="none", label=rf"sampled, $N={SIMULATION_N}$")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xticks(steps)
    axis.set_xticklabels([f"{dt:g}" for dt in steps])
    axis.minorticks_off()
    axis.set_xlabel(r"Euler step $\Delta t$")
    axis.set_ylabel("generalization error")
    axis.set_ylim(1.5e-4, 8e-2)
    axis.legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 0.8))


def plot() -> None:
    """Two rows of two panels: (a) response, (b) activities; (c) learned pair, (d) errors."""
    style.use_paper_style()
    figure, ((response, activities), (pair, errors)) = plt.subplots(2, 2, figsize=(6.0, 4.3))
    draw_response(response)
    draw_activities(activities)
    draw_learned_pair(figure, pair)
    draw_errors(errors)
    titles = ((response, "(a) response to a pulse"), (activities, r"(b) activities of four neurons, $\Delta t=0.125$"),
              (pair, r"(c) learned pair of $J/\sqrt{N}$"), (errors, "(d) generalization error"))
    for axis, title in titles:
        axis.set_title(title, loc="left", fontsize=8)

    figure.tight_layout(w_pad=1.0, h_pad=1.2)
    figure.savefig(style.output_path("ct_pulse.pdf"), bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", action="store_true", help="run the missing HMC chains")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (JAX: keep 1 on a shared CPU)")
    runs.add_job_options(parser)
    arguments = parser.parse_args()
    if runs.run_job_option(arguments, chain_jobs(), "fig11"):
        raise SystemExit

    runs.run_parallel(theory_point, theory_jobs(), arguments.workers)
    for dt in SAMPLED_STEPS:                                                            # the rings of panel (c)
        runs.finite_width_spectrum(config(dt, SIMULATION_N), n_starts=3)
    if arguments.sample:
        runs.sample(chain_jobs(), arguments)

    plot()
    print(f"saved {style.output_path('ct_pulse.pdf')}")
