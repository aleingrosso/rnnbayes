"""Fig. 7 (fig:secV, secV_equiv_smooth_dt0.5_in0.575.pdf; App. D.1): trained erf networks against their Gaussian-equivalent networks.

erf units, smooth task (Gaussian-process inputs in physical time, input scale 0.575, teacher filter 0.85^k cos(π k Δt),
at Δt = 0.5 the teacher 0.85^k cos(π k/2) of the single pulse),
N = N0 = 200, α = 1, T = 10, g = 0.9, a = 0.5, one training set, β = 100.
    (a) gains measured in the sampled networks, the slope through the origin of φ(h_i) against h_i across neurons,
        sum_i φ(h_i) h_i / sum_i h_i^2 (observables.measured_gains, as in the caption), on each
        test sequence and time (mean over records and chains), against the prior gains φ1 of the Gaussian equivalence (diagonal:
        equality).
    (b) eigenvalues of φ̄1 J/sqrt(N) of the sampled networks (outliers |λ_J| > 1.3 larger), with φ̄1 the mean prior
        gain on the test sequences, the same gain for the sampled networks, the circle and the rings, so that (b)
        compares the eigenvalues of J itself; circle of radius φ̄1 (bulk edge of the untrained network);
        rings: the theory at the same width and β: the outliers (|λ_J| > 1.3) of the networks drawn from the
        finite-width law of the backward covariance (runs.finite_width_spectrum with the Ψ of the Gaussian equivalence, App. B.2), averaged in
        each half plane (they are isolated, s.d. ~0.01), times that prior gain; red +: teacher poles
        (0.85 e^{±iπΔt} - a) / g_tilde. No learned eigenvalue λ_c is drawn.
    (c) the last sampled network of chain 0 on the first test sequence: φ(h_i(τ)) of the three neurons of
        largest variance (solid), and the Gaussian-equivalent network with the same weights (Sec. V A, eq:gen-net),
        mean ± s.d. over 300 residual draws from the (T, T) block of K_res of that sequence (dashed, band).

Teacher as drawn (Config.teacher_norm = "drawn", App. F). 4 HMC chains, two from the maximum a posteriori network
and two from prior draws (runs.CHAIN_STARTS, App. D), N_STEPS = 48000 iterations (burn-in 16000). Panel (b) draws
the last 50 records of each chain (a record every 320 iterations: iterations 32000-48000), 200 networks, rescaled
by the mean prior gain (not the measured one, 1.5% larger here: panel (a)). At β = 500 (equilibrated chains of
48000 iterations) the sampled outlier and test error lie farther from the theory than at β = 100, which the figure
therefore uses.

Runs (M3 Ultra, CPU): theory ~1 min; finite-width rings (MALA on θ at N = 200, T = 10) ~20 min or more; sampling only with --sample, 4 chains of 48000 iterations, ~0.22 s per
iteration (~3 h per chain, ~12 h serial; JAX jobs that share the CPU slow down ~200x, so keep --workers 1 when
other jobs run).

Run from the repository root:
    JAX_PLATFORMS=cpu python -m figures.fig07_equivalent_networks [--sample] [--workers 1]
Output: output/secV_equiv_smooth_dt0.5_in0.575.pdf.
"""
import argparse
import dataclasses

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is chosen)
from matplotlib.lines import Line2D  # noqa: E402

from rnnbayes import equivalence, network, observables  # noqa: E402
from rnnbayes.config import TEACHER_DAMPING, Config  # noqa: E402
from figures import runs  # noqa: E402
from figures import style  # noqa: E402

BASE = Config(N=200, P=200, T=10, g=0.9, dt=0.5, units="erf", task="smooth", input_scale=0.575, teacher_norm="drawn",
              teacher_damping=TEACHER_DAMPING, seed=0)
N_STEPS = 48000             # iterations per chain
RECORD_EVERY = 320          # 100 records after burn-in; the last 50 span iterations 32000-48000
BETAS = (100.0,)           # β = 500: theory farther from the sampled networks (docstring)
COLORS = {100.0: "#0072B2"}
NEURON_COLORS = ("C1", "C2", "C4")
OUTLIER = 1.3               # |λ_J| beyond which an eigenvalue is drawn larger (and a theory network's is an outlier)
SPECTRUM_RECORDS = 50       # panel (b): the last 50 records of each chain (iterations 32000-48000), 200 networks
N_DRAWS = 300               # residual draws of the equivalent network in panel (c)
FILENAME = "secV_equiv_smooth_dt0.5_in0.575.pdf"


def config(β: float) -> Config:
    """The run at precision β."""
    return dataclasses.replace(BASE, β=β)


def chain_jobs() -> list[runs.ChainJob]:
    """The 4 chains at each β (2 MAP, 2 prior starts), recording spectra and gains; the last network kept for (c)."""
    return [runs.ChainJob(config(β), c, N_STEPS, with_spectrum=True, with_gains=True, keep_final=True,
                          record_every=RECORD_EVERY)
            for β in BETAS for c in range(len(runs.CHAIN_STARTS))]


def prior_statistics() -> equivalence.PriorStatistics:
    """The prior statistics of the untrained network on training and test sequences (independent of β)."""
    data = runs.load_data(BASE)
    return equivalence.prior_statistics(np.concatenate([data.ξ, data.ξ_test]), BASE)


def stored_chains(β: float) -> list[dict]:
    """The chains at β already run (without running any)."""
    return runs.stored_job_chains([job for job in chain_jobs() if job.config.β == β])


def draw_gains(axis, test_gains: np.ndarray) -> None:
    """(a) measured against prior gains, every test sequence and time."""
    for β in BETAS:
        axis.plot([], [], "o", ms=3, color=COLORS[β], label=rf"$\beta={β:g}$")

    for β in sorted(BETAS):                  # increasing β: the largest is drawn last, on top
        chains = stored_chains(β)
        if chains:
            measured = np.mean([np.mean(chain["gains"], axis=0) for chain in chains], axis=0)
            axis.plot(test_gains.ravel(), measured.ravel(), ".", ms=1.0, color=COLORS[β], alpha=0.4,
                      rasterized=True)


    low, high = test_gains.min(), test_gains.max()
    axis.plot([low, high], [low, high], "k-", lw=0.5)
    axis.legend(loc="upper left", fontsize=6.5, handletextpad=0.2)
    axis.set_xlabel(r"prior gain $\phi_1$")
    axis.set_ylabel("measured gain")


def draw_spectrum(axis, prior_gain: float) -> None:
    """(b) sampled spectra of the effective recurrent matrix, bulk edge, finite-width theory rings and teacher poles."""
    radius = prior_gain
    for β in sorted(BETAS):                  # increasing β: the largest is drawn last, on top
        chains = stored_chains(β)
        if not chains:
            continue

        λ_J = np.concatenate([np.ravel(chain["λ_J"][-SPECTRUM_RECORDS:]) for chain in chains])
        coupling = prior_gain * λ_J                    # the gain of the circle and the rings, not the measured one
        outlier = np.abs(λ_J) > OUTLIER
        axis.plot(coupling.real, coupling.imag, ".", ms=0.8, color=COLORS[β], alpha=0.4, rasterized=True)
        axis.plot(coupling.real[outlier], coupling.imag[outlier], "o", ms=2.6, color=COLORS[β], mec="none",
                  alpha=0.8, zorder=4)
        radius = max(radius, np.abs(coupling).max())

    angle = np.linspace(0, 2 * np.pi, 200)
    axis.plot(prior_gain * np.cos(angle), prior_gain * np.sin(angle), color="0.6", lw=0.5)
    theory = runs.stored_finite_width(config(BETAS[-1]))                     # computed in __main__, not here
    learned = np.zeros(0, complex)
    if theory is None:
        axis.text(0.5, 0.03, "theory rings: run the script", transform=axis.transAxes, ha="center", fontsize=6,
                  color="0.4")
    else:
        learned = prior_gain * np.array(observables.half_plane_means(np.asarray(theory["λ_J"]), OUTLIER))
        learned = learned[np.isfinite(learned)]
        axis.plot(learned.real, learned.imag, "o", mfc="none", mec="k", ms=5, mew=0.8, zorder=6)

    poles = observables.teacher_eigenvalues("smooth", BASE)
    axis.plot(poles.real, poles.imag, "+", color="C3", ms=13, mew=1.1, zorder=9)
    limit = 1.12 * max(radius, np.abs(learned).max(initial=0.0), np.abs(poles).max())
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_aspect("equal")
    handles = [Line2D([], [], ls="none", marker="o", color="0.3", mec="none", ms=3),
               Line2D([], [], ls="none", marker="o", mfc="none", mec="k", ms=5, mew=0.8),
               Line2D([], [], ls="none", marker="+", color="C3", ms=8, mew=1.1)]
    axis.legend(handles, ["sampled", "theory", "teacher poles"], fontsize=5.8,
                loc="lower right", frameon=False, handlelength=1.0, borderaxespad=0.1, labelspacing=0.3)
    axis.set_xlabel(r"Re $\bar\phi_1\lambda_J$")                  # gain-rescaled spectrum
    axis.set_ylabel(r"Im $\bar\phi_1\lambda_J$", labelpad=0)


def activity_traces(statistics: equivalence.PriorStatistics) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """φ(h_i(t)) of the three most variable neurons of the kept network, and the equivalent network's mean and s.d.

    None until chain 0 at the largest β in BETAS has been run with keep_final.
    """
    weights = runs.final_weights(next(job for job in chain_jobs() if job.config.β == BETAS[-1] and job.c == 0))
    if weights is None:
        return None

    data, p = runs.load_data(BASE), BASE.P                          # the first test sequence, row P of the statistics
    ξ = data.ξ_test[:1]
    activity = np.asarray(network.φ(network.activities(weights, ξ, BASE), BASE.units))[0]          # (T, N)
    keys = jax.random.split(jax.random.PRNGKey(5), N_DRAWS)
    ρ = jax.vmap(lambda key: equivalence.residual_draws(key, statistics.K_res[p, :, p, :], BASE.N))(keys)
    repeat = lambda x: jnp.repeat(x[None], N_DRAWS, axis=0)
    equivalent = equivalence.equivalent_activities(weights, repeat(ξ[0]), repeat(statistics.φ0[p]),
                                               repeat(statistics.φ1[p]), ρ, BASE)                # (N_DRAWS, T, N)
    shown = np.argsort(-activity.var(axis=0))[:len(NEURON_COLORS)]
    return activity[:, shown], np.asarray(equivalent.mean(axis=0))[:, shown], np.asarray(equivalent.std(axis=0))[:, shown]


def draw_activities(axis, statistics: equivalence.PriorStatistics) -> None:
    """(c) activities of the erf network and of its Gaussian-equivalent network against τ = (t - 1) Δt."""
    τ = BASE.dt * np.arange(BASE.T)
    axis.set_xlim(0, τ[-1])
    axis.set_xlabel(r"time $\tau$")
    axis.set_ylabel(r"$\phi(h_i(\tau))$", labelpad=1)
    traces = activity_traces(statistics)
    if traces is None:
        axis.text(0.5, 0.5, "needs --sample", transform=axis.transAxes, ha="center", fontsize=6.5, color="0.4")
        return

    activity, mean, sd = traces
    for j, color in enumerate(NEURON_COLORS):
        axis.fill_between(τ, mean[:, j] - sd[:, j], mean[:, j] + sd[:, j], color=color, alpha=0.18, lw=0)
        axis.plot(τ, mean[:, j], "--", color=color, lw=0.9)
        axis.plot(τ, activity[:, j], "-", color=color, lw=1.1)

    axis.axhline(0, color="0.85", lw=0.4, zorder=0)
    limit = 1.6 * max(np.abs(activity).max(), (np.abs(mean) + sd).max())
    axis.set_ylim(-limit, limit)
    axis.plot([], [], "k-", lw=1.1, label="erf network")
    axis.plot([], [], "k--", lw=0.9, label="Gaussian-equivalent network")
    axis.legend(fontsize=6.5, loc="lower left", handlelength=1.6)


def plot() -> None:
    """One row of three panels."""
    style.use_paper_style()
    statistics = prior_statistics()
    test_gains = np.asarray(statistics.φ1[BASE.P:])                                                 # (P_test, T)
    figure, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
    draw_gains(axes[0], test_gains)
    draw_spectrum(axes[1], float(test_gains.mean()))
    draw_activities(axes[2], statistics)
    titles = ("(a) gains", r"(b) spectrum of $\bar\phi_1J/\sqrt{N}$", "(c) activities")
    for axis, title in zip(axes, titles):
        axis.set_title(title, loc="left", fontsize=8)

    figure.tight_layout()
    figure.savefig(style.output_path(FILENAME), dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", action="store_true", help="run the missing HMC chains")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (JAX: keep 1 on a shared CPU)")
    runs.add_job_options(parser)
    arguments = parser.parse_args()
    if runs.run_job_option(arguments, chain_jobs(), "fig07"):
        raise SystemExit

    runs.run_parallel(runs.theory_point, [config(β) for β in BETAS], arguments.workers)
    runs.finite_width_spectrum(config(BETAS[-1]), gaussian_equivalence=True)          # the rings of panel (b)
    if arguments.sample:
        runs.sample(chain_jobs(), arguments)

    plot()
    print(f"saved {style.output_path(FILENAME)}")
