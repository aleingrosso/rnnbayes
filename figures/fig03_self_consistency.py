"""Fig. 3 (fig:selfcons, selfcons.pdf): learning in a linear network: backward covariance, backward trajectories, predictions.

Linear network, inputs at every step, teacher filter c_k = 1.5 exp(-k Δt/2) sin(2 k Δt) (task "sine"),
T = 16, leak a = 0.75 (Δt = 0.25), N = N0 = 100, P = 60 (α = 0.6), β = 100, g = 0.9. One column, three panels:
    (a) the backward covariance Q0 of the random network (θ = 0) and the learned backward covariance Q at the saddle point, on one colour scale,
        with a colour bar.
    (b) backward trajectories w_ik against the lag k Δt, in untrained (prior, grey) and trained (posterior, orange)
        networks: ± sqrt of the diagonal of Q0 and Q (lines and bands), the root mean square over neurons of sampled
        networks (circles) and three neurons of one sampled network (thin lines).
    (c) outputs on a test pulse ξ0 at the first step, untrained (grey): prior N(0, |ξ0|^2 Q0), and trained (orange):
        posterior predictive at Q (theory.weight_space_posterior), mean (line) and ± one s.d. (band); mean ± s.d.
        over sampled networks (circles with bars); the teacher c_k u⋆ . ξ0 (dashed). ξ0 is, among 200 draws with the
        training normalization, the one with the largest |u⋆ . ξ0|.
"Sampled networks" are random networks (prior draws, computed here in a second) for the prior, and MALA chains of the
full network at the same β for the posterior, as in the paper (App. F): 8 chains in two batches of 4 (each 2 MAP +
2 prior starts; runs.MALA_STARTS_FIG3), 480000 iterations, burn-in 160000, a record every 3200 iterations (100 per
chain), step size adapted every 100 iterations toward acceptance 0.57, pooled; they record the backward covariance and the outputs
on ξ0, and the last network of chain 0 is kept for the three neurons. Until the chains are run (--sample) the
posterior circles and thin lines are missing and the panels say so.

Data and teacher as drawn (Config.teacher_norm = "drawn": one generator from seed 0 for the
training inputs and then u⋆, |u⋆|^2 as drawn; tasks.make_data). The backward covariance shown is the minimum of the free energy
found by theory.solve (3 starts that agree).

Runs (M3 Ultra, CPU): theory 1 point, 3 starts, ~15 s; cached in results ("theory"). Sampling only with
--sample, 8 MALA chains of 480000 iterations.
Run from the repository root:
    JAX_PLATFORMS=cpu python -m figures.fig03_self_consistency [--sample] [--workers 1]
Output: output/selfcons.pdf.
"""
import argparse
from typing import NamedTuple

import jax
import jax.numpy as jnp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rnnbayes import backward, network, observables, tasks, theory  # noqa: E402
from rnnbayes.config import Config  # noqa: E402
from figures import runs  # noqa: E402
from figures.style import output_path, use_paper_style  # noqa: E402

CONFIG = Config(N=100, P=60, T=16, g=0.9, dt=0.25, β=100.0, task="sine", teacher_norm="drawn")
N_STARTS = 3
MALA_STEPS, MALA_RECORD_EVERY = 480000, 3200     # burn-in 160000, then 100 records per chain
N_TRACES = 3                    # neurons drawn as thin lines in (b), per distribution
N_PRIOR_NETWORKS = 200          # random networks for the prior circles
N_CANDIDATES = 200              # random test pulses, the one most aligned with the teacher is shown
PRIOR, POSTERIOR = "0.55", "#d35400"
HEIGHT = 5.2                    # figure height in inches (one column, 3.4 wide)


def backward_covariances() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q0 and Q (T, T), and the factor R (T, T) with Q = R R^T."""
    θ = jnp.asarray(runs.theory_point(CONFIG, n_starts=N_STARTS)["θ"])
    R0, R = (np.asarray(backward.covariance_factor(x, CONFIG)) for x in (jnp.zeros_like(θ), θ))
    return R0 @ R0.T, R @ R.T, R


def test_pulse() -> np.ndarray:
    """(T, N0) input with ξ0 at t = 1: the draw (variance 1/N0 per entry) with the largest |u⋆ . ξ0| among candidates."""
    N0 = CONFIG.input_dimension
    candidates = np.random.default_rng(12345).standard_normal((N_CANDIDATES, N0)) / np.sqrt(N0)
    pulse = np.zeros((CONFIG.T, N0))
    pulse[0] = candidates[np.argmax(np.abs(candidates @ teacher()))]
    return pulse


def teacher() -> np.ndarray:
    """(N0,) the teacher vector u⋆ of the training data."""
    return runs.load_data(CONFIG).u


def chain_jobs() -> list[runs.ChainJob]:
    """The 8 MALA posterior chains: backward covariance and outputs on the test pulse at every record, the last network kept."""
    probe = test_pulse()[None]
    return [runs.ChainJob(CONFIG, c, MALA_STEPS, with_backward_covariance=True, probe=probe, keep_final=True, sampler="mala",
                          start=start, record_every=MALA_RECORD_EVERY)
            for c, start in enumerate(runs.MALA_STARTS_FIG3)]


def posterior_outputs(R: np.ndarray, pulse: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Posterior predictive mean (T,) and covariance (T, T) of the outputs on the test pulse at the learned backward covariance."""
    data = runs.load_data(CONFIG)
    moments = theory.linear_moments(jnp.asarray(data.ξ), jnp.asarray(data.y))
    mean, covariance = theory.weight_space_posterior(jnp.asarray(R), moments, jnp.asarray(pulse[None]), CONFIG.β)
    return np.asarray(mean), np.asarray(covariance)


class Sampled(NamedTuple):
    """What the sampled networks give: mean backward covariance (T, T), outputs on the pulse (n, T), readouts of one network (T, N)."""

    Q: np.ndarray
    outputs: np.ndarray
    readouts: np.ndarray | None


def prior_networks(pulse: np.ndarray) -> Sampled:
    """N_PRIOR_NETWORKS random networks: their mean backward covariance, outputs on the pulse, and the readouts of the first."""
    keys = jax.random.split(jax.random.PRNGKey(7), N_PRIOR_NETWORKS)
    draws = [network.prior_weights(key, CONFIG.N, CONFIG.input_dimension) for key in keys]
    Q = np.mean([np.asarray(observables.network_backward_covariance(w, CONFIG)) for w in draws], axis=0)
    outputs = np.array([np.asarray(network.outputs(w, jnp.asarray(pulse[None]), CONFIG))[0] for w in draws])
    return Sampled(Q, outputs, np.asarray(network.backward_readouts(draws[0], CONFIG)))


def posterior_networks() -> Sampled | None:
    """The stored posterior chains: mean backward covariance, outputs on the pulse, readouts of the last network of chain 0.

    None until all chains of chain_jobs() have been run (--sample).
    """
    jobs = chain_jobs()
    chains = runs.stored_job_chains(jobs)
    if len(chains) < len(jobs):
        return None

    Q = np.mean(np.concatenate([np.asarray(chain["Q"]) for chain in chains]), axis=0)
    outputs = np.concatenate([np.asarray(chain["probe_outputs"])[:, 0] for chain in chains])
    last = runs.final_weights(chain_jobs()[0])
    return Sampled(Q, outputs, None if last is None else np.asarray(network.backward_readouts(last, CONFIG)))


def draw_backward_covariances(figure, Q0: np.ndarray, Q: np.ndarray, top: float) -> float:
    """(a) the two backward covariances as images on one zero-centred diverging scale (Q has negative entries), and a colour bar;
    returns the bottom of the images."""
    largest = max(np.abs(Q0).max(), np.abs(Q).max())
    ticks = [0, 5, 10, 15]
    left, right, gap = 0.10, 0.86, 0.035
    width = (right - left - gap) / 2
    height = width * 3.4 / HEIGHT                                 # square images
    panels = [(Q0, r"random network $Q_0$", PRIOR), (Q, r"learned $Q$, theory", POSTERIOR)]
    for n, (matrix, label, color) in enumerate(panels):
        axis = figure.add_axes([left + n * (width + gap), top - height, width, height])
        image = axis.imshow(matrix, cmap="RdBu_r", vmin=-largest, vmax=largest)
        axis.set_xticks(ticks, [str(k) for k in ticks], fontsize=5.5)
        axis.set_yticks(ticks, [str(k) for k in ticks] if n == 0 else [], fontsize=5.5)
        axis.tick_params(length=0, pad=1)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)

        axis.set_title(label, fontsize=6.3, pad=2, color=color)
        axis.set_xlabel("$k'$", fontsize=6.5, labelpad=0)
        if n == 0:
            axis.set_ylabel("$k$", fontsize=6.5, labelpad=2, rotation=0, va="center")

    bar = figure.add_axes([right + 0.02, top - height, 0.025, height])
    figure.colorbar(image, cax=bar)
    bar.tick_params(labelsize=5.5, length=2, pad=1)
    return top - height


def draw_trajectories(axis, Q0: np.ndarray, Q: np.ndarray, prior: Sampled, posterior: Sampled | None) -> None:
    """(b) ± sqrt(diag) of Q0 and Q, RMS over neurons of sampled networks, three neurons of one sampled network."""
    lag = CONFIG.dt * np.arange(CONFIG.T)
    rng = np.random.default_rng(4)
    for matrix, sampled, color, label in [(Q0, prior, PRIOR, "untrained, theory"), (Q, posterior, POSTERIOR, "trained, theory")]:
        spread = np.sqrt(np.diag(matrix))
        axis.fill_between(lag, -spread, spread, color=color, alpha=0.10, lw=0)
        axis.plot(lag, spread, color=color, lw=1.0, label=label)
        axis.plot(lag, -spread, color=color, lw=1.0)
        if sampled is None:
            continue

        if sampled.readouts is not None:
            for i in rng.choice(CONFIG.N, N_TRACES, replace=False):
                axis.plot(lag, sampled.readouts[:, i], color=color, lw=0.5, alpha=0.55)

        rms = np.sqrt(np.diag(sampled.Q))
        for sign in (1, -1):
            axis.plot(lag, sign * rms, "o", ms=2.4, color=color, mfc="white", mew=0.7)

    axis.plot([], [], "o", ms=2.4, color="0.3", mfc="white", mew=0.7, label="sampled networks")
    axis.legend(fontsize=6, loc="upper right", handlelength=1.4, borderaxespad=0.2, ncol=3, columnspacing=0.9)
    axis.set_ylim(-2.0, 1.55)
    axis.tick_params(labelsize=6)
    axis.set_xlabel(r"lag $k\Delta t$", fontsize=7, labelpad=1)
    axis.set_ylabel(r"$w_{ik}$", fontsize=7, labelpad=1)


def draw_outputs(axis, Q0: np.ndarray, R: np.ndarray, prior: Sampled, posterior: Sampled | None) -> None:
    """(c) prior and posterior predictive outputs on the test pulse, sampled mean ± s.d., and the teacher."""
    τ = CONFIG.dt * np.arange(CONFIG.T)
    pulse = test_pulse()
    theory_prior = (np.zeros(CONFIG.T), np.sum(pulse[0] ** 2) * Q0)
    for (mean, covariance), sampled, color, label in [(theory_prior, prior, PRIOR, "untrained, theory"),
                                                      (posterior_outputs(R, pulse), posterior, POSTERIOR, "trained, theory")]:
        sd = np.sqrt(np.clip(np.diag(covariance), 0, None))
        axis.fill_between(τ, mean - sd, mean + sd, color=color, alpha=0.18, lw=0)
        axis.plot(τ, mean, color=color, lw=1.0, label=label)
        if sampled is not None:
            axis.errorbar(τ + 0.02, sampled.outputs.mean(axis=0), sampled.outputs.std(axis=0), fmt="o", ms=2.4,
                          color=color, mfc="white", mew=0.7, elinewidth=0.6, capsize=0)

    target = tasks.teacher_filter(CONFIG.task, CONFIG.T, CONFIG.dt) * (teacher() @ pulse[0])
    axis.plot(τ, target, "--", color="0.1", lw=0.9, label="teacher")
    axis.errorbar([], [], [], fmt="o", ms=2.4, color="0.3", mfc="white", mew=0.7, elinewidth=0.6,
                  label="sampled networks")
    axis.legend(fontsize=6, loc="lower right", handlelength=1.6, borderaxespad=0.2)
    axis.tick_params(labelsize=6)
    axis.set_xlabel(r"time $(t-1)\Delta t$", fontsize=7, labelpad=1)
    axis.set_ylabel(r"output $y(t)$", fontsize=7, labelpad=1)


def plot() -> None:
    """One column: (a) backward covariances, (b) backward trajectories, (c) outputs on a test pulse."""
    use_paper_style()
    Q0, Q, R = backward_covariances()
    prior, posterior = prior_networks(test_pulse()), posterior_networks()
    figure = plt.figure(figsize=(3.4, HEIGHT))
    scale = 3.55 / HEIGHT                                         # vertical spacings as in the 3.55-inch draft
    bottom_of_covariances = draw_backward_covariances(figure, Q0, Q, top=1 - 0.095 * scale)
    figure.text(0.01, 0.985, "(a)  backward covariances", fontsize=7.5, va="top")
    top, bottom, gap = bottom_of_covariances - 0.10 * scale, 0.095 * scale, 0.15 * scale
    height = (top - bottom - gap) / 2
    titles = ("(b)  backward trajectories", "(c)  outputs on a test pulse")
    for n, title in enumerate(titles):
        y0 = top - (n + 1) * height - n * gap
        axis = figure.add_axes([0.13, y0, 0.84, height])
        figure.text(0.01, y0 + height + 0.045 * scale, title, fontsize=7.5, va="top")
        if n == 0:
            draw_trajectories(axis, Q0, Q, prior, posterior)
        else:
            draw_outputs(axis, Q0, R, prior, posterior)

        if posterior is None:
            axis.text(0.01, 0.02, "posterior samples: needs --sample", transform=axis.transAxes, fontsize=5.5,
                      color="0.45", va="bottom")

    path = output_path("selfcons.pdf")
    figure.savefig(path)
    plt.close(figure)
    print(f"saved {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", action="store_true", help="run the missing MALA chains")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (JAX: keep 1 on a shared CPU)")
    runs.add_job_options(parser)
    arguments = parser.parse_args()
    if runs.run_job_option(arguments, chain_jobs(), "fig03"):
        raise SystemExit

    if arguments.sample:
        runs.sample(chain_jobs(), arguments)

    plot()
