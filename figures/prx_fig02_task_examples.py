"""PRX Fig. 2 (fig:taskschem, task_schematic.pdf): tasks and example predictions, one row of four tasks.

One column per task. Top: the network, its input sequence (single pulse: only the first step carries an input) and the
teacher's impulse response c_k (stems; sequential MNIST: the target in words); only erf units would be tagged after the
title, and all four panels are linear. Bottom: the first training sequence, with the input projected along the teacher
direction (grey bars above the panel, on their own scale: u⋆ . ξ(t); none for MNIST), the target (line; MNIST: a bar
at the last step, the only observed step) and the outputs of trained networks sampled at β = 500 (mean ± s.d. over
the records of one chain, as the caption says).
    (a) damped oscillation applied to a single pulse, c_k = 0.85^k cos(πk/2) (PRX Table I), N = 100, T = 4, α = 1,
        g = 0.9, teacher as drawn
    (b) sequential MNIST, N = 100, N0 = 98, T = 4, α = 0.5, g = 0.9 (images of 0 and 1 pooled to 28 x 14 pixels,
        shown in four blocks of seven rows, label ±1 as target at the last step only, PRX App. D.1)
    (c) delayed recall, (d) leaky integration: N = 200, T = 8, α = 4, g = 0.5 and 0.4 (Fig. 4's training sets,
        teacher |u|^2 = N0)

No theory. Each panel shows ONE chain, chain 0 of runs.py (MAP start, 12000 HMC iterations), one MAP-started chain per panel; the chains record the outputs on the first training sequence
at every record. (c), (d) are chain 0 of Fig. 4's runs (the tasks at α = 4, set 0); (a) and (b) are their own runs
(Fig. 4 has the pulse at α = 2, N = 200 and MNIST at β = 100).

Runs: sampling only with --sample: (a), (b) ~0.03 s per iteration, ~6 min each; the others are Fig. 4's chains.
Panel (b) needs data/mnist.pkl.gz.

Run from the repository root:
    JAX_PLATFORMS=cpu python -m figures.prx_fig02_task_examples [--sample] [--workers 1]
Output: output/task_schematic.pdf.
"""
import argparse
from typing import NamedTuple

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (after the backend is chosen)
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

from rnnbayes import tasks  # noqa: E402
from rnnbayes.config import Config  # noqa: E402
from figures import prx_fig04_what_networks_learn as fig4  # noqa: E402  (the chains of the T = 8 tasks)
from figures import runs  # noqa: E402
from figures import style  # noqa: E402

β = 500.0
FILENAME = "task_schematic.pdf"
INPUT_COLOR = "0.62"       # grey bars: never confused with the outputs


class Panel(NamedTuple):
    """One column: its run, title, the text of the schematic and the colour."""

    config: Config
    title: str
    input_text: str
    target_text: str
    color: str


CHAIN = 0                  # the one chain shown in each panel: chain 0 of runs.CHAIN_STARTS, a MAP start


def structured(units: str, task: str, α: float = 1.0) -> Config:
    """The runs at T = 4: N = 100, g = 0.9, teacher as drawn; the cosine filter damped by 0.85 per step (PRX Table I);
    sequential MNIST: N0 = 98, labels, observed at the last step only (App. D.1)."""
    mnist = task == "mnist"
    return Config(N=100, N0=98 if mnist else None, P=int(round(α * 100)), T=4, g=0.9, β=β, units=units, task=task,
                  teacher_norm="unit" if mnist else "drawn",
                  observed="last" if mnist else "all")


def temporal(task: str, g: float) -> Config:
    """The runs at T = 8: Fig. 4's configuration at α = 4, set 0."""
    curve = next(curve for curve in fig4.TASK_CURVES if (curve.task, curve.g) == (task, g))
    return fig4.config(curve, 4.0, 0)


EVERY_STEP = r"$\xi(t)$, $t=1..T$"
PANELS = [
    Panel(structured("lin", "pulse"), "single pulse", r"pulse $\xi(1)$ only", "", "C0"),
    Panel(structured("lin", "mnist", α=0.5), "sequential MNIST", "7-row blocks\nof the image",
          "label $\\pm1$\nat the last step", "C5"),
    Panel(temporal("delay", 0.5), "delayed recall", EVERY_STEP, "", "C1"),
    Panel(temporal("leak", 0.4), "leaky integration", EVERY_STEP, "", "C4"),
]


def available(panel: Panel) -> bool:
    """Whether the data of a panel can be built (MNIST needs its file)."""
    return panel.config.task != "mnist" or runs.mnist_available()


def chain_jobs(panels: list[Panel]) -> list[runs.ChainJob]:
    """The one chain of every available panel; a chain Fig. 4 also needs is Fig. 4's own job (with its spectra), so
    running it here runs it for both and it is never run twice."""
    shared = {(job.config.key(), job.c): job for job in fig4.chain_jobs(fig4.COLUMNS)}
    jobs = [runs.ChainJob(panel.config, CHAIN) for panel in panels if available(panel)]
    return [shared.get((job.config.key(), job.c), job) for job in jobs]


def own_chain_jobs(panels: list[Panel]) -> list[runs.ChainJob]:
    """The chains of these panels that are not Fig. 4's: the cluster jobs of the figure (no chain is run twice)."""
    shared = {(job.config.key(), job.c) for job in fig4.chain_jobs(fig4.COLUMNS)}
    return [job for job in chain_jobs(panels) if (job.config.key(), job.c) not in shared]


def draw_input_stack(axis, config: Config, data: tasks.Data | None) -> None:
    """The input sequence: boxes (T > 4: the first two, an ellipsis and the last), or the MNIST row blocks."""
    if config.task == "mnist":
        image = None if data is None else runs.mnist_training_images(config)[0]   # raw pixels, one grey scale
        for t in range(config.T):
            top = 4.3 - 0.72 * t
            if image is None:                                        # no image file: empty blocks
                axis.add_patch(Rectangle((0.75, top - 0.6), 1.6, 0.6, fc="white", ec="0.7", lw=0.5))
            else:
                axis.imshow(image[t].reshape(7, 14), cmap="Greys", vmin=0.0, vmax=1.0,
                            extent=(0.75, 2.35, top - 0.6, top), aspect="auto", interpolation="nearest")

            axis.text(0.45, top - 0.3, f"$t{{=}}{t + 1}$", ha="center", va="center", fontsize=6.5, color="0.35")

        return

    long = config.T > 4
    for box in range(4):
        if long and box == 2:
            axis.plot([1.23, 1.35, 1.47], [3.0, 3.0, 3.0], "o", ms=1.3, color="0.35", mec="none")
            continue

        on = box == 0 or config.task not in tasks.PULSE_TASKS
        axis.add_patch(Rectangle((0.3 + 0.45 * box, 2.0), 0.3, 2.0, fc="0.75" if on else "white",
                                 ec="0.4" if on else "0.7", lw=0.5, ls="-" if on else (0, (2, 1.5))))

    if long:
        for box, label in ((0, "$1$"), (3, "$T$")):
            axis.text(0.45 + 0.45 * box, 1.75, label, ha="center", va="top", fontsize=7, color="0.35")


def draw_network(axis, color: str) -> None:
    """Input weights U, a recurrent network J of six units, readout V."""
    axis.add_patch(FancyArrowPatch((2.4, 3.0), (3.6, 3.0), arrowstyle="-|>", mutation_scale=7, lw=0.8, color="0.3"))
    axis.text(3.0, 3.25, "$U$", ha="center", fontsize=8)
    axis.add_patch(FancyBboxPatch((3.7, 1.95), 2.2, 2.1, boxstyle="round,pad=0.05,rounding_size=0.45",
                                  fc=to_rgba(color, 0.10), ec=to_rgba(color, 0.6), lw=0.8))
    angle = np.linspace(0, 2 * np.pi, 6, endpoint=False) + 0.3
    x, y = 4.8 + 0.72 * np.cos(angle), 3.0 + 0.62 * np.sin(angle)
    for i, j in ((0, 2), (1, 4), (3, 0), (2, 5), (4, 1), (5, 3)):
        axis.add_patch(FancyArrowPatch((x[i], y[i]), (x[j], y[j]), connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                                       mutation_scale=3.5, lw=0.45, color=to_rgba(color, 0.7), shrinkA=2.5, shrinkB=2.5))

    axis.plot(x, y, "o", ms=3.4, mfc="white", mec=color, mew=0.8, zorder=5)
    axis.text(5.95, 4.05, "$J$", ha="left", va="bottom", fontsize=8, color=color)
    axis.add_patch(FancyArrowPatch((6.0, 3.0), (7.2, 3.0), arrowstyle="-|>", mutation_scale=7, lw=0.8, color="0.3"))
    axis.text(6.6, 3.25, "$V$", ha="center", fontsize=8)
    axis.text(7.35, 3.0, "$y(t)$", va="center", fontsize=8.5)


def draw_teacher_filter(axis, config: Config, color: str) -> None:
    """The teacher's impulse response c_k, k = 0..T-1, as stems below the network."""
    c = tasks.teacher_filter(config.task, config.T, config.dt, config.teacher_damping)
    stems = axis.inset_axes([3.6, 0.0, 3.6, 1.5], transform=axis.transData)
    k, largest = np.arange(config.T), np.max(np.abs(c))
    stems.axhline(0, color="0.6", lw=0.5)
    stems.vlines(k, 0, c, color=color, lw=1.2)
    stems.plot(k, c, "o", color=color, ms=2.2)
    stems.set_ylim(-1.25 * largest, 1.25 * largest)
    stems.set_xlim(-0.6, config.T - 0.4)
    stems.axis("off")
    stems.text(-0.06, 0.5, "teacher $c_k$", transform=stems.transAxes, ha="right", va="center", fontsize=7.5,
               color="0.25")


def draw_schematic(axis, panel: Panel, data: tasks.Data | None) -> None:
    """Top: input sequence -> network -> output, with the teacher filter (or, for MNIST, the target in words)."""
    axis.set_xlim(0, 10)
    axis.set_ylim(-0.2, 6.9)
    axis.axis("off")
    draw_input_stack(axis, panel.config, data)
    axis.text(1.3, 4.45 if panel.config.task == "mnist" else 4.3, panel.input_text, ha="center", va="bottom",
              fontsize=7.5)
    draw_network(axis, panel.color)
    if panel.config.task == "mnist":
        axis.text(5.0, 1.75, panel.target_text, ha="center", va="top", fontsize=7.5, color="0.15", linespacing=1.15)
    else:
        draw_teacher_filter(axis, panel.config, panel.color)


def draw_example(axis, panel: Panel, data: tasks.Data | None, label_drive: bool) -> None:
    """Bottom: target and trained networks' outputs on the first training sequence, the input along the teacher
    direction as grey bars above (MNIST: no bars, the target only at its observed last step)."""
    t = np.arange(1, panel.config.T + 1)
    axis.set_xticks(t)
    axis.set_xlim(0.5, panel.config.T + 0.5)
    axis.set_xlabel("$t$", labelpad=1)
    axis.tick_params(labelsize=6.5)
    if data is None:
        axis.text(0.5, 0.5, "needs\ndata/mnist.pkl.gz", transform=axis.transAxes, ha="center", fontsize=6.5,
                  color="0.4")
        return

    axis.axhline(0, color="0.85", lw=0.4, zorder=1)
    if panel.config.observed == "last":
        axis.plot(t[-1:], data.y[0][-1:], "_", color="k", ms=9, mew=1.4, zorder=4, label="_nolegend_")
    else:
        axis.plot(t, data.y[0], "-", color="k", lw=1.0, zorder=2, label=r"target $y^\star(t)$")
    chains = runs.stored_job_chains([runs.ChainJob(panel.config, CHAIN)])
    if chains:
        outputs = np.asarray(chains[0]["first_training_outputs"])                                        # (records, T)
        axis.errorbar(t, outputs.mean(axis=0), yerr=outputs.std(axis=0), fmt="o", color=panel.color, ms=3.4, lw=0.8,
                      capsize=0, zorder=3, label="trained networks")
    else:
        axis.text(0.5, 0.9, "needs --sample", transform=axis.transAxes, ha="center", fontsize=6, color="0.4")

    if data.drive is not None and panel.config.task != "mnist":
        draw_drive(axis, t, data.drive[0], "latent" if panel.config.task == "hm" else "input" if label_drive else "")


def draw_drive(axis, t: np.ndarray, drive: np.ndarray, label: str) -> None:
    """What the teacher reads, as grey bars above the panel on their own scale (no markers)."""
    stems = axis.inset_axes([0, 1.07, 1, 0.32], sharex=axis)
    scaled = drive / (np.max(np.abs(drive)) + 1e-12)
    stems.axhline(0, color="0.6", lw=0.5)
    stems.bar(t, scaled, width=0.32, color=INPUT_COLOR, lw=0)
    stems.set_ylim(-1.25, 1.25)
    stems.set_yticks([])
    stems.tick_params(labelbottom=False, bottom=False)
    for side in ("top", "right", "left", "bottom"):
        stems.spines[side].set_visible(False)

    if label:
        stems.text(-0.02, 0.5, label, transform=stems.transAxes, ha="right", va="center", fontsize=7.5, color="0.3")


def plot(panels: list[Panel] = PANELS, filename: str = FILENAME) -> None:
    """One row of four columns, each a schematic over an example."""
    style.use_paper_style()
    figure = plt.figure(figsize=(7.0, 3.15))
    grid = figure.add_gridspec(2, 4, height_ratios=[0.95, 0.8], hspace=0.42, wspace=0.35, left=0.065, right=0.99,
                               top=0.84, bottom=0.12)
    examples = []
    for j, panel in enumerate(panels):
        data = runs.load_data(panel.config) if available(panel) else None
        top, bottom = figure.add_subplot(grid[0, j]), figure.add_subplot(grid[1, j])
        draw_schematic(top, panel, data)
        draw_title(top, panel)
        top.text(-0.17, 1.04, f"({'abcd'[j]})", transform=top.transAxes, fontsize=8)
        draw_example(bottom, panel, data, label_drive=j == 0)
        if panel.config.task == "mnist":
            bottom.set_ylim(-1.3, 1.3)

        if j == 0:
            bottom.set_ylabel("output $y(t)$", labelpad=1)

        examples.append(bottom)

    handles, labels = examples[0].get_legend_handles_labels()
    handles, labels = [Patch(color=INPUT_COLOR, lw=0)] + handles, ["input along the teacher direction"] + labels
    figure.legend(handles, labels, loc="upper center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, 1.0))
    figure.savefig(style.output_path(filename))
    plt.close(figure)


def draw_title(axis, panel: Panel) -> None:
    """The task's name at the left of the panel; erf units tagged after it in grey (linear units are not tagged)."""
    title = axis.set_title(panel.title, fontsize=7.5, pad=2, loc="left", x=0.015)
    if panel.config.units != "erf":
        return

    axis.annotate("(erf)", xy=(1, 0), xycoords=title, xytext=(2, 1.2), textcoords="offset points", ha="left",
                  va="bottom", fontsize=6, color="0.4")


def parse_arguments(description: str) -> argparse.Namespace:
    """--sample, --workers and the cluster job options."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--sample", action="store_true", help="run the missing HMC chains (one per panel)")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes (JAX: keep 1 on a shared CPU)")
    runs.add_job_options(parser)
    return parser.parse_args()


def report(panels: list[Panel], filename: str) -> None:
    """Print where the figure was saved and which panels lack their sampled outputs."""
    print(f"saved {style.output_path(filename)}")
    missing = [panel.title for panel in panels
               if available(panel) and not runs.stored_job_chains([runs.ChainJob(panel.config, CHAIN)])]
    if missing:
        print(f"  missing: sampled outputs of {', '.join(missing)} (chains: --sample)")


if __name__ == "__main__":
    arguments = parse_arguments(__doc__.splitlines()[0])
    if runs.run_job_option(arguments, own_chain_jobs(PANELS), "fig02"):
        raise SystemExit

    if arguments.sample:
        runs.sample(chain_jobs(PANELS), arguments)

    plot()
    report(PANELS, FILENAME)
