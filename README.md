# rnnbayes

Bayesian (Gibbs) learning in recurrent networks with P ∝ N training sequences: simulation of the full network (HMC,
MALA) and the forward–backward mean-field theory (saddle point on the T×T kernel Q). The figure scripts regenerate
every result figure of the paper "How recurrent networks learn from many patterns: a forward–backward dynamical
mean-field theory", with the symbols and parameters of the paper.

## Layout

```
rnnbayes/          the package
  __init__.py        double precision for JAX; module list
  config.py          Config: the settings of one run
  tasks.py           inputs and teachers
  network.py         the network: outputs, energy, gradient
  kernel.py          Arnoldi coordinates, kernel Q(θ), prior and rate
  equivalence.py     nonlinear units: the fixed-data Gaussian-equivalence kernel
  theory.py          the saddle point and the GP prediction
  samplers.py        MALA and HMC
  observables.py     errors, spectra, outliers, finite-width theory spectra (rings and contours)
  threshold.py       large-N limits of the learning threshold (Fig. 5)
  store.py           results on disk, keyed by Config
figures/           one script per result figure of the paper, runs.py (shared runs and HMC chains), style.py,
                   merge_jobs.py (cluster jobs)
tests/             pytest suite (tolerances in each test)
data/              get_mnist.py: downloads MNIST (SHA-256 checked), needed only for the sequential-MNIST panels
results/           cache of theory points and HMC chains (folder results/, or $RNNBAYES_RESULTS)
output/            the figure PDFs (created by the scripts)
```

## Figures

| Figure | script | PDF |
|---|---|---|
| 2 task examples | `figures/fig02_task_examples.py` | `task_schematic.pdf` |
| 3 self-consistency of the kernel | `figures/fig03_self_consistency.py` | `selfcons.pdf` |
| 4 what the networks learn | `figures/fig04_what_networks_learn.py` | `tasks_b500.pdf` |
| 5 learning threshold | `figures/fig05_threshold.py` | `threshold_main_b500.pdf` |
| 7 equivalent networks | `figures/fig07_equivalent_networks.py` | `secV_equiv_smooth_dt0.5_in0.575.pdf` |
| 8 nonlinear networks | `figures/fig08_nonlinear_networks.py` | `gep_dense_b100.pdf` |
| 11 posterior mean | `figures/fig11_posterior_mean.py` (uses the chains of Fig. 8) | `gep_dense_b100_postmean.pdf` |
| 12 continuum limit | `figures/fig12_continuum_limit.py` | `ct_pulse.pdf` |

Figures 1, 6, 9 and 10 are drawings and are not part of this code. Each script's docstring states the panels, the
settings, the runs it needs and their cost.

## Use

From this folder (the repository root):

```bash
pip install -r requirements.txt
python -m pytest -q                                               # tests
python data/get_mnist.py                                          # only for the MNIST panels (Figs. 2, 4, 8, 11)
JAX_PLATFORMS=cpu python -m figures.fig04_what_networks_learn # theory, then the figure from what is stored
JAX_PLATFORMS=cpu python -m figures.fig04_what_networks_learn --sample   # also run the missing HMC chains
```

Every script computes what is missing, stores it in `results/` and draws the figure in `output/`; a second run only
draws. Panels whose runs are missing say so. Fig. 4 also has `--plot-only` (draw what is stored, list what is missing).

The package runs on the CPU unless `JAX_PLATFORMS` names a GPU, even when a GPU plugin is installed (`JAX_PLATFORMS=cpu`
is the setting used for the paper's theory). JAX linear algebra slows down about 200-fold when several jobs share the
CPU: run heavy jobs one at a time, with `--workers 1` (the default).

### GPUs

| Platform | Install | Run with | Precision |
|---|---|---|---|
| CPU | `pip install -r requirements.txt` | nothing (or `JAX_PLATFORMS=cpu`) | float64 |
| NVIDIA (CUDA) | `pip install -e ".[cuda]"` | `JAX_PLATFORMS=cuda` | float64; `--float32` optional |
| Apple (MPS) | `pip install -e ".[mps]"` | `JAX_PLATFORMS=mps` | float32 only |

Check a GPU with its tests (left out of a plain `pytest`, skipped where the GPU does not answer):

```bash
JAX_PLATFORMS=cpu python -m pytest -q          # everything else, on the CPU
python -m pytest -q -m cuda                    # NVIDIA: theory equals the CPU's, float64 chains run (on a GPU node)
python -m pytest -q -m mps                     # Apple: theory refuses, float32 chains run (~2 min)
```

CUDA runs everything, theory and sampling. Consumer cards (GeForce) are much slower in float64 than data-centre cards
(A100, H100); on them `--float32` can pay off.

Apple GPUs have no float64. On `JAX_PLATFORMS=mps` every array is single precision, so the theory refuses to run and
only HMC chains with `--float32` can be sampled (MALA, used by Fig. 3, needs float64). Compute the theory on the CPU
first, then sample on the GPU, one job at a time, and merge:

```bash
python -m figures.fig08_nonlinear_networks                                      # CPU: theory, stored
JAX_PLATFORMS=mps python -m figures.fig08_nonlinear_networks --float32 --batch-chains --list-jobs
JAX_PLATFORMS=mps python -m figures.fig08_nonlinear_networks --float32 --batch-chains --job 0
python -m figures.merge_jobs                                                        # CPU: merge, then draw
python -m figures.fig08_nonlinear_networks
```

`--job` stops after its chains, before any theory or drawing, so it is the way to sample on MPS. On an M-series Mac
the GPU is not faster than the CPU for these network sizes (N = 200: about 2.5 times slower per HMC step, measured
with jax-mps 0.11.1); it is there so that the code runs on any machine. Each stored chain records the platform it ran
on (`platform`).

### Sampling on a cluster

The sampling campaigns are long (hours per chain, costs in each docstring). Figures 2, 3, 4, 7, 8 and 12 split them into
independent chains:

```bash
python -m figures.fig08_nonlinear_networks --list-jobs       # the numbered chains
python -m figures.fig08_nonlinear_networks --job 17          # one chain, e.g. one task of a job array,
                                                                  # written to results/jobs/<figure>_17/
python -m figures.merge_jobs                                      # merge the finished jobs into results/
python -m figures.fig08_nonlinear_networks                    # draw
```

Two options change how the chains run, not what they sample (give the same options to `--list-jobs` and `--job`):

- `--batch-chains` runs the four chains of each training set together on one device (vectorized; the same chains up
  to rounding). With it, `--job i` runs training set i.
- `--float32` samples in single precision, for GPUs that are slow in double precision; the theory stays in float64.
  These chains are marked in the stored settings and are used by the figures like the others.

On GPUs, install JAX with CUDA support and set `XLA_PYTHON_CLIENT_PREALLOCATE=false` when several jobs share a card.

## License

MIT (see LICENSE).
