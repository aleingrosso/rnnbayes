# rnnbayes

Bayesian (Gibbs) learning in recurrent networks with P ∝ N training sequences: simulation of the full network (HMC,
MALA) and the forward–backward mean-field theory (saddle point on the T×T backward covariance Q). The figure scripts regenerate
every result figure of the paper "How recurrent networks learn from many patterns: a forward–backward dynamical
mean-field theory", with the symbols and parameters of the paper.

## Layout

```
rnnbayes/          the package
  __init__.py        double precision for JAX; module list
  config.py          Config: the settings of one run
  tasks.py           inputs and teachers
  network.py         the network: outputs, energy, gradient
  backward.py        the backward covariance Q(θ) in Arnoldi coordinates, its prior and rate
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
results/           cache of theory points and HMC chains (created by the scripts, not in the repository)
output/            the figure PDFs (created by the scripts)
```

## Figures

| Figure | script | PDF |
|---|---|---|
| 2 task examples | `figures/fig02_task_examples.py` | `task_schematic.pdf` |
| 3 self-consistency of the backward covariance | `figures/fig03_self_consistency.py` | `selfcons.pdf` |
| 4 what the networks learn | `figures/fig04_what_networks_learn.py` | `tasks_b500.pdf` |
| 5 learning threshold | `figures/fig05_threshold.py` | `threshold_main_b500.pdf` |
| 7 equivalent networks | `figures/fig07_equivalent_networks.py` | `secV_equiv_smooth_dt0.5_in0.575.pdf` |
| 8 nonlinear networks | `figures/fig08_nonlinear_networks.py` | `gep_dense_b100.pdf` |
| 10 posterior mean | `figures/fig10_posterior_mean.py` (uses the chains of Fig. 8) | `gep_dense_b100_postmean.pdf` |
| 11 continuum limit | `figures/fig11_continuum_limit.py` | `ct_pulse.pdf` |

Figures 1, 6 and 9 are drawings and are not part of this code. Each script's docstring states the panels, the
settings, the runs it needs and their cost.

## Use

From this folder (the repository root):

```bash
pip install -r requirements.txt
python -m pytest -q                                               # tests
python data/get_mnist.py                                          # only for the MNIST panels (Figs. 2, 4, 8, 10)
JAX_PLATFORMS=cpu python -m figures.fig04_what_networks_learn # theory, then the figure
JAX_PLATFORMS=cpu python -m figures.fig04_what_networks_learn --sample   # also run the missing HMC chains
```

No results are distributed with the code: the scripts compute them. Every script first looks in `results/` (created
on the first run; set `RNNBAYES_RESULTS` to use another folder) for the theory and chains it needs, computes only what
is not there yet, saves it there, and draws the figure in `output/`. From a fresh clone a script therefore computes the
whole theory of its figure; a second run only redraws. The HMC chains are run only with `--sample` (costs in each
docstring); until then the panels of trained networks say what is missing. Figs. 2(c, d) and 5(b) show the chains of
Fig. 4, and Fig. 10 the chains of Fig. 8, so those are sampled with the other script. Fig. 4 also has `--plot-only`
(draw what is stored, list what is missing).

JAX runs on the CPU unless told otherwise (`JAX_PLATFORMS=cpu` is the setting used for the paper's theory). JAX linear
algebra slows down about 200-fold when several jobs share the CPU: run heavy jobs one at a time, with `--workers 1`
(the default).

### Sampling on a cluster

The sampling campaigns are long (hours per chain, costs in each docstring). Figures 2, 3, 4, 7, 8 and 11 split them into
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
