"""PRX Fig. 11 (fig:postmean, App. D, gep_dense_b100_postmean.pdf): error of the posterior-mean prediction, Fig. 8's networks.

The error of the output averaged over the posterior, against the noise-free target, averaged over the observed steps
and the test sequences. The generalization error of Fig. 8, ε_test (PRX eq:eps), is this error plus the variance of
the outputs over the posterior.
    theory (solid)            mean over the two training sets of ε_test - mean(variance) of the Gaussian-process
                              prediction at the saddle point (runs.posterior_mean_theory)
    infinite-width limit      the same at θ = 0 (dashed)
    trained networks          filled circles: the mean over pairs of distinct chains of a set of the product of
                              their mean-output deviations from the target (runs.cross_chain_mean_error; the error
                              of one chain's mean output is biased upward by the posterior variance over the number
                              of records), mean over the two training sets; bars: s.e. over sets
Panels, units, colors and settings as in Fig. 8 (prx_fig08_nonlinear_networks.py), whose chains this figure reads.

Runs: none of its own. The theory reuses the saddle points of Fig. 8 (a few seconds per point to recompute the
prediction); the trained networks are Fig. 8's chains (--sample there).

Run from the repository root:
    JAX_PLATFORMS=cpu python -m figures.prx_fig11_posterior_mean
Output: output/gep_dense_b100_postmean.pdf.
"""
from figures import prx_fig08_nonlinear_networks as fig8
from figures import style

FILENAME = "gep_dense_b100_postmean.pdf"
LEGEND = ["theory, posterior mean", "infinite-width limit, posterior mean", "trained networks, mean output"]


def main() -> None:
    """Fig. 8's panels with the error of the posterior-mean prediction (fig8.plot with mean=True)."""
    fig8.plot(mean=True, filename=FILENAME, legend=LEGEND)
    print(f"saved {style.output_path(FILENAME)}")
    fig8.report_missing_chains()


if __name__ == "__main__":
    main()
