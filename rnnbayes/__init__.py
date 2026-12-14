"""rnnbayes: Bayesian learning in recurrent networks at P proportional to N — simulation and theory.

Modules, in build order (each imports only modules above it):
    config       Config: the settings of one run
    tasks        inputs and teachers
    network      the network: outputs, energy, gradient
    backward     the backward covariance Q(θ) in Arnoldi coordinates, its prior and rate
    equivalence  nonlinear units: the fixed-data Gaussian equivalence and its output covariance
    theory       the saddle point and the GP prediction
    samplers     MALA and HMC
    observables  errors, spectra, outliers
    store        results on disk, keyed by Config

Use: README.md.
"""
import jax

# All theory and sampling runs in double precision; set once, here, before any array is created.
jax.config.update("jax_enable_x64", True)
