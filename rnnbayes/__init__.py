"""rnnbayes: Bayesian learning in recurrent networks at P proportional to N — simulation and theory.

Modules, in build order (each imports only modules above it):
    config       Config: the settings of one run
    tasks        inputs and teachers
    network      the network: outputs, energy, gradient
    kernel       Arnoldi coordinates, kernel Q(θ), prior and rate
    equivalence  nonlinear units: the fixed-data Gaussian equivalence and its output covariance
    theory       the saddle point and the GP prediction
    samplers     MALA and HMC
    observables  errors, spectra, outliers
    store        results on disk, keyed by Config

Platform and precision, fixed here once, before any array is created:
    PLATFORM         the JAX platform: "cpu" unless JAX_PLATFORMS names another ("cuda", "mps")
    DOUBLE_PRECISION float64 everywhere, except on "mps": Apple GPUs have no float64, so there every array is float32
                     and only HMC sampling in single precision runs (--sample --float32); the theory refuses
    require_float64  raise unless DOUBLE_PRECISION: the guard of the theory's entry points

Use: README.md.
"""
import jax

FLOAT32_ONLY_PLATFORMS = ("mps",)

# CPU unless the user chose a platform (JAX_PLATFORMS): an installed GPU plugin (jax-mps) would otherwise become the
# default, and on Apple GPUs the first float64 array fails.
if not jax.config.jax_platforms:
    jax.config.update("jax_platforms", "cpu")

PLATFORM = jax.config.jax_platforms.split(",")[0].strip()
DOUBLE_PRECISION = PLATFORM not in FLOAT32_ONLY_PLATFORMS
jax.config.update("jax_enable_x64", DOUBLE_PRECISION)


def require_float64(what: str) -> None:
    """Raise unless arrays are float64 (DOUBLE_PRECISION); `what` names the computation that needs it."""
    if not DOUBLE_PRECISION:
        raise RuntimeError(f"{what} needs float64, which the platform {PLATFORM!r} does not have: compute it on the "
                           f"CPU (JAX_PLATFORMS=cpu; it is stored in results/), then sample here with --sample --float32")
