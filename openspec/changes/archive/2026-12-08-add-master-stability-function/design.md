## Context

`lyapunov` in `src/skcomplex/core/analysis/_lyapunov.py` has the kinds `'spectrum'` and `'largest'`. The spectrum
builds `f` and `tangent(t, x, p, q)`, the Jacobian times the tangent vectors `q`, either from the written out
equations through `_Dynamics` of `_stability.py`, compiled by `_function` with the parameters as an argument, or
numerically through `_get_numeric_functions`, with JAX forward derivatives or central differences. `_compute_spectrum`
runs `_flow_spectrum` (RK4 of the state and the tangent vectors, then QR) or `_map_spectrum`, compiled by Numba for
compiled functions and through `py_func` otherwise. The parameters are an argument, so a sweep reuses one
compilation, which the requirement on repeated spectra pins.

The master stability function of Pecora and Carroll (1998) needs exactly that loop, with the tangent vectors driven
by `J_g − α J_h` instead of `J_g`, along the orbit of one uncoupled copy, which is the synchronised orbit of the
network.

`KuramotoSystem._build_system` in `src/skcomplex/systems/physics/synchronization/_kuramoto.py` spawns two generators
from `random_state`, one for the network and one for the states, and draws the phases, then
`states.normal(omega, sigma, n_oscillators)`.

## Goals / Non-Goals

**Goals:**
- The master stability function of any flow or map that the spectrum reads, with the coupling as a matrix, names, or
  a function.
- One compilation per call, whatever the number of `α`.
- Normal, Lorentzian, uniform, and given natural frequencies of `KuramotoSystem`.

**Non-Goals:**
- Complex `α`, for the complex Laplacian eigenvalues of directed networks. The tangent vectors stay real. A later
  change can integrate the real and imaginary parts as a doubled real system.
- Mapping a network to its `α`. The guide shows `alphas = sigma * nx.laplacian_spectrum(graph)[1:]`, and stability of
  synchrony is the sign of the exponents there.
- Delay or stochastic systems, which the spectrum does not read either.

## Decisions

- **Decided (user, 2026-12-07): a kind of `lyapunov`, not a new function `master_stability`.** The master stability
  function is a Lyapunov exponent of a modified tangent flow, computed by the same loop. The constitution makes analyses
  that compute one kind of quantity one function with a choice argument, so it is the kind `'master-stability'`. The
  issue's `master_stability(system, coupling_jacobian, alphas)` becomes `lyapunov(system, kind='master-stability',
  kind_params={'coupling': ..., 'alphas': ...})`.
- **Settings.** The kind reads `coupling` and `alphas`, both required, and `until`, `dt`, `transient`, and
  `parameters` with the defaults of `'spectrum'`. A missing `coupling` or `alphas` raises `AnalysisError` naming it.
- **`α` as a parameter of the compiled tangent.** On the symbolic path the tangent is compiled from the expression
  `J_g − α J_h`, where `α` is one more symbol appended to the parameters and `J_h` is the constant matrix or the
  diagonal of the names, so `_function` compiles it once and the loop runs once per `α` with another parameter vector.
  On the numeric path, and for a `coupling` function, the tangent is `tangent(t, x, p, q) − α J_h(x) q` in Python,
  run through `py_func`. Rejected: one closure per `α` on the compiled path, which recompiles for every value.
- **Largest exponent only.** The loop keeps one tangent vector, `n_exponents = 1`, so each `α` costs one RK4 of the
  state and one vector. `exponents` holds one value per `α`, `alphas` holds the values, and the Kaplan-Yorke dimension
  and the Kolmogorov-Sinai entropy stay `None`, since they describe a spectrum.
- **The orbit is the system's own.** The kind runs the uncoupled system from its initial state, the transient lets it
  reach the attractor, and the same orbit is integrated for every `α`. A user who wants another synchronised orbit
  sets the initial state.
- **Kuramoto frequencies as a string option with `frequencies_params`.** `frequencies` is a string option,
  `'normal'` (the default), `'lorentzian'`, `'uniform'`, or `'given'`, with the settings of the chosen option in
  `frequencies_params`, as scikit-learn pairs `metric` with `metric_params`. An array in place of a string would be a
  value that switches the variant, which the constitution forbids, so the given frequencies are the option `'given'`
  with `frequencies_params={'values': [...]}`, one frequency per oscillator, required. The drawn options take no
  `frequencies_params` and read `omega` and `sigma`, which stay plain keywords of the system since every drawn option
  reads them and they exist today; under `'given'` they are not read, as `n_nodes` is not read for a given graph.
  `_check` raises `ValidationError` for an unknown option naming the options, for `frequencies_params` with a drawn
  option or a key other than `values`, for a missing `values` under `'given'`, and for `values` whose length is not
  `n_oscillators`, naming it. `'normal'` keeps `states.normal(omega, sigma, n)`, so seeded systems keep their
  frequencies. `'lorentzian'` draws `omega + sigma * states.standard_cauchy(n)`, and `'uniform'` draws
  `states.uniform(omega - sigma, omega + sigma, n)`. The docstring gives `K_c = 2 / (pi g(0))` for each:
  `2 sigma sqrt(2 / pi)`, `2 sigma`, and `4 sigma / pi`. It shows evenly spaced Lorentzian quantiles,
  `omega + sigma * np.tan(np.pi * ((np.arange(n) + 0.5) / n - 0.5))`, as the `values` of `'given'` that avoid the far
  tails, which make adaptive steps small and runs slow. The frequencies reach the per-member `omega` of the rotation
  interaction, `rotation.omega`, as now.
- **Libraries surveyed.** No Python library computes master stability functions. `nolds` estimates the largest
  exponent of series, not of tangent flows. `ChaosTools.jl` of DynamicalSystems.jl has the variational integration but
  no Python surface. The kind reuses the in-house loop of the spectrum, so no new code integrates anything.
- **Placement.** The master stability function measures the stability of synchrony in networks of any field, such as
  power grids, neurons, lasers, and chemical oscillators, so it goes to `skcomplex.core.analysis`. The frequencies
  stay a parameter of `KuramotoSystem`.

## Risks / Trade-offs

- [Finite averaging] → Exponents near zero carry an error of order `1 / sqrt(until)`. The scenarios test values well
  away from zero, and the guide states that the sign near the edges of the stable interval needs longer runs.
- [Python loop for coupling functions] → A function coupling runs the RK4 loop in Python, about a hundred times slower
  than the compiled loop. A constant matrix or names stay compiled, and they cover diffusive coupling, the common case.
- [Cauchy draws are unbounded] → Lorentzian draws keep the slowness of the far tails. The docstring points to the
  quantile array.

## Migration Plan

None. The kind and the option are additive.
