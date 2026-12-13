## Why

Issue #112: there is no master stability function. No analysis integrates the variational equation
`ż = (J_g − α J_h) z` along a synchronised orbit over a range of `α`, and `lyapunov` takes no coupling term. The
Synchronization chapter reproduces Datseris and Parlitz Fig. 10.4 with SciPy's variational integration plus QR. The
issue requests `master_stability(system, coupling_jacobian, alphas)`, returning the largest transverse exponent per
`α`.

Minor items of the same chapter:

- `KuramotoSystem` draws only normal natural frequencies. Lorentzian or uniform frequencies need a `schedule`
  override, and Lorentzian tails make runs very slow. The issue asks for a `frequencies=` option.
- `DelayedKuramotoSystem` rejects `τ = 0` (its domain is `(0, +oo)`). Allowing `τ = 0` would let one system cover the
  no-delay case.

### State on the current code (2026-12-07, after `simplify-user-specs`)

- The master stability function is still missing. `skcomplex.core.analysis` exports no name with `master` or
  `stab` other than `stability` and `StabilityResult`, and `lyapunov` has the kinds `'spectrum'` and `'largest'`, with
  no coupling setting.
- `KuramotoSystem` still draws `states.normal(self.omega, self.sigma, self.n_oscillators)` in `_build_system`, with no
  other distribution.
- The delay item is resolved. Commit `7d73abf2a` merged the delayed and the network Kuramoto systems into
  `KuramotoSystem`, whose `tau` defaults to `0.0`, and whose `_check` rejects only `tau < 0`. With `tau = 0` it builds
  the mean-field coupling, and with `tau > 0` the delayed pair couplings. `DelayedKuramotoSystem` no longer exists.
  Only `DelayedCouplingInteraction` keeps the domain `(0, oo)`, which is right for an interaction that always reads a
  delayed phase.

A reference computation of the target (RK4 with step 0.01, 300 time units after a transient of 50) for the Rössler
flow `a = b = 0.2`, `c = 5.7`, coupled through `x` (`J_h = diag(1, 0, 0)`), gives the largest transverse exponent
0.082 at `α = 0`, 0.030 at 0.1, −0.133 at 0.5, −0.347 at 1, −0.086 at 3, 0.021 at 5, and 0.101 at 10. The function
is negative on a bounded interval of `α`, the classic case of Pecora and Carroll (1998).

## What Changes

- `lyapunov` gains the kind `'master-stability'`. It integrates one uncoupled copy of a flow or a map along its own
  orbit, with the tangent dynamics `J_g − α J_h` for every `α` of the setting `alphas`, and returns the largest
  transverse exponent per `α`.
- The setting `coupling` gives `J_h` as a matrix over the state components, as the dotted names of the coupled
  components, which stand for a diagonal matrix of ones, or as a function of the state that returns the matrix.
- `LyapunovResult` gains the field `alphas`, and its `exponents` holds one exponent per `α` for this kind.
- The compiled tangent dynamics take `α` as a parameter, so a sweep over `alphas` compiles once.
- `KuramotoSystem` gains the string option `frequencies`, `'normal'` (the default, as now), `'lorentzian'`,
  `'uniform'`, or `'given'`, with the settings of the option in `frequencies_params`. The drawn options read `sigma`
  as the standard deviation, the half width at half maximum, or the half width of the interval. `'given'` takes one
  frequency per oscillator as `frequencies_params={'values': [...]}`, so evenly spaced quantiles of a Lorentzian,
  with bounded tails, need no `schedule`.
- The delay item needs no code. A test pins that `KuramotoSystem(tau=0.0)` builds the mean-field coupling and that a
  negative `tau` raises `ValidationError`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `trajectory-analysis`: adds the master stability function as a kind of the Lyapunov exponents.
- `model-library`: `KuramotoSystem` draws its natural frequencies from a normal, Lorentzian, or uniform distribution,
  or takes them as given, through `frequencies` and `frequencies_params`.

## Impact

- Code: `src/skcomplex/core/analysis/_lyapunov.py` (the kind, its settings, the coupled tangent, the result field),
  `src/skcomplex/systems/physics/synchronization/_kuramoto.py` (`frequencies` and `frequencies_params`).
- No new dependencies. The kind reuses the RK4 and QR loops of the spectrum, `_flow_spectrum` and `_map_spectrum`.
- Docs: the Chaos and long-term behaviour section of `docs/overview/user_guide/analyse.md`, a gallery example of the
  master stability function of the Rössler flow, and the docstring of `KuramotoSystem`, whose critical coupling
  depends on the distribution.
- Not breaking. `'spectrum'` and `'largest'` keep their results, and `KuramotoSystem` keeps its draws for
  `frequencies='normal'`.
