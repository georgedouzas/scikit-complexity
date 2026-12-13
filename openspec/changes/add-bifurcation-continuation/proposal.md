## Why

`stability` finds the fixed points of a flow or a map at one set of parameter values, and `orbit_diagram` and `sweep`
run a system again for every value of a parameter on a grid. Neither follows a branch of solutions as a parameter
changes. A brute-force sweep only sees attractors, so it misses unstable fixed points and unstable cycles, it places a
bifurcation no closer than the grid spacing, and it cannot pass a fold, where a branch turns back. Numerical
continuation answers these questions directly. It traces fixed points and limit cycles through folds, marks where
their stability changes, and names the bifurcation: a fold, a Hopf point, a branch point, a period doubling, or a torus.
It is the standard tool for the tipping points of climate and ecology, the onset of oscillations in chemistry and
neuroscience, and the hysteresis of switches, and the library has no way to do it today.

## What Changes

- New experiment `continuation(system, parameter, bounds, ...)` in `skcomplex.core.experiments`. It clones and prepares
  the system once, reads the numeric drift or next value of the compiled problem, and follows a branch by
  pseudo-arclength continuation in one parameter, a dotted path such as `'hopf_form.mu'`, until the parameter leaves
  `bounds`, the branch closes, or `max_points` is reached.
- The option `branch='fixed-points'` follows equilibria of ODE systems and fixed points of maps, or of the `period`-th
  iterate of a map. It detects and locates folds, Hopf points, and branch points of flows, and folds, period doublings,
  Neimark-Sacker points, and branch points of maps.
- The option `branch='cycles'` follows the limit cycles that are born at a Hopf point, by orthogonal collocation. Their
  Floquet multipliers give the stability of every cycle and locate folds of cycles, period doublings, and torus
  bifurcations.
- New result `ContinuationResult` with the parameter value, the state or the cycle profile, the period, the eigenvalues
  or multipliers, and the stability of every point, and the label and position of every bifurcation. `get_point`
  returns a point as a mapping that starts another continuation, such as a cycle branch from a Hopf point, and
  `to_dataset` exports the branch as an `xarray.Dataset`.
- A branch starts from a mapping of state values, such as one of the `fixed_points` of `stability` or a point of the
  census of `add-equilibrium-census`, or from the initial state of the system.
- `get_method_params` of the experiments names the option it checks, so the message of `branch` names `branch`.

## Capabilities

### New Capabilities

- `bifurcation-continuation`: one-parameter continuation of fixed points of flows and maps and of limit cycles, with
  the detection, location, and labelling of their codimension-one bifurcations.

### Modified Capabilities

- `experiments`: adds continuation as an experiment function of a system.

## Impact

- Code: new modules `src/skcomplex/core/experiments/_continuation.py`, which holds `continuation`,
  `ContinuationResult`, the predictor-corrector, and the test functions, and
  `src/skcomplex/core/experiments/_collocation.py`, which holds the periodic boundary value problem of cycles and their
  Floquet multipliers. `core/experiments/__init__.py` re-exports the two public names. `core/experiments/_utils.py`
  gains the option name in `get_method_params`. `core/analysis/_stability.py` holds the numeric drift and Jacobian
  that the census also reads.
- Optional link to `add-equilibrium-census`: the census adds the private helper that evaluates the numeric drift and
  its Jacobian. Whichever change is applied first adds it, and the other reuses it. The census points can start a
  branch, but continuation needs nothing else from that change.
- No new dependencies. NumPy and SciPy give the linear algebra, `scipy.sparse.linalg.spsolve`, and
  `scipy.differentiate`.
- Docs: a continuation section of the guide page Run experiments, glossary entries, a section of the gallery example
  of `SubcriticalHopfFormSystem`, and the docstring of the experiments package.
- Not breaking. Every existing experiment and analysis keeps its signature and results.
