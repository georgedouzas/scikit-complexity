## 1. Numeric vector field

- [ ] 1.1 Add to `src/skcomplex/core/analysis/_stability.py` the private record of the numeric residual, the drift of a
  flow or the `period`-th iterate of a map minus the state, with its state Jacobian, from the exact kernel of
  `problem.jacobian` when `has_callables` is false and `scipy.differentiate.jacobian` otherwise, and its parameter
  derivative by `scipy.differentiate.derivative`, or reuse it unchanged where `add-equilibrium-census` has added it,
  and verify with a test that both Jacobians agree within 1e-6 on `LorenzSystem` and on a map
- [ ] 1.2 Generalize `get_method_params` of `src/skcomplex/core/experiments/_utils.py` to take the name of the option it
  checks, and verify that the existing tests of the experiments pass and a new test sees `branch` in the message

## 2. Fixed-point branches

- [ ] 2.1 Add `continuation` and `ContinuationResult` to `src/skcomplex/core/experiments/_continuation.py`, with one
  clone prepared through `build_system` and `prepare_system`, the dotted or indexed parameter path, the problem check
  of `_Dynamics._get_problem_of`, and the errors for a name without a dot and for rates that read time, and verify the
  scenarios of a model parameter name, a stochastic system, a forced system, compiled once, and an unknown branch with
  tests in `tests/core/experiments/test_continuation.py`
- [ ] 2.2 Add Keller's pseudo-arclength predictor-corrector with step control, both directions from the start, and the
  stops at a bound, at the start, at `max_points`, and below `min_step`, and verify the branch through the fold of
  `SaddleNodeFormSystem`, the closed branch of `x' = 1 - x^2 - p^2`, the start from `stability`, and the same-call
  scenarios with tests
- [ ] 2.3 Add the eigenvalues, the multipliers, and the stability of every point, and verify the stable and unstable
  halves of the saddle-node and the multiplier `2 - r` of the logistic map with tests
- [ ] 2.4 Add the test functions of folds, branch points, Hopf points, period doublings, and Neimark-Sacker points,
  their location by the Illinois secant method, and their labels, and verify with tests the folds of
  `SaddleNodeFormSystem` and `CuspFormSystem`, the Hopf points of `HopfFormSystem`, `BrusselatorSystem(shape=None)`
  at `a = 1` and `a = 2`, and `LorenzSystem`, the branch point of the Lorenz origin, the neutral saddle, the period
  doublings of `LogisticMapSystem` at `r = 3` and of its second iterate at `r = 1 + sqrt(6)`, the branch point of the
  logistic map at `r = 1`, the fold and period doubling of `HenonMapSystem`, and the Neimark-Sacker point of the
  delayed logistic map
- [ ] 2.5 Verify with a test that a callable rate law gives the branch and the folds of its symbolic twin within 1e-6

## 3. Cycle branches

- [ ] 3.1 Add the periodic boundary value problem of cycles to `src/skcomplex/core/experiments/_collocation.py`, with
  Gauss collocation of `degree` on `intervals` uniform intervals, the integral phase condition, and the sparse
  Jacobian assembled from the drift Jacobian, and verify with a test that the cycle of `HopfFormSystem` at `mu = 0.25`
  has the radius 0.5 and the period `2 pi` within 1e-6
- [ ] 3.2 Add the start of cycles at a Hopf point from its imaginary pair and eigenvector, and the `ExperimentError` for
  a start with no imaginary pair, and verify the cycles of the Hopf normal form, the cycles of the Brusselator, and the
  start at no Hopf point with tests
- [ ] 3.3 Add the Floquet multipliers by condensation of the interval blocks, the stability of cycles, and the test
  functions of folds of cycles, period doublings, and torus bifurcations, and verify the multiplier `exp(-4 pi mu)` of
  the Hopf normal form, the fold of cycles of `SubcriticalHopfFormSystem` at `alpha = -1/4`, the unstable cycles of
  the Lorenz Hopf point, the period doubling of `RosslerSystem`, and the torus of `LangfordSystem` with tests

## 4. Results, documentation, and gallery

- [ ] 4.1 Add `get_point` and `to_dataset` to `ContinuationResult`, and verify the cycles from a located Hopf point and
  the dataset scenarios with tests
- [ ] 4.2 Re-export `continuation` and `ContinuationResult` from `src/skcomplex/core/experiments/__init__.py`, name
  continuation in its docstring, give both a docstring with `Args`, `Returns`, `Raises`, and a doctest of the
  saddle-node fold of at most six lines, and verify the doctests run
- [ ] 4.3 Add the section Continuation after Orbit diagrams in `docs/overview/user_guide/run_experiments.md`, with the
  Hopf point of the Brusselator at `b = 1 + a^2`, the cycles started from it, the start from `stability` or the census,
  and the limits on dense eigenvalues, uniform meshes, and crowded bifurcations, and add the glossary entries
  bifurcation, continuation, and Floquet multiplier to `docs/overview/user_guide/glossary.md`, and verify the Python
  blocks run under `pytest-markdown-docs` and the page builds
- [ ] 4.4 Add the section Branches by continuation to
  `docs/examples/mathematics/dynamical_systems/plot_subcritical_hopf_form.py`, which follows the focus to its Hopf
  point and the cycles to their fold at `alpha = -1/4`, logs the branches to the recording as `rr.LineStrips2D` split by
  stability with the bifurcations as labelled `rr.Points2D`, and plots them over the amplitude of the sweep, and verify
  `nox -s gallery` passes within the budget of the example
- [ ] 4.5 Commit the experiment as a conventional `feat` commit, and verify `nox -s changelog` lists it

## 5. Verification

- [ ] 5.1 Run `nox -s formatting`, `nox -s checks`, the strict docs build, and the tests of the touched modules, and
  fix every finding
