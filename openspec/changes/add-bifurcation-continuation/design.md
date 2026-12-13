## Context

`stability` in `src/skcomplex/core/analysis/_stability.py` finds fixed points at one set of parameter values. Its
private record `_Dynamics` checks the problem through the static method `_get_problem_of`, which accepts ODE systems
and discrete maps without delays and raises `AnalysisError` otherwise, and `_classify` names the class of a point from
its eigenvalues with the tolerance `ZERO`. `orbit_diagram` in `core/experiments/_orbit_diagram.py` and `sweep` in
`_sweep.py` run the system once per value of a parameter. A name without a dot is set with `set_params` on a clone
that is prepared again, and a dotted path, such as `'logistic.r'`, is set on one prepared clone, so the problem is
compiled once. The experiments build their clones with `build_system` and `prepare_system` of
`core/experiments/_utils.py`, read problems with `get_problem`, and resolve dotted and indexed paths with
`_parse_index` and `_get_layout` of `_runs.py`.

The compiled `Problem` of `skcomplex.core.engine.problems` holds the drift `drift(t, x, p)` of an ODE problem and the
next value `update(t, x, p)` of a map, with the parameter vector `initial_parameters` laid out by `parameters`. Its
field `jacobian` is a `JacobianKernel` for ODE problems, whose `prepare(problem)` compiles the exact partial
derivatives and whose `apply(RunState(t, x, p)).values_` gives the sparse Jacobian `dF_i/dx_j`, as
`ScipyODESolver._get_jacobian_options` uses it. It raises `ValidationError` for laws with callables, and the problem
says so ahead through its field `has_callables`. Maps have no Jacobian kernel. No part of the library follows a branch
of solutions as a parameter changes.

## Goals / Non-Goals

**Goals:**
- Follow fixed points of flows and maps, and limit cycles of flows, in one parameter, through folds.
- Detect, locate, and label every codimension-one bifurcation of those branches, each to within `1e-6` of the
  parameter on the analytic examples.
- Start cycles at a Hopf point found by the same experiment, and start fixed points from any mapping of state values.
- Use only NumPy and SciPy, and the exact Jacobian of the compiled problem where it exists.

**Non-Goals:**
- Two-parameter continuation of folds, Hopf points, period doublings, or folds of cycles, and the codimension-two
  points they meet, such as cusps, Bogdanov-Takens, and Bautin points. They need minimally augmented systems on top of
  this change and come in a later change. `CuspFormSystem` and `TakensBogdanovFormSystem` will test them.
- Switching onto the second branch at a branch point. The point is detected, located, and labelled, and a user starts
  the second branch from a nearby point with `start`.
- Normal form coefficients, such as the first Lyapunov coefficient of a Hopf point. The stability of the cycles that
  `branch='cycles'` follows shows whether the Hopf point is supercritical or subcritical.
- Cycles started from a simulated orbit rather than a Hopf point, homoclinic orbits, adaptive collocation meshes, and
  branch points of cycles.
- Continuation of fields, of systems with delays, of stochastic systems, and of systems whose rates read time.

## Decisions

- **An experiment, not a kind of `stability`.** Continuation studies a system over a range of a parameter, as
  `orbit_diagram` and `sweep` do, and takes a system or a factory, which it clones and prepares, as every experiment
  does. `skcomplex.core.experiments` builds on `skcomplex.core.analysis`, so the experiment can reuse the problem check
  of `stability` and its classes of points, while an analysis could not reach the conventions of the experiments. The
  public name is the noun `continuation`, as the experiments are named `sweep`, `ensemble`, and `orbit_diagram`, and
  the result is the frozen dataclass `ContinuationResult`.
- **The signature.** `continuation(system, parameter, bounds, *, start=None, branch='fixed-points',
  branch_params=None, step=0.01, min_step=1e-6, max_step=0.1, max_points=1000, tolerance=1e-9, data=None,
  verbose=0)`. `branch` is a string option with its settings in `branch_params`, as the Project Profile pairs an option
  with its settings. `'fixed-points'` reads `period`, by default 1, the iterate of a map whose fixed points are
  followed, and `'cycles'` reads `intervals`, by default 40, and `degree`, by default 4, the mesh of the collocation.
  The settings are checked by `get_method_params`, which gains the name of the option so its message names `branch`.
  The numeric settings of the predictor-corrector are plain keywords, as `transient` and `keep` are for
  `orbit_diagram`.
- **One preparation, a dotted parameter.** The experiment builds one clone with `build_system`, prepares it with
  `data` through `prepare_system`, and reads its problem with `get_problem`. It never prepares again, because the
  corrector evaluates the drift at hundreds of parameter values per branch. The parameter must therefore be a dotted
  path of the compiled problem, such as `'conversion.k'` of the Brusselator, or one component of it by an indexed
  path, set in the parameter vector, as the vectorized `orbit_diagram` sets `'logistic.r'`. A name without a dot raises
  `ValidationError` that lists the dotted parameter paths of the problem. Other parameters are set on the system the
  user passes, such as `BrusselatorSystem(shape=None, a=2.0)`, which the experiment leaves unchanged. Newton steps are
  deterministic, so the experiment takes no `random_state`, and a system with quenched disorder keeps the draw of its
  own `random_state`. It takes no `horizon` and no `executor`, since it runs no simulation and its points depend on one
  another.
- **Problem check reused.** The problem goes through `_Dynamics._get_problem_of` of `_stability.py`, so flows and maps
  are accepted, and delays and other forms raise the same `AnalysisError` as `stability`. A problem whose equations
  hold its time symbol raises `ValidationError`, since a fixed point of a forced system is not defined.
- **Numeric vector field shared with the census.** A private record in `_stability.py` evaluates the residual, `drift`
  for a flow and the `period`-th iterate of `update` minus the state for a map, at `t = 0`, with its Jacobian in the
  state and its derivative in the parameter. The state Jacobian of a flow is the exact kernel of `problem.jacobian`,
  prepared once, when `has_callables` is false, and `scipy.differentiate.jacobian` otherwise and for maps, where the
  Jacobian of an iterate is the product of the Jacobians along the orbit. The parameter derivative is
  `scipy.differentiate.derivative` of the residual. `add-equilibrium-census` adds the same record for its census.
  Whichever change is applied first adds it, and the other reuses it.
- **Pseudo-arclength continuation of Keller.** With `y = (x, p)` and `F(y) = 0`, the tangent `v` spans the kernel of
  `[F_x F_p]`, oriented so that `v · v_prev > 0`. The predictor is `y + h v`, and the corrector is Newton on
  `F(y) = 0, v · (y - y_pred) = 0`, solved with `scipy.sparse.linalg.spsolve` when the Jacobian is sparse and
  `numpy.linalg.solve` otherwise. A step that fails to converge within 8 iterations is halved, and a step that converges
  within 3 grows by 1.3, within `min_step` and `max_step`. The branch is followed in both directions from the start
  and joined into one array ordered by arclength. It ends at a bound of `bounds`, where the last point is corrected
  with the parameter fixed at the bound, when it returns to the start, after `max_points`, or when the step falls below
  `min_step`, which a warning of the `skcomplex` logger reports. A start that Newton cannot correct raises
  `ExperimentError` naming the residual. Keller's method was chosen over natural continuation, which fails at folds,
  and over Moore-Penrose continuation, which needs a pseudo-inverse per iteration for no gain in one parameter.
- **Test functions and location.** Every accepted point evaluates test functions whose sign change between two points
  marks a bifurcation. A fold has the parameter component of the tangent. A branch point has the determinant of the
  bordered matrix `[[F_x, F_p], [v]]`. A Hopf point of a flow has `prod_{i<j} (l_i + l_j)` over the eigenvalues, the
  determinant of the bialternate product, kept only when the crossing pair is complex, so neutral saddles are dropped.
  A map has `det(J + I)` for a period doubling and `prod_{i<j} (m_i m_j - 1)` for a Neimark-Sacker point, kept only for
  a complex pair. A sign change is located by the secant method of Illinois on the arclength between the two points,
  correcting each guess onto the branch, until the test function or the arclength interval is below `tolerance`. The
  located point is inserted into the branch with its label. Eigenvalues come from `numpy.linalg.eigvals` of the dense
  Jacobian, and stability follows `_classify` and its tolerance `ZERO`.
- **Orthogonal collocation for cycles, not multiple shooting.** A cycle is the boundary value problem
  `u' = T f(u, p)` on `[0, 1]` with `u(0) = u(1)` and the integral phase condition of AUTO against the previous cycle.
  It is discretized on `intervals` uniform intervals by Lagrange polynomials of `degree` with collocation at the Gauss
  points, which converge with order `2 degree` at the mesh points. The Jacobian of the system is sparse and assembled
  from the exact drift Jacobian at the collocation points. The predictor-corrector and the test functions are the same
  as for fixed points, with the unknowns `(u, T, p)`. Collocation was chosen because it is what AUTO and MatCont use,
  because it converges on unstable and stiff cycles where shooting needs many segments, because it reuses the drift
  Jacobian rather than integrating variational equations, and because it runs no ODE solver inside Newton. Multiple
  shooting would give the monodromy matrix more directly, but each Newton step would integrate the flow and its
  sensitivities over every segment, which is slow in Python and fails on strongly unstable cycles.
- **Starting a cycle at a Hopf point.** `start` for `'cycles'` is a Hopf point, a mapping with the state components and
  the parameter, such as `get_point` returns. The experiment finds the pair `±i w` of the Jacobian there and its
  eigenvector `q`, and starts from the cycle of zero amplitude with period `2 pi / w` and the tangent
  `(Re(q e^{2 pi i t}), 0, 0)`. A start with no imaginary pair raises `ExperimentError` that asks for a Hopf point.
- **Floquet multipliers by condensation.** Eliminating the interior unknowns of every interval from the linearized
  collocation equations gives a matrix `M_j` with `u_{j+1} = M_j u_j`. The monodromy matrix is their product, and its
  eigenvalues are the multipliers. The multiplier nearest 1 is the trivial one and is left out of the tests. A fold of
  cycles has the parameter component of the tangent, a period doubling `det(M + I)`, and a torus bifurcation
  `prod_{i<j} (m_i m_j - 1)` over the nontrivial multipliers, kept only for a complex pair.
- **Result fields.** `ContinuationResult` holds `parameter`, `branch`, `names`, `values`, the parameter value of every
  point, `states`, one row per point for fixed points and `None` for cycles, `profiles`, one array of the mesh points
  by state component per point for cycles and `None` for fixed points, `phases`, the mesh in `[0, 1]` for cycles,
  `periods` for cycles, `eigenvalues`, the eigenvalues of a flow, the multipliers of a map, or all Floquet multipliers
  of a cycle, `stable`, and `labels` and `indices`, the bifurcations and their positions in the points. The labels are
  `'fold'`, `'hopf'`, `'branch point'`, `'period doubling'`, `'neimark-sacker'`, and `'torus'`. The extrema of a cycle
  are not stored, since they follow from `profiles`.
- **Export and visualization.** `get_point(index)` returns the state components and the parameter of a point by
  name, for a cycle at phase 0. `to_dataset()` returns an `xarray.Dataset` over the dimension `point`, with the
  parameter, every state component, `stable`, `label`, and for cycles `period` and the profiles over the extra
  dimension `phase`, as `TrajectoryResult.to_dataset` exports a run. No engine visual is added: Rerun visuals draw the
  states of running systems, and the gallery logs a branch to the recording of a `RerunObserver` as `rr.LineStrips2D`
  split by stability, with bifurcations as labelled `rr.Points2D`, as the orbit diagram of the logistic map is logged.
- **Libraries surveyed.** AUTO-07p has no package on PyPI and is Fortran built from source. MatCont needs MATLAB, and
  BifurcationKit.jl needs Julia. PyDSTool 0.91.0 (2020-01-31), whose PyCont wraps AUTO, is stale under the 24-month
  rule. `pacopy` 0.2.30 (2026-11-09) is recent, but its licence is proprietary with a licence manager, and it follows
  branches without detecting bifurcations or following cycles. `scipy.integrate.solve_bvp` solves periodic problems by
  collocation, but it adapts its mesh inside every solve, so the unknowns change between steps and the tangent is lost,
  and it exposes no Jacobian for the multipliers. So continuation is native code on NumPy and SciPy.
- **Placement.** Continuation is step 2 of the placement rule, numerics named by their mathematics that serve flows
  and maps of every field, in `skcomplex.core.experiments`. Domains: tipping points of climate and ecology, the onset
  of oscillations in chemistry, neuroscience, and engineering, and the switches of systems biology.

## Risks / Trade-offs

- [Dense eigenvalues at every point cost `O(n^3)`] → Fine for a few hundred state components. The guide says that
  larger groups are slow, and sparse eigenvalue tests are left for later.
- [A fixed uniform mesh loses accuracy for cycles with fast and slow phases or long periods] → `intervals` is a
  setting, the guide says to raise it near homoclinic orbits, and a branch stops with a warning when the corrector
  fails at `min_step`.
- [Finite differences for maps and callable laws] → `scipy.differentiate` extrapolates to about `1e-10` relative
  error on smooth maps, well below the tolerance of `1e-6` of the located points.
- [Products of strongly unstable interval matrices lose small multipliers] → Only multipliers near the unit circle
  matter to the tests, and they keep their accuracy. The guide says multipliers below `1e-12` are not resolved.
- [Two bifurcations of one kind between two points cancel their sign changes] → `max_step` bounds the gap, and the
  guide says to lower it where bifurcations crowd, as in a period-doubling cascade.

## Migration Plan

None. The experiment and its result are new.

## Open Questions

- The default `max_step`. A value of 0.1 suits parameters of order 1, and the gallery example and the guide will show
  whether a relative default reads better.
