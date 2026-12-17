## Purpose

Lets a user follow the fixed points and the limit cycles of a system as one parameter changes, through folds, and find
where and how their stability changes: the folds, Hopf points, branch points, period doublings, Neimark-Sacker points,
and torus bifurcations of the system.

## ADDED Requirements

### Requirement: Fixed points are followed by pseudo-arclength continuation
`continuation(system, parameter, bounds)` with `branch='fixed-points'` SHALL follow the equilibria of an ODE system or
the fixed points of a map, or of its `period`-th iterate, as the parameter, a dotted path of the compiled problem,
changes within `bounds`. It SHALL follow the branch in both directions through folds, return its points in order along
the branch, and stop at a bound, at its start, or after `max_points` points.

#### Scenario: Branch through a fold
- **WHEN** a user follows the fixed points of `SaddleNodeFormSystem`, `x' = mu - x^2`, in `saddle_node_form.mu` within
  `(-1, 1)` from `x = 1` at `mu = 1`
- **THEN** every point satisfies `x^2 = mu` within 1e-9, the branch runs from `x = 1` through `x = 0` to `x = -1`,
  and both ends lie at `mu = 1`

#### Scenario: Closed branch
- **WHEN** a user follows the fixed points of the flow `x' = 1 - x^2 - p^2` from `x = 1` at `p = 0` within `(-2, 2)`
- **THEN** the branch closes on the unit circle, every point satisfies `x^2 + p^2 = 1` within 1e-9, and the branch
  stops after one turn

#### Scenario: Fixed points of an iterate
- **WHEN** a user follows the fixed points of the second iterate of `LogisticMapSystem` in `logistic.r` from the point
  `x = 0.513045` of the period-2 orbit at `r = 3.2`
- **THEN** every point satisfies `x = r^2 x (1 - x) (1 - r x (1 - x))` within 1e-9 and is no fixed point of the map

### Requirement: A branch starts from a given point
The continuation SHALL start from `start`, a mapping from state component name to value, or from the initial state of
the prepared system when `start` is `None`. The parameter SHALL start at the value `start` gives under its path, or at
its value in the system. The same arguments SHALL give the same branch.

#### Scenario: Start from the fixed points of stability
- **WHEN** a user starts a branch from one of the `fixed_points` that `stability` returns for the same system
- **THEN** the branch passes through that point within 1e-9

#### Scenario: Same call twice
- **WHEN** a user calls `continuation` twice with the same arguments
- **THEN** both results hold the same points in the same order

### Requirement: Every point has its eigenvalues and stability
The result SHALL hold, for every point of a fixed-point branch, the eigenvalues of the Jacobian of a flow or the
multipliers of the Jacobian of a map or of its iterate, and whether the point is stable, every real part below zero
for a flow and every modulus below one for a map.

#### Scenario: Stable and unstable halves
- **WHEN** a user follows the fixed points of `SaddleNodeFormSystem` through its fold
- **THEN** the points with `x > 0` are stable with the eigenvalue `-2x`, and the points with `x < 0` are unstable

#### Scenario: Stability of a map
- **WHEN** a user follows the fixed point `1 - 1/r` of `LogisticMapSystem` in `logistic.r` within `(2, 3.5)`
- **THEN** every point has the multiplier `2 - r` within 1e-8, and the points with `r < 3` are stable and the others
  unstable

### Requirement: Bifurcations of equilibria are detected and located
On a branch of equilibria of a flow, the continuation SHALL detect a fold, a branch point, and a Hopf point, where a
pair of complex conjugate eigenvalues crosses the imaginary axis. It SHALL locate each on the branch, insert it as a
point, and label it `'fold'`, `'branch point'`, or `'hopf'`. A pair of real eigenvalues of opposite sign SHALL NOT be
labelled a Hopf point.

#### Scenario: Saddle-node
- **WHEN** a user follows the fixed points of `SaddleNodeFormSystem` from `x = 1` at `mu = 1`
- **THEN** the result holds one bifurcation, a fold at `mu = 0` and `x = 0` within 1e-6

#### Scenario: Hysteresis of the cusp
- **WHEN** a user follows the fixed points of `CuspFormSystem` with `beta2 = 1` in `cusp_form.beta1` within `(-1, 1)`
- **THEN** the result holds two folds at `beta1 = ±2 / (3 sqrt(3))` within 1e-6, and the middle part of the branch is
  unstable

#### Scenario: Supercritical Hopf
- **WHEN** a user follows the origin of `HopfFormSystem` with `a = -1` in `hopf_form.mu` within `(-0.5, 0.5)`
- **THEN** the result holds one bifurcation, a Hopf point at `mu = 0` within 1e-6 whose eigenvalues are `±i` within
  1e-6, and the origin is stable below it and unstable above it

#### Scenario: Hopf point of the Brusselator
- **WHEN** a user follows the steady state `(a, b / a)` of `BrusselatorSystem(shape=None)` with `a = 1` and with
  `a = 2` in `conversion.k` within `(1, 6)`
- **THEN** each result holds a Hopf point at `b = 1 + a^2` within 1e-6 with the eigenvalues `±i a` within 1e-6

#### Scenario: Hopf point and branch point of the Lorenz flow
- **WHEN** a user follows the origin of `LorenzSystem` in `flow.rho` within `(0, 30)`, and the fixed point
  `(sqrt(72), sqrt(72), 27)` at `rho = 28`
- **THEN** the first result holds a branch point at `rho = 1` within 1e-6, and the second a Hopf point at
  `rho = 470 / 19` within 1e-6

#### Scenario: No Hopf point at a neutral saddle
- **WHEN** a user follows the origin of the flow `x' = x`, `y' = (mu - 1) y` within `(-0.5, 0.5)`, whose real
  eigenvalues are `1` and `-1` at `mu = 0`
- **THEN** the result holds no bifurcation

### Requirement: Bifurcations of fixed points of maps are detected and located
On a branch of fixed points of a map, the continuation SHALL detect a fold, a branch point, a period doubling, where a
multiplier crosses -1, and a Neimark-Sacker point, where a complex pair of multipliers crosses the unit circle. It
SHALL locate each on the branch, insert it as a point, and label it `'fold'`, `'branch point'`, `'period doubling'`, or
`'neimark-sacker'`.

#### Scenario: Period doubling of the logistic map
- **WHEN** a user follows the fixed point of `LogisticMapSystem` in `logistic.r` within `(2, 3.5)`
- **THEN** the result holds one period doubling at `r = 3` and `x = 2/3` within 1e-6

#### Scenario: Period doubling of the second iterate
- **WHEN** a user follows the period-2 orbit of `LogisticMapSystem` from `r = 3.2` within `(3.1, 3.5)`
- **THEN** the result holds a period doubling at `r = 1 + sqrt(6)` within 1e-6

#### Scenario: Transcritical branch point of a map
- **WHEN** a user follows the fixed point `x = 0` of `LogisticMapSystem` in `logistic.r` within `(0.5, 2)`
- **THEN** the result holds a branch point at `r = 1` within 1e-6

#### Scenario: Fold and period doubling of the Hénon map
- **WHEN** a user follows the fixed points of `HenonMapSystem` with `b = 0.3` in `henon.a` within `(-0.5, 1.4)`
- **THEN** the result holds a fold at `a = -(1 - b)^2 / 4` and a period doubling at `a = 3 (1 - b)^2 / 4`, each within
  1e-6

#### Scenario: Neimark-Sacker point
- **WHEN** a user follows the fixed point of the delayed logistic map `x' = r x (1 - y)`, `y' = x`, written as a
  `DynamicalSystem` in discrete time, in `equations.r` within `(1.5, 2.5)`
- **THEN** the result holds a Neimark-Sacker point at `r = 2` within 1e-6 with a complex pair of multipliers of modulus
  1 within 1e-6

### Requirement: Limit cycles are followed from a Hopf point
With `branch='cycles'`, the continuation SHALL follow the limit cycles of an ODE system that are born at a Hopf point
given as `start`, a mapping of the state components and the parameter such as a located Hopf point returns. Every
point SHALL hold the period of its cycle, its profile on a mesh of phases in `[0, 1]`, and its Floquet multipliers, and
SHALL be stable when every multiplier but the trivial one has modulus below one. The mesh SHALL take `intervals` and
`degree` from `branch_params`.

#### Scenario: Cycle of the Hopf normal form
- **WHEN** a user follows the cycles of `HopfFormSystem` with `a = -1` and `omega = 1` from its Hopf point within
  `(-0.5, 0.5)`
- **THEN** every cycle has the radius `sqrt(mu)` and the period `2 pi` within 1e-6, its nontrivial multiplier is
  `exp(-4 pi mu)` within 1e-6, its trivial multiplier is 1 within 1e-6, and every cycle is stable

#### Scenario: Cycles of the Brusselator
- **WHEN** a user follows the cycles of `BrusselatorSystem(shape=None)` with `a = 1` from its Hopf point within `(1, 3)`
- **THEN** the period tends to `2 pi` within 1e-4 as `b` tends to 2, and every cycle is stable

#### Scenario: Start at no Hopf point
- **WHEN** a user follows cycles from a fixed point whose Jacobian has no pair of imaginary eigenvalues
- **THEN** an `ExperimentError` states that cycles start at a Hopf point

### Requirement: Bifurcations of cycles are detected and located
The continuation of cycles SHALL detect and locate a fold of cycles, a period doubling, where a multiplier crosses -1,
and a torus bifurcation, where a complex pair of multipliers crosses the unit circle, and label them `'fold'`,
`'period doubling'`, and `'torus'`, leaving the trivial multiplier out.

#### Scenario: Fold of cycles of the subcritical Hopf form
- **WHEN** a user follows the cycles of `SubcriticalHopfFormSystem` with `gamma = 1` from its Hopf point at
  `alpha = 0` within `(-0.5, 0.5)`
- **THEN** the cycles near the Hopf point are unstable, and the result holds a fold at `alpha = -1/4` within 1e-6
  where the radius is `sqrt(1/2)` within 1e-6, beyond which the cycles are stable

#### Scenario: Subcritical Hopf point of the Lorenz flow
- **WHEN** a user follows the cycles of `LorenzSystem` from its Hopf point at `rho = 470 / 19`
- **THEN** the cycles near the Hopf point are unstable and exist for `rho` below it

#### Scenario: Period doubling of a cycle
- **WHEN** a user follows the cycles of `RosslerSystem` with `a = b = 0.2` from its Hopf point in `flow.c` up to
  `c = 6`
- **THEN** the result holds a period doubling below `c = 6` where one nontrivial multiplier equals -1 within 1e-6

#### Scenario: Torus bifurcation
- **WHEN** a user follows the cycles of `LangfordSystem` from its Hopf point in `flow.a`
- **THEN** the result holds a torus bifurcation where a complex pair of nontrivial multipliers has modulus 1 within
  1e-6

### Requirement: Continuation reads the compiled problem once
The continuation SHALL clone the system, prepare the clone once with `data`, and vary the parameter in the parameter
vector of its compiled problem, so the problem is compiled once per call and the user's system is unchanged. It SHALL
use the exact Jacobian of the laws where they have one, and finite differences for maps and callable laws.

#### Scenario: Compiled once
- **WHEN** a user follows a branch of `HopfFormSystem` with 200 points
- **THEN** the system is compiled once, and the user's system keeps `mu = 0.25`

#### Scenario: Callable law
- **WHEN** a user follows the fixed points of a system whose rate law calls a NumPy function of the state
- **THEN** the branch and its folds agree with those of the same law written symbolically within 1e-6

### Requirement: Continuation rejects what it cannot follow
The continuation SHALL reject a parameter name without a dot, a system of another form than ODE and map, a system with
delays, a system whose rates read time, a start that Newton's method cannot correct, and an unknown branch or setting,
each with a named error.

#### Scenario: Name of a model parameter
- **WHEN** a user follows `HopfFormSystem` in the parameter `mu`
- **THEN** a `ValidationError` lists the dotted parameter paths of the problem, such as `hopf_form.mu`

#### Scenario: Stochastic system
- **WHEN** a user follows a branch of an SDE system
- **THEN** an `AnalysisError` states that ODE systems and maps have a vector field to analyse

#### Scenario: Forced system
- **WHEN** a user follows a branch of a system whose rates read time
- **THEN** a `ValidationError` states that continuation reads autonomous systems

#### Scenario: Start off the branch
- **WHEN** Newton's method cannot correct `start` onto a fixed point
- **THEN** an `ExperimentError` states the residual at the start and asks for a closer start

#### Scenario: Unknown branch
- **WHEN** a user gives `branch='orbits'` or a setting in `branch_params` that the branch does not take
- **THEN** a `ValidationError` names `branch` and lists the branches or the settings

### Requirement: Branches are exported and reused
The result SHALL return any point as a mapping from state component name and parameter path to value, at phase 0 for a
cycle, which starts another continuation, and SHALL export the branch as an `xarray.Dataset` over its points with the
parameter, every state component, the stability, and the label of every point, and for cycles the period and the
profiles over the phase.

#### Scenario: Cycles from a located Hopf point
- **WHEN** a user follows the fixed points of `HopfFormSystem` and passes `get_point` of the located Hopf point as the
  start of `branch='cycles'`
- **THEN** the cycle branch starts at `mu = 0` with zero amplitude

#### Scenario: Dataset of a branch
- **WHEN** a user calls `to_dataset` on a cycle branch
- **THEN** the dataset has the dimensions `point` and `phase`, and the variables `hopf_form.mu`, `period`, `stable`,
  and `label`, with one value per point
