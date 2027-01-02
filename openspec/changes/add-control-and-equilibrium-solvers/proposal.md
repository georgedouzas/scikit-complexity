## Why

Change `replace-laws-with-dynamic-and-static` lets a model state optimal control as a run objective and a game as
objectives that read each other's values. The library can only solve part of that. `OptimalControlSolver` runs a
deterministic run in continuous time, by a collocation and a forward-backward sweep that are both written in house,
although CasADi, a mature library, does direct collocation and multiple shooting with IPOPT and covers discrete time.
Nothing solves a game: the duopolies and oligopolies of the gallery compute their best responses by hand.

## What Changes

- `OptimalControlSolver` takes the run objectives of a `StaticLaw` in continuous and discrete time, through CasADi in
  a new extra `control`, with the methods `'collocation'` and `'shooting'`. The in-house collocation is removed.
- The method `'pontryagin'` keeps deriving the costates and the stationarity condition with Sage, and solves the
  two-point boundary problem with SciPy's `solve_bvp` in place of the in-house sweep, so it needs no extra.
- A run objective under noise is sampled by path-integral control: `OptimalControlSolver(method='path-integral')` draws
  paths with the noise of the system, weights each by `exp(-J / temperature)`, and updates the controls, over the
  solvers of stochastic differential equations the library has.
- A new `EquilibriumSolver` finds a Nash equilibrium of a game:
  - `'finite'` for players whose values have finite domains, through QuantEcon's normal-form solvers in a new extra
    `games`: support enumeration and Lemke-Howson for two players, McLennan-Tourky for more.
  - `'best-response'` for continuous values: each player minimises its objective with the others fixed, in turn, until
    no value moves by more than a tolerance.
  - `'kkt'` for continuous values with smooth objectives: the joint stationarity conditions of all players, derived
    with Sage, with their bounds smoothed, solved as one root problem.
  - `'open-loop'` for games whose objectives are run objectives, a differential game: the stationarity conditions of
    all players stacked into one CasADi problem, in the extra `control`.
- A game without an equilibrium solver no longer fails with `game-unsolved`: `EquilibriumSolver` is its default solver.
- The gallery's duopoly and oligopoly scripts state their firms as players and check the solver against their closed
  form equilibria.

## Capabilities

### New Capabilities

- `games`: the solutions of games stated as coupled objectives, the methods for finite, continuous, and differential
  games, and their results.

### Modified Capabilities

- `control`: the methods of optimal control, CasADi in place of the in-house collocation, discrete time, the
  boundary-value solve of Pontryagin's method, and path-integral control.
- `optional-extras`: the extras `control` and `games`.

## Impact

- `src/skcomplex/engine/solvers/_optimal_control.py` and a new `_equilibrium.py`, with a lowering of Sage expressions
  to CasADi beside the lowering to JAX.
- `pyproject.toml`: the extras `control` (`casadi` 3.8.2, released 2026-10-27, LGPL-3.0) and `games` (`quantecon`
  0.13.1, released 2026-10-17, MIT), in `all`. QuantEcon leaves the `references` group, since `games` holds it.
- The gallery's markets scripts, the user guide's control page, and a new page on games.
- This change follows `replace-laws-with-dynamic-and-static`.
