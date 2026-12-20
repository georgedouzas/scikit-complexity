## Context

See proposal.md for the motivation. Paths are those after `reduce-library-to-core`, and laws are those of
`replace-laws-with-dynamic-and-static`. Facts as of 2026-12-20:

- `engine/solvers/_optimal_control.py` (851 lines) holds `OptimalControlSolver` with `method='collocation'`, direct
  trapezoidal or Hermite-Simpson collocation solved by `scipy.optimize.minimize` with SLSQP or trust-constr on 101
  nodes, and `method='pontryagin'`, which derives costates with Sage and runs a relaxed forward-backward sweep. It
  rejects discrete time and noise. Its private records are `_Control`, `_ControlProblem`, and `_ControlSolution`.
- `MinimizeSolver` and `RootSolver` solve static objectives and constraints with SciPy, and the linear programs run
  on HiGHS. `analysis/_linearization.py` gives LQR gains.
- There is no game solver. The gallery's `markets/_oligopoly.py` and `_duopoly.py` iterate best responses by hand.
- `replace-laws-with-dynamic-and-static` marks a problem `run-objective` or `game`, lists the players by the labels of
  their laws, and reports `game-unsolved` until a solver exists.
- The `learning` extra holds JAX, Optax, and Diffrax, and `engine/problems/_expression_printer.py` lowers Sage to JAX.

### Libraries surveyed

PyPI and GitHub were read on 2026-12-20.

| Library | Latest release | Licence | Verdict |
| --- | --- | --- | --- |
| CasADi 3.8.2 | 2026-10-27 | LGPL-3.0 | Taken for optimal control and open-loop games. Symbolic graphs a Sage tree lowers to, IPOPT and CVODES bundled, wheels for Linux x86 and aarch64 and macOS arm64, abi3 for 3.11 and later. |
| acados | not on PyPI | BSD-2 | Rejected: needs a C build. |
| do-mpc 5.1.2 | 2026-09-03 | LGPL-3 | Rejected: an MPC wrapper over CasADi that adds nothing for a whole run. |
| rockit-meco 0.6.7 | 2026-01-27 | LGPL-3 | Rejected: small, and a wrapper over CasADi. |
| Pyomo 6.11.0 (`pyomo.dae`) | 2026-11-19 | BSD-3 | Rejected: needs IPOPT installed apart. |
| GEKKO 1.3.3 | 2026-10-23 | MIT | Rejected: solves on a remote server by default, and its local binaries cover few platforms. |
| python-control 0.10.2 | 2025-07-05 | BSD-3 | Rejected: `control.optimal` wraps the SciPy minimisation the library already does. |
| dymos 1.16.0 | 2026-10-30 | Apache-2.0 | Rejected: needs models written as OpenMDAO components. |
| Drake 1.60.0 | 2026-12-15 | BSD | Rejected: a robotics stack with wheels for few platforms. |
| opty 1.5.0 | 2025-11-01 | BSD-2 | Rejected: no wheels, small. |
| pytorch-mppi 0.9.1 | 2026-03-15 | MIT | Rejected for path-integral control: Torch only and receding horizon only. |
| QuantEcon 0.13.1 | 2026-10-17 | MIT | Taken for finite games: normal-form games of any number of players. |
| nashpy 0.0.43 | 2025-11-06 | MIT | Rejected: two players only, a subset of QuantEcon. |
| pygambit 16.7.0 | 2026-07-11 | GPL-2.0+ | Rejected: GPL, and wheels for Windows only. |
| OpenSpiel 2.0.2 | 2026-08-12 | Apache-2.0 | Rejected: reinforcement learning for extensive-form games, heavy. |
| pyomo.mpec with PATH | n/a | PATH proprietary | Rejected: the PATH licence. |
| jaxopt 0.8.5 | 2025-04-14 | Apache-2.0 | Rejected: deprecated into Optax. |

No maintained library on PyPI solves Nash equilibria of continuous games or open-loop differential games, which is
why the methods `'best-response'`, `'kkt'`, and the stacking of `'open-loop'` are written in house. Path-integral
control is written in house because its one library, pytorch-mppi, needs Torch and covers receding horizons only, and
its update is a weighted mean over paths the library's SDE solvers already draw.

## Goals / Non-Goals

**Goals:**

- Every run objective that `replace-laws-with-dynamic-and-static` lets a user write has a solver: continuous or
  discrete time, deterministic or noisy.
- Every game it lets a user write has a solver: finite, continuous, or differential with open-loop strategies.

**Non-Goals:**

- Feedback Nash equilibria of differential games, which need coupled Riccati or Hamilton-Jacobi equations. A model
  that needs them is recorded as blocked by a change, as the Project Profile asks.
- Receding-horizon control. A run objective is solved over the whole run.
- Extensive-form games and learning in games, which `add-multi-agent-learning` covers.

## Decisions

- **CasADi through a lowering, beside JAX.** A Sage expression is lowered to `casadi.SX` by a printer that walks its
  tree, the same way `_expression_printer.py` lowers it to JAX, with one table from Sage operators to CasADi
  functions. `'collocation'` builds the problem on `casadi.Opti` with direct collocation, `'shooting'` with multiple
  shooting over CVODES, and discrete time with the recursion of the update. The multipliers of the dynamics come back
  as the costates of the result. Lowering to SymPy for opty, or to Pyomo, was rejected with the libraries.
- **Pontryagin through `solve_bvp`.** The Sage derivation stays, since CasADi does not give closed-form costates. The
  boundary problem it yields goes to `scipy.integrate.solve_bvp`, which replaces the 200 lines of the relaxed sweep.
- **Path-integral control.** For a run objective whose system holds noise, the method draws `paths` runs with the
  current controls through the system's SDE solver, computes the cost `J` of each, and moves the controls to the mean
  of the perturbed controls weighted by `exp(-J / temperature)`, for `iterations` rounds. `temperature`, `paths`, and
  `iterations` are its parameters.
- **One equilibrium solver with four methods.** `EquilibriumSolver(method=..., method_params=...)`, as the Project
  Profile pairs an option with its params. The default method follows the players: `'finite'` when every value in
  every `over` has a finite domain, `'open-loop'` when the objectives are run objectives, and `'kkt'` otherwise. The
  methods:
  - `'finite'` enumerates each player's strategies from the finite domains, evaluates the objectives over every
    profile into a payoff tensor, and calls QuantEcon. Over 10^6 profiles it stops with an issue that names the count.
  - `'best-response'` minimises each player's objective with `MinimizeSolver`'s machinery and the others fixed, in
    Gauss-Seidel order, until no value moves by more than `tol`, and stops after `max_iter` rounds with an error that
    names the last change.
  - `'kkt'` derives every player's gradient over its own values with Sage, smooths the bounds with the
    Fischer-Burmeister function, and solves the joint system with `scipy.optimize.root`.
  - `'open-loop'` derives each player's Hamiltonian and costates, stacks the dynamics and every player's stationarity
    conditions into one CasADi root problem, and solves it.
- **A frozen result.** `EquilibriumResult` holds the values of each player, each player's objective at the
  equilibrium, the method, the number of iterations, and for finite games every equilibrium found, as the Project
  Profile asks of values returned to users. It is what the solver's `state_` holds after a run.
- **Extras named after features.** `control` holds CasADi and `games` holds QuantEcon, since each serves one feature
  of any field. QuantEcon leaves the `references` group, which held it for one comparison test.

## Risks / Trade-offs

- [CasADi is LGPL-3.0] → It is an optional extra loaded through `load_extra`, as `mdtraj` was under the same licence.
- [Removing the in-house collocation drops optimal control from the core install] → `'pontryagin'` needs no extra,
  and the error for `'collocation'` without `control` names the extra.
- [A game may have no equilibrium or several] → `'finite'` returns all it finds, and the continuous methods return the
  one they reach from the start values, which the result names with the method.
- [Best responses may cycle] → `max_iter` bounds them, and the error names the cycle's last change and suggests
  `'kkt'`.

## Migration Plan

The extras and the solver land together. `OptimalControlSolver(method='collocation')` changes its backend, so the
tests of the `control` spec run before and after the swap with the same tolerances. Rollback is a revert.
