# Tasks

## 1. Rebase and extras

- [ ] 1.1 Once `replace-laws-with-dynamic-and-static` is archived, rebase the `control` delta of this change on the
  main spec it left, and verify `openspec validate add-control-and-equilibrium-solvers --strict` passes
- [ ] 1.2 Add the extras `control` (`casadi>=3.8.2`) and `games` (`quantecon>=0.13.1`) to `pyproject.toml`, `EXTRAS`,
  and `all`, move QuantEcon out of the `references` group, relock with `pdm lock -G :all --update-reuse`, and verify
  `pdm lock --check` and `nox -s extras` pass for both

## 2. Optimal control

- [ ] 2.1 Add the lowering of Sage expressions to `casadi.SX` beside the JAX printer, and verify a test that lowers
  every operator of the printer's table and compares the values at random points within 1e-12
- [ ] 2.2 Run `'collocation'` and `'shooting'` through `casadi.Opti`, in continuous and discrete time, return the
  multipliers of the dynamics as costates, remove the in-house collocation, and verify the scenarios of the `control`
  spec, the continuous and discrete Riccati agreements, the bang-bang harvest, and the missing extra
- [ ] 2.3 Solve the boundary problem of `'pontryagin'` with `scipy.integrate.solve_bvp` in place of the sweep, and
  verify the Riccati agreement in the core install
- [ ] 2.4 Add `'path-integral'` with `paths`, `temperature`, and `iterations`, over the SDE solvers, and verify the
  noisy Riccati agreement within 5e-2 and the repeat with a seed
- [ ] 2.5 Update the user guide's control page for the four methods and run objectives, and verify `nox -s docs` passes

## 3. Games

- [ ] 3.1 Add `EquilibriumSolver` with `method` and `method_params`, its default method by the players, the frozen
  `EquilibriumResult`, and make it the default solver of a game in place of the issue `game-unsolved`, and verify the
  scenarios of the default solver and the method that does not fit
- [ ] 3.2 Add `'finite'` through QuantEcon with the profile limit, and verify matching pennies, a two-player
  coordination game with three equilibria, a three-player game through McLennan-Tourky, and the missing extra
- [ ] 3.3 Add `'best-response'` and `'kkt'`, and verify the Cournot quantities within 1e-6 for both and the cycle
  error of `'best-response'`
- [ ] 3.4 Add `'open-loop'` through CasADi, and verify the linear-quadratic differential game against the coupled
  open-loop Riccati equations within 1e-3
- [ ] 3.5 Write the gallery's duopoly and oligopoly scripts with their firms as players and check the solver against
  their closed forms, add a user guide page on games, and verify `nox -s "gallery-run(field='economics')"` and
  `nox -s docs` pass

## 4. Constitution

- [ ] 4.1 Add the extras `control` and `games` and `EquilibriumSolver` to the Project Profile, as a MINOR version, and
  verify the Profile's extras agree with `pyproject.toml`

## Workflow follow-up

- Archive the change, commit, and close its issue.
