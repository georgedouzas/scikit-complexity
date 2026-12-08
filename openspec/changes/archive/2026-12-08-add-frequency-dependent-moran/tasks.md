# Tasks

## 1. Population evaluation of the Moran replacement

- [x] 1.1 Add the option `evaluation` (`'offspring'` or `'population'`) to `EvolutionInteraction` in
  `src/skcomplex/systems/general/agents/_evolution.py`, checked in `_check`, and documented in the class docstring,
  and verify with a test in `tests/systems/general/agents/test_evolution.py` that an unknown value raises
  `ValidationError` naming `evaluation`
- [x] 1.2 Make `_breed_moran` re-evaluate the whole population after every event when `evaluation='population'`, and
  verify the frequency-dependent fitness scenario with a test whose `evaluate` returns the share of each strategy
- [x] 1.3 Verify with a seeded regression test that the default `evaluation='offspring'` gives the same strategies and
  fitness as before the change

## 2. Frequency-dependent Moran process

- [x] 2.1 Add `payoff` and `w` to `MoranStepInteraction` in
  `src/skcomplex/systems/biology/evolution/_finite_populations.py`, with `_evaluate` returning `1 - w + w pi` from
  the count of trait 1, and verify with a test that the fitness of every member after one event equals the formula at
  the new count
- [x] 2.2 Add `payoff` and `w` to `MoranProcessSystem`, passed to the interaction, with the checks of the invalid payoff
  scenario in `_check`, and verify each check with a test in
  `tests/systems/biology/evolution/test_finite_populations.py`
- [x] 2.3 Add the default observable `mutants`, the count of trait 1, to `MoranProcessSystem`, and verify the count and
  absorption scenarios with tests
- [x] 2.4 Add `MoranProcessSystem.get_fixation_probability()` with the product formula in log space and the constant
  fitness formula, raising `ValidationError` for nonzero `mutation`, and verify with tests that the prisoner's dilemma
  of #132 gives `0.04315` within `1e-5`, the neutral cases give `m / N`, and `selection=0.5` gives the closed form
- [x] 2.5 Add a seeded test that the share of fixed runs of the prisoner's dilemma of #132 matches
  `get_fixation_probability()` within three binomial standard errors, and that the neutral game matches `1 / N`
- [x] 2.6 Verify with a seeded regression test that `MoranProcessSystem(n_individuals=10, selection=0.5)` keeps its
  trajectory
- [x] 2.7 Update the docstring of `MoranProcessSystem` (payoff, `w`, the row order, `mutants`, the fixation helper) with
  a doctest of `get_fixation_probability()` on the prisoner's dilemma, and verify the doctest runs

## 3. Documentation

- [x] 3.1 Add a section to `docs/examples/biology/evolution/plot_moran_process.py` that plots the fixation probability
  of one cooperator against `w` for the prisoner's dilemma and the snowdrift game, exact against simulated, and verify
  `nox -s gallery` runs the example
- [x] 3.2 Add the source of frequency-dependent fixation (Nowak et al. 2004, Nowak 2006 ch. 6) and the primitive
  `observables` to the `moran_process` entry of `docs/overview/inventory.toml`, and verify the inventory check passes
- [x] 3.3 Commit the work as conventional `feat` commits that reference #132, and verify `nox -s changelog` lists them

## 4. Verification

- [x] 4.1 Run `nox -s checks`, the tests of the touched modules, and the strict docs build, and fix every finding
