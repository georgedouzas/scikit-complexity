## 1. Values per member on the interactions

- [x] 1.1 Add failing tests in `tests/systems/physics/active_matter/test_active_passive.py` for the scenarios "Own
  target speed", "Own noise", and "Own flocking strength", built from `TargetSpeedInteraction` and
  `VelocityFlockingInteraction` with arrays per member, and verify they fail on the current code
- [x] 1.2 Make `mu`, `v0`, and `eta` of `TargetSpeedInteraction` in
  `src/skcomplex/systems/physics/active_matter/_active_passive.py` `Annotated[npt.ArrayLike, PerMember('target'), ...]`,
  remove `active`, and set the laws `mu (v0 - |v|) v / |v|` and the noise `eta`, and verify the tests of 1.1 on
  propulsion pass on the Numba backend and on the default backend
- [x] 1.3 Make `alpha` of `VelocityFlockingInteraction` per member, remove `activity`, and verify the flocking test of
  1.1 and `test_active_passive_flocking_flocks_from_the_velocities_of_both_kinds_without_itself` pass
- [x] 1.4 Update the docstrings and doctests of both interactions to the per-member values, and verify the module's
  doctests pass

## 2. Second population of the system

- [x] 2.1 Before the edit, save the trajectory of `ActivePassiveFlockingSystem(n_agents=114, random_state=0)` until 5
  as a test fixture under `tests/systems/physics/active_matter/`, and add the scenario "Defaults unchanged" against it
- [x] 2.2 Add `passive_alpha`, `passive_v0`, `passive_eta`, and `passive_mu` to `ActivePassiveFlockingSystem`, expand
  them with the first population into arrays per member in `_build_system`, and verify "Defaults unchanged" and the
  existing tests of the module pass
- [x] 2.3 Turn the observables into numeric observables over the first `n_active` members, with polarization 0 for an
  empty or resting first population, and verify the existing scenarios "Active agents gather" and "Active agents stay
  mixed without flocking" still pass
- [x] 2.4 Accept `0 <= n_active <= n_agents` in `_check`, and verify the scenario "Only the second population" and the
  error for `n_active = n_agents + 1` with tests
- [x] 2.5 Add tests for the scenarios "Panicked crowd" and "Passive agents flock when asked", and verify they pass
- [x] 2.6 Document the second population in the docstring of `ActivePassiveFlockingSystem`, naming section 10.5 and
  the calm and panicked values, and verify the doctest passes

## 3. Docs and checks

- [x] 3.1 Update `docs/examples/physics/active_matter/plot_active_passive_flocking.py` to read the kinds from the
  first `n_active` members instead of `propulsion.active`, and verify the gallery check runs it
- [x] 3.2 Add a section on the panicked crowd of section 10.5 to `plot_active_passive_flocking.py`, with calm
  `(1, 0.02, 0.1)` and panicked `(0.1, 0.05, 10)` agents, add the source `Ch 10.5` to the `active_passive_flocking`
  entry of `docs/overview/inventory.toml`, and verify the inventory and gallery checks pass (the gallery allows one
  example per system, so the crowd is not its own example)
- [x] 3.3 Commit as a conventional `feat` commit with a `BREAKING CHANGE` footer that names the removed `active` and
  `activity`, and verify `nox -s changelog` lists it
- [x] 3.4 Run `nox -s checks`, the tests of `tests/systems/physics/active_matter`, and the strict docs build, and fix
  every finding
