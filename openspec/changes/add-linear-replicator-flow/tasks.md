# Tasks

## 1. Linear replicator flow

- [ ] 1.1 Add `LinearReplicatorSystem` in `src/skcomplex/systems/biology/evolution/_linear_replicator.py`, a
  `StrategyElement` group `population` and one `Interaction` stating `RateLaw(x, W x - (1^T W x) x)`, export it from
  `skcomplex.systems.biology.evolution`, and verify its doctest on the two-type matrix of #117
- [ ] 1.2 Add the checks of the matrix and the shares to `_check`, and verify each invalid case with a test in
  `tests/systems/biology/evolution/test_linear_replicator.py`
- [ ] 1.3 Add tests for the two-type quasispecies scenario (Perron vector within `1e-4`, total 1 within `1e-8`) and
  the autocatalytic attractor scenario
- [ ] 1.4 Add the inventory entry `linear_replicator` under `biology.evolution` in `docs/overview/inventory.toml`, with
  the sources of Eigen 1971 and Jain and Krishna 1998, the primitives `rates`, `groups`, `interactions`, and
  `reductions`, and status `implemented`, and verify the inventory check passes
- [ ] 1.5 Add the gallery example `docs/examples/biology/evolution/plot_linear_replicator.py`, the quasispecies of a
  two-type `W` and the attractor of a fixed catalytic network against the Perron eigenvector, and verify
  `nox -s gallery` runs it

## 2. Jain-Krishna on a given network

- [ ] 2.1 Add the option `updates` to `AutocatalyticGrowthInteraction` in
  `src/skcomplex/systems/biology/evolution/_networks.py`, which states only the population map when false, and verify
  with a test that no node or edge changes over 100 steps when it is false
- [ ] 2.2 Add `matrix` and `network` to `JainKrishnaSystem`, with the checks of the wrong-size scenario, and verify the
  fixed-network, given-evolving-network, and invalid scenarios with tests in
  `tests/systems/biology/evolution/test_networks.py`
- [ ] 2.3 Verify with a seeded regression test that `JainKrishnaSystem(n_species=10, random_state=1)` keeps its
  trajectory
- [ ] 2.4 Document `matrix`, `network`, and the orientation of the matrix in the docstring of `JainKrishnaSystem`, add
  a fixed-network section to `docs/examples/biology/evolution/plot_jain_krishna.py`, and verify the doctest and the
  gallery run
- [ ] 2.5 Commit the work as conventional `feat` commits that reference #117, and verify `nox -s changelog` lists them

## 3. Verification

- [ ] 3.1 Run `nox -s checks`, the tests of the touched modules, and the strict docs build, and fix every finding
