## 1. Pair schedule of the Boltzmann wealth system

- [x] 1.1 Before the edit, record the wealth trajectory of `BoltzmannWealthSystem(n_agents=50, random_state=0)` until
  100 as a fixture under `tests/systems/economics/econophysics/`, and add the scenario "Sweeps unchanged" against it
- [x] 1.2 Add `update` with `UPDATES = (ScheduleKind.RANDOM_SEQUENTIAL, ScheduleKind.RANDOM_SITE)` and the
  default `'random-sequential'` to `BoltzmannWealthSystem` in
  `src/skcomplex/systems/economics/econophysics/_exchange.py`, the check in `_check`, and the law of `'random-site'`,
  `N` random ordered pairs of distinct agents per step, and verify "Geometric stationary law" (broke share within
  0.02 of 0.5, one-unit share within 0.02 of 0.25), "Unknown update", and wealth conservation under both schedules in
  `tests/systems/economics/econophysics/test_exchange.py`
- [x] 1.3 Document both schedules and their stationary laws in the docstring, naming them the sweep and the pair
  exchange, with a doctest of `update='random-site'`, and show both broke shares against `(1/2)^(w+1)` in
  `docs/examples/economics/econophysics/plot_boltzmann_wealth.py`; verify the doctest and the gallery check pass

## 2. Segregation observables of the Schelling system

- [x] 2.1 Add the setting `periodic` (default `True`) to `KINDS['like-share']` in
  `src/skcomplex/core/analysis/_neighbors.py`, dropping the neighbours outside the grid when it is `False` and
  averaging the share over the agents of a grid, and verify the scenarios "Fixed edges" (0.80625) and "Wrapping by
  default" (0.625) in
  `tests/core/analysis/test_neighbors.py` and that the docstring names the setting
- [x] 2.2 Add the observables `like_share` (through the like-share kernel with `empty=-1`, `diagonal=True`,
  `periodic=False`) and `largest_cluster` (`scipy.ndimage.label` per kind with a 3 by 3 structure) to
  `SchellingSystem` for the rules `'threshold'` and `'big-sort'`, added to the user's observables, and verify "Random
  start", "Segregation grows", and "Same value as the analysis" in `tests/systems/social/segregation/test_schelling.py`
- [ ] 2.3 Replace the hand-written like share of `tests/systems/social/segregation/test_schelling.py` and of
  `docs/examples/social/segregation/plot_schelling.py` with the recorded `like_share`, and plot `largest_cluster`;
  verify the tests and the gallery check pass
- [x] 2.4 Document both observables in the docstring of `SchellingSystem`, and verify its doctest lists them in a run

## 3. Lifespans and replacement in the Sugarscape

- [x] 3.1 Add `agent` to `SystemView.set_parameter` in `src/skcomplex/core/engine/solvers/_mesa.py`, setting the
  entry of a starting member of a per-member parameter and raising `SimulationError` for an agent created during the
  run, and verify both scenarios of "Rules set a parameter per member of one agent" in
  `tests/core/engine/solvers/test_mesa.py`, and that the protocol in `src/skcomplex/core/components/types.py` matches
- [x] 3.2 Before the edit, record the sugar and positions of `SugarscapeSystem(shape=(20, 20), n_foragers=50,
  random_state=0)` until 50 as a fixture under `tests/systems/economics/markets/`, and add "Defaults unchanged"
- [x] 3.3 Add the state `age` to `ForagerElement`, the per-member `lifespan` and the ageing law to
  `ForagingInteraction`, and `lifespan` and `replace` to `SugarscapeSystem` with death by age or hunger, and verify
  "Defaults unchanged" and "Extinction without replacement" in `tests/systems/economics/markets/test_sugarscape.py`
- [x] 3.4 Add the replacement in place with `renew=True`, new sugar, age 0, a random cell no forager holds, and new
  vision, metabolism, and lifespan set through `set_parameter(..., agent)`, and verify "Constant population with
  replacement" and "Replaced foragers draw new traits"
- [x] 3.5 Document `lifespan` and `replace` in the docstring of `SugarscapeSystem` with Downey's values `(60, 100)`,
  and add a panel of the stationary wealth distribution with replacement to
  `docs/examples/economics/markets/plot_sugarscape.py`; verify the doctest and the gallery check pass

## 4. Documentation of the rats

- [x] 4.1 Rewrite the docstring of `RatsSystem` in `src/skcomplex/systems/biology/collective_behaviour/_decisions.py`
  to state its reactions, name it a mean-field contagion of nervousness, and say it is not the comfort-zone rats of
  Gros (Sec. 4.3.1, which the issue cites as 4.3.4); check the source `Gr 4.3.1` of `rats` in
  `docs/overview/inventory.toml` against the book, and verify the doctests of the module and the inventory check pass

## 5. Checks

- [x] 5.1 Update the inventory entries `boltzmann_wealth`, `schelling`, and `sugarscape` in
  `docs/overview/inventory.toml` if their primitives change (`observables`), and verify the inventory check passes
- [ ] 5.2 Commit each part as a conventional `feat` commit (and `docs` for the rats), and verify `nox -s changelog`
  lists them
- [ ] 5.3 Run `nox -s checks`, the tests of the touched modules, and the strict docs build, and fix every finding
