## Context

- `BoltzmannWealthSystem` (`src/skcomplex/systems/economics/econophysics/_exchange.py`) builds the group `traders`
  and an inline `Interaction('gifts', laws=lambda s: [UpdateLaw(s, self._give)])`. `_give` draws a partner for every
  trader with `pairs(traders, traders, random_state, 'partners')` and runs the pairs in a random permutation, so
  every trader with wealth gives once per step.
- `SchellingSystem` (`src/skcomplex/systems/social/segregation/_schelling.py`) holds the kinds as the per-member
  parameter `relocation.kind` of `RelocationInteraction`, on a `LatticeSpace(boundary='fixed', capacity=1)`. Its
  `observables` default to `()`. `neighbors(kind='like-share')` of `src/skcomplex/core/analysis/_neighbors.py`
  computes the mean per-agent like share of a grid of states, with `empty` and `diagonal`, but wraps the grid with
  `np.roll`, which a fixed-edge grid does not.
- `SugarscapeSystem` (`src/skcomplex/systems/economics/markets/_sugarscape.py`) holds vision and metabolism per
  member on `ForagingInteraction`, and removes starved foragers with
  `BirthDeathInteraction('starvation', death=_is_starved)`. `BirthDeathInteraction` can renew a dying agent in place
  (`renew=True`, `values=...`), which sets states only.
- `SystemView.get_parameter(name, agent)` of `src/skcomplex/core/engine/solvers/_mesa.py` reads a per-member value of
  one agent by its place among the starting members, while `SystemView.set_parameter(name, value)` sets a whole
  parameter only.
- `RatsSystem` (`src/skcomplex/systems/biology/collective_behaviour/_decisions.py`) is the two-state jump or rate
  model of calm and nervous rats, inventory source `Gr 4.3.1`.

## Goals / Non-Goals

**Goals:**
- Pair exchange as an option, with the sweep kept as the default so seeded runs do not change.
- Segregation observables recorded by every Schelling run of the two kind-based rules, computed by the same kernel
  as the analysis.
- Finite lifespans and replacement of foragers, with new traits drawn on replacement.

**Non-Goals:**
- Gros's comfort-zone rats. `RatsSystem` is documented, and the variant is left to a later change (open question).
- Segregation observables of the rule `'blocks'`, whose dwellers are of one kind.
- Inheritance of traits on replacement (Sugarscape's sexual reproduction).

## Decisions

- **Decided (user, 2026-12-07): a schedule option of `BoltzmannWealthSystem`, with the sweep as the default.** A
  string option `update`, checked in `_check` against the module constant
  `UPDATES = (ScheduleKind.RANDOM_SEQUENTIAL, ScheduleKind.RANDOM_SITE)` with a `ValidationError` that lists them.
  It is named `update`, not `schedule`, because every `BaseSystem` already reads `schedule` as the scheduled values of
  its parameters during a run, and `VoterSystem` names its schedule of the same kind `update` (found during
  implementation).
  The values are spelled in `ScheduleKind`, which `simplify-user-specs` made the one vocabulary of every owner that
  orders updates, each owner taking the subset that applies to it, so the issue's `'sweep'` is `'random-sequential'`,
  one update of every agent in a new random order, and its `'pair'` is `'random-site'`, as many agents drawn at
  random. New words `'sweep'` and `'pair'` would give a second name to concepts the vocabulary already names. The
  default is the sweep, as decided, so seeded runs do not change. Under `'random-site'` the law draws
  `giver = integers(N, size=N)` and `receiver = (giver + integers(1, N, size=N)) % N`, distinct by construction, and
  applies the gifts one after another with `transfer`, so the order of exchanges within a step matters as in the
  asynchronous model. `'random-sequential'` keeps `_give` untouched, so its seeded runs are equal. Neither schedule
  has settings, so there is no `update_params`. A Mesa activation option was considered, but the pair exchange
  changes who gives, not only the order, so it is a schedule of the system's law.
- **Schelling observables.** For the rules `'threshold'` and `'big-sort'`, `_build_system` sets the observables
  `like_share` and `largest_cluster`, added to those the user gives, as `ActivePassiveFlockingSystem` sets its own with
  `system.set_params(observables=...)`. Both rebuild the grid of kinds from the residents' cells and
  `relocation.kind`, with -1 for empty cells. A function observable `f(t, values)` is refused for a system with agents,
  so both are reductions of the group `residents` with no variable, whose reduction receives the residents' views and
  reads each one's cell and its place among the starting members (found during implementation). `like_share` calls
  the public `neighbors(kind='like-share')` with `empty=-1`, `diagonal=True`, and `periodic=False`, since a system
  module must not import a private name of the core, so the analysis and the observable cannot drift.
  `largest_cluster` labels each kind with `scipy.ndimage.label` and a 3 by 3 structure and divides the largest label
  count by the number of residents. SciPy is a dependency already; no in-house labelling.
- **`periodic` of the like share.** `KINDS['like-share']` gains `periodic: True`. Without wrapping, a neighbour
  outside the grid is no neighbour, so it drops out. On a grid the like share is the mean over the agents of their
  shares, as the docstring and the scenario "Fixed edges" (0.80625) define it; the kernel before this change averaged
  over neighbour pairs, which equals the mean over agents only when every agent has as many occupied neighbours, as on
  a full wrapped grid. A network keeps the share of like ends over its edges. Wrapping stays the default, so results
  of full wrapped grids are unchanged, and results of wrapped grids with empty cells move from the pair mean to the
  agent mean (found during implementation).
- **Lifespans.** `ForagerElement` gains the state `age` (0 at the start). `ForagingInteraction` gains `lifespan`, per
  member with `PerMember('target')`, default `inf`, and a third law that ages the forager by one after it burns.
  `SugarscapeSystem` gains `lifespan: tuple[int, int] | None = None` and `replace: bool = False`, draws integer
  lifespans uniformly within the bounds, and the death test of `starvation` becomes "starved or older than its
  lifespan". With `lifespan=None` and `replace=False` the laws and draws equal today's, and the extra law only adds the
  state `age`, so the scenario "Defaults unchanged" compares sugar and positions.
- **Decided (user, 2026-12-07): replaced foragers draw fresh traits, in place.** With `replace=True`, `starvation`
  runs with `renew=True` and a `values` function that gives new sugar uniform in `[low_sugar, high_sugar]`, `age=0`,
  and moves the agent to a random cell no forager holds (every cell holds a patch agent, so
  `system.get_random_empty_cell()` finds none; found during implementation). The new traits, drawn from the ranges of
  the system, integers for the vision and the lifespan, are
  set with `system.set_parameter('foraging.vision', v, agent)`, and the same for `metabolism` and `lifespan`, since
  they are values per member of `ForagingInteraction` and the element holds only states. Renewing in place keeps each
  forager's entry among the starting members, which per-member values need; removing and creating agents would not,
  since created agents have no entry. Inheriting the traits of the dead forager was the alternative, and stays a
  non-goal.
- **`set_parameter` with an agent.** `SystemView.set_parameter(name, value, agent=None)` sets the entry of the agent of
  a per-member parameter, through the same lookup of its place that `get_parameter` uses, and raises a
  `SimulationError` for an agent created during the run. It is the write half of an existing read, in the core.
- **`RatsSystem` docstring.** The docstring states the reactions (spontaneous alarm, contagion proportional to the
  nervous share, calming), names the model a mean-field contagion, and says it is not the comfort-zone rats of Gros
  (Sec. 4.3.1). The inventory source is checked against the book: Gros (2015) treats the comfort-zone rats in
  Sec. 4.3.1 itself, and Sec. 4.3.4 is Opinion Dynamics, so the issue's 4.3.4 is a mis-citation and `Gr 4.3.1` stays.
- **Placement.** `periodic` and `set_parameter` are step 2, core analysis and the engine view, used across fields.
  The schedule, observables, lifespans, and replacement are step 3, recipes in their subfields.

## Risks / Trade-offs

- [The stationary Gini of a finite Sugarscape fluctuates] → The scenario compares two windows of 100 frames with a
  tolerance of 0.03, and the gallery example averages over seeds.
- [Two more observables in every Schelling run cost time] → They are a few NumPy and SciPy calls on a 2D array per
  frame; the test of the 40 by 40 grid checks the run stays within its present budget.
- [Pair exchange with many agents is a Python loop] → `N` transfers per step, the same count as today's sweep.
- [Users of the issue look for `'sweep'` and `'pair'`] → The docstring names both schedules by those words too, and
  the `ValidationError` of an unknown schedule lists the two values.

## Migration Plan

None. Every new parameter defaults to the present behaviour, and Schelling runs gain two recorded names.

## Open Questions

- Whether a later change should add Gros's comfort-zone rats as a separate system. This change only documents
  `RatsSystem`.
