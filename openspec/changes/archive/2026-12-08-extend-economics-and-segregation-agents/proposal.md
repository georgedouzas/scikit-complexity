## Why

Issue #115 lists four gaps of the agent-based economics and segregation systems:

1. **`BoltzmannWealthSystem`** has no schedule option. `inspect.signature(BoltzmannWealthSystem)` is
   `(n_agents=100, *, label='system')`, and it runs only random-sequential sweeps, in which every agent with wealth
   gives one unit. Random-pair (asynchronous) exchange, whose stationary law is the geometric Boltzmann-Gibbs law,
   has to be written by hand. With sweeps, 0.456 of the agents end up broke against the geometric 0.5. Request:
   `schedule='pair' | 'sweep'`.
2. **`SchellingSystem`** records no segregation index. `SchellingSystem().observables` is `[]`, and the recorded names
   are only the threshold, the relocation probability, and the count. Request: an observable for the mean share of
   like neighbours (Downey), and optionally the largest one-kind cluster.
3. **`SugarscapeSystem`** has no finite lifespans or replacement (Downey: ages uniform on 60 to 100). The signature
   has no lifespan parameter, so the stationary wealth distribution cannot be reproduced.
4. Minor: **`RatsSystem`** is a contagion model, not Gros's comfort-zone rats (Sec. 4.3.4). Document the model, or add
   Gros's variant.

All four still hold on the current code (2026-12-07, after `simplify-user-specs`):

- `BoltzmannWealthSystem` takes `n_agents`, `label`, `random_state`, and the run settings, and no schedule. Its law
  `_give` draws a partner for every trader and runs the pairs in a random permutation. 500 agents run until 2000
  leave a broke share of **0.463** averaged over frames 1000 to 2000, against 0.5 for the geometric law of mean 1.
- `SchellingSystem(random_state=0).observables` is `()`, and a run records only `relocation.probability`,
  `relocation.threshold`, `relocation.kind`, and `residents.count`. The like share is computed by hand in
  `tests/systems/social/segregation/test_schelling.py` and in the gallery example.
- `SugarscapeSystem` has no parameter on age or lifespan; foragers die only by starvation and are never replaced.
- `RatsSystem` is the two-state jump process of calm and nervous rats with spontaneous alarm, contagion, and calming,
  and its docstring does not say that it differs from the comfort-zone rats of Gros.

## What Changes

- `BoltzmannWealthSystem` gains `update`, a schedule spelled in the one vocabulary of schedules, `ScheduleKind` (the
  name `schedule` already holds the scheduled parameter values of every system, as `VoterSystem` names its schedule
  `update`): `'random-sequential'`, the default, is the present sweep, in which every agent with wealth gives one unit in a new
  random order; `'random-site'` is the pair exchange the issue asks for, in which a step is `n_agents` exchanges, each
  from an agent drawn at random to another random agent, the first giving one unit when it has any. The pair exchange
  gives the geometric stationary law. The issue's words `'sweep'` and `'pair'` name the same two schedules, and the
  docstring gives both.
- `SchellingSystem` records the observables `like_share`, the mean share of like neighbours of the residents in
  Schelling's Moore neighbourhood within the grid, and `largest_cluster`, the share of the residents in the largest
  connected cluster of one kind, under the rules `'threshold'` and `'big-sort'`.
- The like share of `neighbors(kind='like-share')` gains the setting `periodic`, so a grid with fixed edges, like
  Schelling's, is measured without wrapping. The observable reuses that kernel.
- `SugarscapeSystem` gains `lifespan`, `None` (the default, immortal foragers, as now) or the bounds of a uniform
  lifespan such as `(60, 100)`, and `replace`, whether a forager that dies of age or hunger is replaced by a new
  random forager on a random empty cell, with vision, metabolism, sugar, and lifespan drawn anew. Foragers gain the
  state `age`, and `ForagingInteraction`, which holds vision and metabolism per member, holds the lifespan per
  member too.
- The view of the agent rules can set a parameter per member of one agent, so a replaced forager takes a new vision,
  metabolism, and lifespan.
- `RatsSystem` documents its model, a mean-field contagion of nervousness, and states that the comfort-zone rats of
  Gros (Sec. 4.3.1 of the 2015 edition; the issue cites 4.3.4, which is Opinion Dynamics) are another model, which
  this change does not add.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds requirements for the pair schedule of the Boltzmann wealth system, the segregation observables
  of the Schelling system, and the lifespans and replacement of the Sugarscape.
- `agent-analysis`: adds the setting of the like share for grids with fixed edges.
- `agent-based-modeling`: adds setting a parameter per member of one agent during a run.

## Impact

- Code: `src/skcomplex/systems/economics/econophysics/_exchange.py`,
  `src/skcomplex/systems/social/segregation/_schelling.py`, `src/skcomplex/systems/economics/markets/_sugarscape.py`,
  `src/skcomplex/systems/biology/collective_behaviour/_decisions.py` (docstring),
  `src/skcomplex/core/analysis/_neighbors.py` (`periodic`), and `src/skcomplex/core/engine/solvers/_mesa.py`
  (`SystemView.set_parameter` with an agent).
- Tests under `tests/systems/economics`, `tests/systems/social/segregation`, `tests/core/analysis/test_neighbors.py`,
  and `tests/core/engine/solvers`.
- Docs: the gallery examples of the Boltzmann wealth, Schelling, and Sugarscape systems, and their inventory entries.
- Not breaking: every new parameter defaults to the present behaviour. Schelling runs record two more observables.
  The like share of a grid becomes the mean over agents that its docstring states, so a wrapped grid with empty cells
  gives a slightly different value than the former mean over neighbour pairs; a full wrapped grid and a network are
  unchanged.
- No new dependencies. SciPy's `ndimage.label` gives the clusters.
