## Context

`sweep(system, params, *, design, n, replicates, scoring, ..., random_state, executor, verbose)` in
`experiments/_sweep.py` runs a system over rows of constants from bounds or a design, with replicates, scorers,
and executors, and returns a dict of the scores of every run, as `cross_validate` returns. A scorer is the path of a
state or an observable, or a function of a trajectory. After `system-data-and-run-query`, a run is `simulate(horizon)`
and the experiments take `horizon` instead of `until` and `dt`. `calibrate` fits constants to data with optuna, pyabc,
and numpyro. A name without a dot, such as `r` or the nested `growth__r`, is set with `set_params` and the copy is
prepared again, and a dotted path, such as `population.x`, sets a value of a component on one prepared copy, so a search
can reuse the same row handling.

`LeniaSystem` in `computer_science/automata/_lenia.py` runs Lenia with ring kernels. Pair forces in the current core are
an `Interaction` bound with `among=` and `within=Neighborhood('radius', {'radius': r})`, whose laws read the two members
of a pair as `s.first` and `s.second`. The particle helpers of `shared/physics/particles` belong to another field, so
particle life uses only core components.

## Goals / Non-Goals

**Goals:**
- One experiment that searches constants for diverse behaviour, with the standard quality-diversity algorithms taken
  from a maintained library, and the goal exploration of the artificial-life papers.
- One analysis that measures open-endedness in the two senses the papers use.
- A probe whose constant is a matrix, so the search handles shaped constants.

**Non-Goals:**
- A pretrained vision-language embedding inside the core. The user passes the embedding. Torch and open_clip are not
  added here.
- The curriculum and the gradient inner loop of 2402.10236, which train an initial pattern to reach a goal through a
  differentiable run. `identify` of `add-learning-foundation` and the training settings of `GradientDescentSolver`
  already fit differentiable runs, and goal exploration here perturbs constants only.
- `sensorimotor_lenia`, Lenia with an obstacle channel. It is a probe of the curriculum, which is out of scope.
- Supervised target search of ASAL. `calibrate` already fits a target, and an embedding-based loss is a user function.

## Decisions

### Placement

| Component | Placement step | Where | Domains that use it |
| --- | --- | --- | --- |
| `diversity_search`, `DiversitySearchResult` | 2, an experiment the layer runs over any system | `skcomplex.experiments` | artificial life, robot morphology and control in engineering, design of materials and molecules in chemistry, exploration of ecological and economic regimes, policy design in social systems |
| `open_endedness`, `OpenEndednessResult` | 2, an analysis that reads trajectories by their tags | `skcomplex.analysis` | artificial life, the evolution of technologies and cultures, the training of learning systems, long runs of evolutionary models in biology |
| `ParticleLifeSystem` | 3, one system | `computer_science/automata/_particle_life.py` | computer science |

### The search

- Signature: `diversity_search(system, params, *, descriptors, objective=None, method='map-elites',
  method_params=None, iterations=100, batch=32, horizon=None, random_state=None, executor='serial', verbose=0)`.
  Settings that every method reads are keywords, and the settings of one method are in `method_params`, read through
  `get_method_params` with the defaults of `METHOD_PARAMS`: `'map-elites'` and `'cma-me'` take `cells`, the cells per
  descriptor, 10 by default, `'novelty'` takes `k`, the nearest neighbours, and `threshold`, the novelty threshold, and
  `'goal-exploration'` takes `scale`, the share of the bounds of its Gaussian noise. An unknown method or setting raises
  `ValidationError` naming `diversity_search`, as every experiment with methods does. `params` are bounds as in
  `sweep`, by constant name or dotted path. A matrix constant, such as the `matrix` of particle life, is given as one
  pair of bounds per entry in an array of its shape, so the search moves every entry and sets the whole matrix.
- `descriptors` is a dict from a name to a pair `(scorer, (low, high))`, where the scorer is read as in the `scoring` of
  `sweep` and the range sets the bounds of the archive. `objective` is a scorer or `None`, which scores every run as 1.
  The experiment checks both at the start of the call, with errors that name `diversity_search` and the descriptor.
- Runs go through the same private runner as `sweep`, so executors, outputs, and seeds behave the same. Rows that
  change only dotted paths reuse one prepared copy, and rows that change constants by name prepare their copy again,
  as in `sweep`.
- The system is not an estimator of pyribs or of scikit-learn. The search calls pyribs and scikit-learn inside the
  experiment, and no system gains `fit`, `predict`, or `ask` and `tell`.
- A constant may be the weight vector of a `learned_function` or of a `PolicyInteraction` of
  `add-learning-foundation`, given one pair of bounds for every entry. `'cma-me'` searches it as covariance matrix
  adaptation does in neuroevolution, and the archive keeps policies or learned laws that behave differently.
- `'map-elites'` uses `ribs.archives.GridArchive`, `ribs.emitters.GaussianEmitter`, and `ribs.schedulers.Scheduler`.
  `'cma-me'` swaps the emitter for `EvolutionStrategyEmitter` with the improvement ranker. `'novelty'` uses
  `ProximityArchive` with the settings `k` and `threshold`.
- `'goal-exploration'` is written in the module. The first batch draws random rows. Every next row draws a goal
  uniformly in the descriptor bounds, finds the nearest archived run with `sklearn.neighbors.NearestNeighbors`, and adds
  Gaussian noise of the setting `scale` to its constants inside the bounds. pyribs has no goal-conditioned emitter, so
  this loop is a short private method of the result builder.
- The frozen `DiversitySearchResult`, whose docstring lists its fields, holds `params`, `descriptors`, and
  `objectives` of the archive as arrays, `coverage` (filled cells over
  all cells, or for the proximity archive the share of a reference grid within the novelty threshold), `qd_score` (the
  sum of the objectives shifted to be positive), `diversity` (the mean distance to the nearest other archived
  descriptor, equation 4 of 2412.17799), and `history`, these values per iteration.

### Open-endedness

- Signature: `open_endedness(source, *, kind='historical-novelty', kind_params=None, embedding=None, variables=None,
  random_state=None)`. `embedding` is a function from a frame to a vector, read by both kinds. The settings of one kind
  are in `kind_params`, listed with their defaults in `KINDS`: `'observer'` takes `observer`, `checkpoints`, `window`,
  and `alpha`, and `'historical-novelty'` takes none.
- `'historical-novelty'`: the embedding defaults to the flattened frame of the named variables, scaled to unit norm.
  The novelty of frame `T` is `1 - max_{T' < T} cos(z_T, z_T')`, and the score is its mean over frames after the first,
  the expectation of equation 3 of 2412.17799 with its sign turned so that larger means more open-ended.
- `'observer'`: artefacts are the embedded frames. For every `t` in the setting `checkpoints`, a clone of the setting
  `observer` (default `sklearn.mixture.GaussianMixture(n_components=4)`) is fitted to the artefacts up to `t`, and `l(t,
  T)` is the mean of `-score_samples` over the setting `window` around `T`. Any estimator with `fit` and `score_samples`
  serves, such as `KernelDensity` or a density model the user writes. Novelty holds when the Spearman correlation of
  `l(t, T)` with `T` is positive with a p-value below `alpha` for most checkpoints `t`, and learnability when the
  correlation of `l(t, T)` with `t` is negative in the same sense. The frozen `OpenEndednessResult` holds the matrix,
  both correlations per checkpoint, and the verdicts.

### Libraries surveyed

- `ribs` (pyribs) 0.12.1, released 2026-11-07, is chosen. It is the reference library of quality diversity, with grid,
  CVT, and proximity archives and the emitters of MAP-Elites, CMA-ME, and CMA-MAE, written on NumPy.
- `qdax` 0.5.0, released 2025-05-27, implements the same algorithms on JAX, but it releases less often and expects the
  evaluation to be a JAX function, which most systems of the library are not.
- `evosax` 0.3.2, released 2026-10-11, gives evolution strategies but no archives. It is not needed, since CMA-ME comes
  with pyribs.
- No maintained library implements intrinsically motivated goal exploration over the constants of a simulator, so it
  is written in the module.

### Particle life

`ParticleLifeSystem(n_species=4, n_particles=400, matrix=None, core=0.3, cutoff=1.0, friction=0.5, force=1.0, box=40.0,
random_state=None)`. One `Element('particles', constants={'n_members': n_particles}, space=ContinuousSpace(...))` on a
periodic square holds the position, named after the axes of the space, and the integer `species`. The velocity is the
derivative of the position, not a value of its own. One `Interaction` on the view `space=Neighborhood('radius',
{'radius': cutoff})` of `particles` sets `DynamicLaw` rates on the second derivative of the position of each member of a
pair, with the force `F(r) = r / core - 1` for `r < core` and `a_ij (1 - |2 r - 1 - core| / (1 - core))` for
`core <= r < 1`, in units of `cutoff`, along the unit vector between the pair, times `force`, where `a_ij` is the entry
of `matrix` at the species of the two members, read as a lookup table. The matrix, `core`, and `force` are constants of
that interaction. A second `Interaction` whose laws read the particles by path gives the friction as
`DynamicLaw(target=s.get_value('particles.x', order=2), rate=-friction * s.get_value('particles.x', order=1))`. A
`matrix` of `None` draws entries uniformly in `[-1, 1]` from `random_state`. The force is not symmetric, so it is a rate
law and not a pair energy `StaticLaw` objective. If the entry of a matrix constant cannot be read at the species of two
members, the system is recorded as blocked and a change for that primitive is opened, as the constitution asks.
Primitives: `particles`, `groups`, `interactions`, `continuous-spaces`, `numeric-functions`, `draws`. Its tuned horizon
is the private class attribute `_horizon`, as `system-data-and-run-query` asks.

## Risks / Trade-offs

- [Searches run thousands of simulations] → The executor runs them in parallel, the gallery uses small systems, and
  the guide gives the cost per iteration before the call.
- [Grid archives grow with the power of the number of descriptors] → The docstring advises two or three descriptors,
  and `'novelty'` for more.
- [Observer verdicts depend on the observer] → The verdicts are relative to the observer by definition, and the result
  records the observer and its settings.

## Migration Plan

None. The new functions add to the surface.

## Open Questions

- Should the CVT archive of pyribs be offered as a fourth option for many descriptors? The design starts with grids
  and the proximity archive.
