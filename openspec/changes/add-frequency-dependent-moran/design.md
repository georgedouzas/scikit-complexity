# Design

## Context

`MoranProcessSystem._build_system` builds one `IndividualElement` group `population`, with the states `trait` and
`fitness`, and one `MoranStepInteraction`, a thin subclass of `EvolutionInteraction` with `strategy='trait'`,
`selection='proportional'`, `replacement='moran'`, and `change='step'`. Its `_evaluate(strategies, system)` returns
`(1 + advantage)^trait`, with `advantage` read through `system.get_parameter`. `EvolutionInteraction._breed_moran`
runs `N` events per generation: it selects a parent by the current fitness array, draws the dying member uniformly,
mutates the child, and calls `_evaluate_rows` on the child row only, then copies that value into `fitness[dying]`.
So the hook sees a population of one, and the fitness of the other members stays at the value of the start of the
generation. `_breed` then evaluates the whole population once at the end of the generation. The other replacements
replace the generation at once, so the end-of-generation evaluation is already current for them.

## Goals / Non-Goals

**Goals:**

- A Moran process whose fitness follows the payoffs of a 2 by 2 game at the current composition, event by event.
- An exact fixation probability that tests and the gallery compare runs against.
- A general hook in `EvolutionInteraction`, so other frequency-dependent Moran models need no copy of the loop.

**Non-Goals:**

- Games of more than two strategies, mutation between the two types, and structured populations (Moran on graphs).
- Fixation times and the Fermi or pairwise-comparison processes.
- Stopping a run at absorption. A run lasts `until`, and the recorded count shows the absorption.

## Decisions

- **An option of `MoranProcessSystem`, not a new system.** The issue offers both. One system keeps one inventory
  entry, one gallery example, and one fixation helper for both fitness models, and `payoff=None` keeps today's model.
  A second class would duplicate the constructor and the element. The two models are told apart by the value of
  `payoff`, as `ReplicatorDynamicsSystem` takes `payoff=None` for its default game.
- **The first row is the mutant.** The issue counts `i` individuals "of the first type" and starts from one
  cooperator, the first row of the prisoner's dilemma. The mutants of `MoranProcessSystem` are trait 1, so the first
  row and column of `payoff` belong to trait 1 and the second to trait 0. The docstring states it.
- **Parameters on the interaction.** `MoranStepInteraction` gains `payoff` (a tuple of tuples, a constructor setting,
  as `CatalysisInteraction` holds `topology`) and `w` (a declared parameter read through `get_parameter`, as
  `advantage`), so the system holds no model values of its own and the element holds only states. With a payoff it
  passes `evaluation='population'` to `EvolutionInteraction`.
- **Population evaluation in the core realization.** `EvolutionInteraction` gains `evaluation='offspring'` or
  `'population'`, a string option checked in `_check`. With `'population'`, `_breed_moran` writes the child, then calls
  `_evaluate_rows` on all strategies and replaces the whole fitness array before the next selection. The alternative,
  overriding `_breed_moran` in `MoranStepInteraction`, would put a second copy of the event loop in a model package.
  The cost is `N` evaluations of `N` rows per generation, so `'offspring'` stays the default.
- **Vectorised payoff.** `MoranStepInteraction._evaluate` counts `i = sum(trait == 1)` and returns `1 - w + w pi_A(i)`
  for trait 1 and `1 - w + w pi_B(i)` for trait 0, with the formulas of the proposal. At `i = 0` or `i = N` the
  undefined payoff of the absent type is never read. The formulas live once, in the static method
  `MoranStepInteraction._get_type_fitness(payoff, w, n_individuals, mutants)`, vectorised over the count, which
  `_evaluate`, the initial fitness of `_build_system`, the negative-fitness check, and the fixation helper all call.
- **The count as an observable.** `MoranProcessSystem` adds the default observable `mutants` to its `observables`
  default, as `DNAComputationSystem` declares its default `_observables`. It reduces `population.trait` by the module
  function `_count_mutants`, the number of members of trait 1, rather than by a sum, so with mutation, when the traits
  leave `{0, 1}`, `mutants` still counts trait 1 exactly.
- **Exact fixation by the product formula.** `get_fixation_probability()` reads `n_individuals`, `mutants`,
  `selection`, `payoff`, and `w` and returns a float from the products `prod_{j<=k} g_j / f_j` computed in NumPy in log
  space, so large `N` does not overflow. One formula serves both models: without a payoff the ratio `g_j / f_j` is
  `1 / (1 + selection)` at every `j`, which gives the closed form `(1 - r^-m) / (1 - r^-N)` and `m / N` when neutral.
  It runs `_check` first, and raises `ValidationError` when `mutation > 0`, because the process then has no absorbing
  state. The name follows the constitution, a method that returns a value it names begins with `get_`.
- **Checks.** `_check` of `MoranProcessSystem` raises `ValidationError` naming the system and the parameter for a
  `payoff` that is not 2 by 2 or has a negative fitness at some `i`, for `w` outside `[0, 1]`, and for a payoff given
  with nonzero `selection` or `mutation`. It also rejects a payoff with `n_individuals` below 2, where the payoffs
  divide by `N - 1 = 0`.

## Risks / Trade-offs

- [Population evaluation costs `O(N^2)` per generation] → Only the payoff model uses it. The 2 by 2 payoff needs only
  the count `i`, so each evaluation is a vectorised comparison.
- [Negative fitness for `w` near 1 and negative payoffs] → `_check` rejects a matrix whose fitness `1 - w + w pi` is
  negative at some `i`, naming `payoff` and `w`.
- [Statistical tests are flaky] → The fixation tests use fixed seeds and a tolerance of three standard errors of the
  binomial share.

## Migration Plan

None. The defaults `payoff=None` and `evaluation='offspring'` keep every current trajectory.
