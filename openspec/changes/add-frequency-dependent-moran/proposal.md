# Proposal

## Why

Issue #132: `MoranProcessSystem` simulates the Moran process with a constant fitness per type, `(1 + s)` to the power
of the trait. Evolutionary game theory needs the frequency-dependent version, in which the fitness of an individual
depends on the current composition of the population through a payoff matrix, so the fixation probability of a single
mutant depends on the game. The fixation of cooperators in the prisoner's dilemma and the snowdrift game, the
one-third law, and the comparison of finite-population fixation with the replicator dynamics of the same game all need
it.

What the code offers today (checked on the `development` branch after `simplify-user-specs`):

- `MoranProcessSystem(*, n_individuals=50, mutants=1, selection=0.0, mutation=0.0, ...)` in
  `src/skcomplex/systems/biology/evolution/_finite_populations.py` takes a selection coefficient but no payoff matrix.
  Its `MoranStepInteraction._evaluate` returns `(1 + advantage)^trait`, which reads no other member.
- `EvolutionInteraction(replacement='moran', evaluate=...)` of `skcomplex.systems.general.agents` cannot stand in for
  it. Its `_breed_moran` evaluates only the one offspring row after each birth and death, so `evaluate` sees a
  population of one member, and the fitness of the other members is not re-evaluated within a generation.
- No helper returns an exact fixation probability. The docstring of `MoranProcessSystem` states the constant-fitness
  formula `(1 - 1 / r^m) / (1 - 1 / r^N)`, but no code returns it.

The issue asks for, with `i` individuals of the mutant type in a population of `N`:

- the payoffs `pi_A(i) = (a (i - 1) + b (N - i)) / (N - 1)` and `pi_B(i) = (c i + d (N - i - 1)) / (N - 1)` of the
  payoff matrix `[[a, b], [c, d]]`, with no self-interaction;
- the fitnesses `f = 1 - w + w pi`, with the selection intensity `w`;
- one individual reproducing with probability proportional to fitness and replacing one chosen uniformly at random;
- a run that records `i(t)` and whether the mutant fixes, and a helper that returns the exact fixation probability
  `rho = 1 / (1 + sum_k prod_j g_j / f_j)`.

Minimal example of the issue: `N = 10`, the prisoner's dilemma `payoff = [[3, 0], [5, 1]]`, `w = 0.1`, and one
cooperator give a fixation probability close to `0.0432`, against `1 / N = 0.1` for a neutral mutant. The formula
gives `0.043152`, checked numerically.

## What Changes

- `MoranProcessSystem` gains the parameters `payoff`, a 2 by 2 payoff matrix whose first row and column belong to the
  mutants (trait 1) and second to the residents (trait 0), or `None` for the constant fitness of today, and `w`, the
  selection intensity, default `1.0`. With a payoff matrix the fitness of every individual is `1 - w + w pi` of its type
  at the current count `i`, re-evaluated after every birth and death.
- `MoranProcessSystem` records the observable `mutants`, the count `i(t)` of individuals of trait 1 at every frame,
  so fixation reads as `i = N` and loss as `i = 0` at the last frame.
- `MoranProcessSystem.get_fixation_probability()` returns the exact fixation probability of its `mutants` initial
  mutants without mutation: the product formula for a payoff matrix, and `(1 - 1 / r^m) / (1 - 1 / r^N)` with
  `r = 1 + selection`, or `m / N` when neutral, otherwise.
- `EvolutionInteraction` gains the option `evaluation`, `'offspring'` (default, today's behaviour) or `'population'`,
  by which the Moran replacement re-evaluates the fitness of every member from the whole population after every birth
  and death, so `evaluate` can depend on the composition of the population. The other replacements already evaluate
  the whole population once per generation.
- A gallery section of the Moran example plots the fixation probability of a cooperator in the prisoner's dilemma and
  in the snowdrift game against `w`, the exact value against the share of fixed runs.

Not breaking: `payoff=None` and `evaluation='offspring'` keep every current result.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds the frequency-dependent Moran process, its recorded mutant count, and its exact fixation
  probability.
- `general-realizations`: adds the population-wide re-evaluation of fitness to the Moran replacement of
  `EvolutionInteraction`.

## Impact

- Code: `src/skcomplex/systems/biology/evolution/_finite_populations.py` (`MoranProcessSystem`,
  `MoranStepInteraction`), `src/skcomplex/systems/general/agents/_evolution.py` (`EvolutionInteraction`).
- Tests: `tests/systems/biology/evolution/test_finite_populations.py`, `tests/systems/general/agents/test_evolution.py`.
- Docs: `docs/examples/biology/evolution/plot_moran_process.py` and the `moran_process` entry of
  `docs/overview/inventory.toml`.
- No new dependencies.
