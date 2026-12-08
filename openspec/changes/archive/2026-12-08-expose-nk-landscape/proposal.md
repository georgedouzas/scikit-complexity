# Proposal

## Why

Issue #116: the NK landscape of `NKLandscapeSystem` and the fitness of a genotype are both private. The Evolution and
games chapter counts local maxima, `2^N / (N + 1)` at `K = N - 1`, on hand-built landscapes because of this, instead
of on the landscape the climbers of the system walk.

What the code offers today (checked on the `development` branch after `simplify-user-specs`):

- `NKLandscapeSystem(*, climbers=50, n_bits=10, k=2, landscape_seed=0, ...)` in
  `src/skcomplex/systems/biology/evolution/_finite_populations.py`. The issue's snippet
  `NKLandscapeSystem(5, n=10, k=2, seed=0)` predates the keyword-only signature, and today reads
  `NKLandscapeSystem(climbers=5, n_bits=10, k=2, landscape_seed=0)`.
- The landscape exists only as the private static methods `ClimberElement._get_nk_tables(seed, n, k)`, the random
  contribution tables, and `ClimberElement._get_nk_fitness(genome, n, k, seed)`, the fitness of one genome encoded as
  an integer whose bit `l` is locus `l`. `ClimbingInteraction` and `_build_system` call them.
- No public `F(genome)`, no full landscape of `2^n` values, and no count of local maxima exist. The private helper
  works: on its landscapes with `n = 10`, `K = 0` has 1 local maximum and `K = 9` has 92.4 on average over 5 seeds,
  against `2^10 / 11 = 93.1`.
- The tables are a method of an element, though the constitution keeps elements to their states and model values on
  the interactions.

The issue asks for a public `fitness(genome)` and a `landscape()` returning all `2^n` values for small `n`, plus
optionally a count of local maxima.

## What Changes

- `NKLandscapeSystem.get_fitness(genome)` returns the fitness of a genome, given as an integer whose bit `l` is locus
  `l` or as a sequence of `n_bits` bits with locus 0 first, on the landscape of `n_bits`, `k`, and `landscape_seed`.
- `NKLandscapeSystem.get_landscape()` returns the array of the `2^n_bits` fitnesses, indexed by the integer genome, and
  raises a validation error above `n_bits = 20`.
- `NKLandscapeSystem.get_local_maxima()` returns the sorted integer genomes whose fitness exceeds that of every
  one-bit mutant, so their count is the length of the array.
- The tables and the fitness move from `ClimberElement` to private static methods of `ClimbingInteraction`, read by
  `ClimbingInteraction`, `NKLandscapeSystem`, and the new methods, with the same values. The method names follow the
  constitution's `get_` rule, where the issue writes `fitness` and `landscape`.
- The NK gallery example counts the local maxima against `k` and compares `k = n - 1` with `2^n / (n + 1)`.

Not breaking: the landscape values and every trajectory stay the same.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `model-library`: adds the public fitness, landscape, and local maxima of the NK landscape system.

## Impact

- Code: `src/skcomplex/systems/biology/evolution/_finite_populations.py` (`ClimberElement`, `ClimbingInteraction`,
  `NKLandscapeSystem`).
- Tests: `tests/systems/biology/evolution/test_finite_populations.py`.
- Docs: `docs/examples/biology/evolution/plot_nk_landscape.py`.
- No new dependencies.
