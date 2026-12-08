# Design

## Context

`ClimberElement._get_nk_tables(seed, n, k)` draws `np.random.default_rng(seed).random((n, 2^(k+1)))` once per
`(seed, n, k)` through an `lru_cache`, and `ClimberElement._get_nk_fitness(genome, n, k, seed)` averages, over the
loci, the entry of each locus indexed by its bit and the bits of the next `k` loci, cyclically. `ClimbingInteraction`
holds `n`, `k`, and `seed` as declared parameters and calls the fitness at every flip, and
`NKLandscapeSystem._build_system` calls it for the initial fitness of every climber. `NKLandscapeSystem` holds
`n_bits`, `k`, and `landscape_seed`, independent of `random_state`, which draws only the initial genomes. Ready-made
systems expose few public methods, and the constitution requires `get_` for a method that returns a value it names.

## Goals / Non-Goals

**Goals:**

- The landscape the climbers walk, as public values a user can count and plot.
- One implementation of the landscape, shared by the climbing, the system, and the methods.

**Non-Goals:**

- Other landscape families, such as the NKCS coupling of `NKCSSystem` or Rough Mount Fuji. They can follow the same
  pattern later.
- Measures of ruggedness beyond local maxima, such as autocorrelation or adaptive walk lengths.

## Decisions

- **Methods of the system, not functions of the package.** The landscape is fixed by three parameters of
  `NKLandscapeSystem`, so methods read them and need no repetition of `n_bits`, `k`, and `landscape_seed`. They work
  on an unprepared system, because the landscape does not depend on `prepare`. A module function in the way of
  `neutral_network` was considered, but it would take the same three numbers and a seed convention the user must keep
  in step with the system.
- **Names.** `get_fitness`, `get_landscape`, and `get_local_maxima`, by the constitution's `get_` rule, where the
  issue writes `fitness` and `landscape`. `get_local_maxima` returns the genomes and not only their number, as the
  count is their length and the genomes are needed to compare with where climbers end.
- **Private static methods of the climbing.** `_get_nk_tables` and `_get_nk_fitness` leave `ClimberElement`, so the
  element holds only its states, and become private static methods of `ClimbingInteraction` with the same arguments
  and values. Private module functions were planned first, but the constitution makes a function that classes read a
  method of the first class that reads it, here `ClimbingInteraction`, which `NKLandscapeSystem` calls by its name, and
  `check_classes_own_the_functions_they_read` enforces it. The vectorised landscape is the body of
  `NKLandscapeSystem.get_landscape`, its only reader: it computes all genomes at once from `np.arange(2^n)` with bit
  shifts and fancy indexing into the tables, and `get_fitness` on an integer keeps the scalar path.
- **Limit of 20 bits.** `2^20` values take 8 MiB. Above it `get_landscape` and `get_local_maxima` raise
  `ValidationError` naming `n_bits`, and `get_fitness` still works for any `n_bits`.
- **Strict maxima.** A local maximum exceeds every one-bit neighbour. Ties have probability zero with continuous
  tables, and the docstring states the rule.

## Risks / Trade-offs

- [Floating-point differences between the vectorised and the scalar path] → Both sum the same entries in the same
  locus order and divide by `n`, and a test compares them exactly on `n_bits=10`.
- [Statistical scenario on the mean count] → Fixed seeds `0` to `19`, and a tolerance of 10 percent, three times the
  spread seen on five seeds.

## Migration Plan

None. The private helpers move, and no public name changes.
