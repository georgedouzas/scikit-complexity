## ADDED Requirements

### Requirement: Fitness of a genotype on the NK landscape
`NKLandscapeSystem` SHALL provide `get_fitness(genome)`, which returns the fitness of a genome on the landscape that
its `n_bits`, `k`, and `landscape_seed` fix and its climbers walk. The genome SHALL be an integer whose bit `l` is
locus `l`, or a sequence of `n_bits` bits with locus 0 first.

#### Scenario: Same landscape as the climbers
- **WHEN** `NKLandscapeSystem(climbers=5, n_bits=10, k=2, landscape_seed=0, random_state=0)` is prepared
- **THEN** `get_fitness` of the genome of every climber equals the fitness state of that climber

#### Scenario: Integer and bits agree
- **WHEN** `get_fitness` is called with `5` and with the bits `[1, 0, 1, 0, 0, 0, 0, 0, 0, 0]` on `n_bits=10`
- **THEN** both calls return the same value, which lies in `[0, 1]`

#### Scenario: Invalid genome
- **WHEN** the genome is a negative integer, an integer of `2^n_bits` or more, or a sequence of another length or with
  an entry other than 0 or 1
- **THEN** a validation error is raised that names `NKLandscapeSystem` and `genome`

### Requirement: Full NK landscape for small genomes
`NKLandscapeSystem` SHALL provide `get_landscape()`, which returns the array of the `2^n_bits` fitnesses indexed by
the integer genome, equal to `get_fitness` of every genome, and SHALL raise a validation error naming `n_bits` when
`n_bits` exceeds 20.

#### Scenario: Landscape of ten bits
- **WHEN** `get_landscape()` is called on a system with `n_bits=10`
- **THEN** it returns 1024 values, and value `g` equals `get_fitness(g)` for every `g`

#### Scenario: Genome too long
- **WHEN** `get_landscape()` is called on a system with `n_bits=21`
- **THEN** a validation error is raised that names `n_bits`

### Requirement: Local maxima of the NK landscape
`NKLandscapeSystem` SHALL provide `get_local_maxima()`, which returns the sorted integer genomes whose fitness exceeds
the fitness of every genome one bit away, under the limit on `n_bits` of `get_landscape()`.

#### Scenario: Single peak without epistasis
- **WHEN** `get_local_maxima()` is called with `n_bits=10` and `k=0`
- **THEN** it returns exactly one genome, the genome of the largest value of the landscape

#### Scenario: Random landscape
- **WHEN** `get_local_maxima()` is called with `n_bits=10` and `k=9` for 20 values of `landscape_seed`
- **THEN** the mean count is within 10 percent of `2^10 / 11`

#### Scenario: Climbers end on maxima
- **WHEN** the climbers of a system with `n_bits=8` have climbed until no flip raises their fitness
- **THEN** the genome of every climber is in `get_local_maxima()`
