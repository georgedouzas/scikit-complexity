## ADDED Requirements

### Requirement: Linear replicator flow of a given matrix
The library SHALL provide `LinearReplicatorSystem` in `biology/evolution`, whose shares `population.x` of a group of
types follow `dx/dt = W x - (1^T W x) x` for a square `matrix` `W` the user gives, from equal shares or from given
shares `x` that sum to 1. The total of the shares SHALL stay 1, and for a primitive nonnegative `W` the shares SHALL
approach the Perron eigenvector of `W`, normalised to sum 1.

#### Scenario: Two-type quasispecies
- **WHEN** `LinearReplicatorSystem(matrix=[[1.0, 0.05], [0.05, 0.9]])` is simulated until `t = 100`
- **THEN** the last shares equal the Perron eigenvector of the matrix, normalised to sum 1, within `1e-4`, and the
  total of the shares is 1 within `1e-8` at every frame

#### Scenario: Autocatalytic attractor
- **WHEN** the matrix is the 0 or 1 catalytic matrix of four species in which species 0 and 1 catalyse each other,
  species 1 catalyses species 2, and species 3 has no catalyst
- **THEN** the share of species 3 decays to 0, and the shares of species 0, 1, and 2 approach the Perron eigenvector
  of the matrix

#### Scenario: Invalid matrix or shares
- **WHEN** the matrix is not square, has a negative off-diagonal entry, or the shares `x` have another length, a
  negative entry, or a total other than 1
- **THEN** `prepare` raises a validation error that names `LinearReplicatorSystem` and the parameter

#### Scenario: Recorded in the inventory
- **WHEN** the inventory check runs
- **THEN** the system registers as `linear_replicator` under `biology.evolution` with an implemented entry and a
  gallery example

### Requirement: Jain-Krishna dynamics on a given fixed network
`JainKrishnaSystem` SHALL take a catalytic `matrix`, nonzero at `(i, j)` when species `j` catalyses `i`, or `None` to
draw `G(n, p)` from `random_state`, and the option `network`, `'evolving'` to replace the least populated species
every `period` steps or `'fixed'` to keep the network so the populations approach its Perron eigenvector. The defaults
`matrix=None` and `network='evolving'` SHALL keep the current system.

#### Scenario: Fixed network reaches the Perron vector
- **WHEN** `JainKrishnaSystem(matrix=M, network='fixed')` is simulated for a catalytic matrix `M` with a cycle
- **THEN** the network keeps its links at every frame, and the last populations equal the Perron eigenvector of `M`,
  normalised to sum 1, within `1e-3`

#### Scenario: Given network that evolves
- **WHEN** `JainKrishnaSystem(matrix=M)` is simulated with the default `network='evolving'`
- **THEN** the first frame holds the links of `M`, and the least populated species is replaced every `period` steps

#### Scenario: Matrix of the wrong size
- **WHEN** the matrix is not square or its size differs from `n_species`, or `network` is another string
- **THEN** `prepare` raises a validation error that names `JainKrishnaSystem` and the parameter

#### Scenario: Default system unchanged
- **WHEN** `JainKrishnaSystem(n_species=10, random_state=1)` is simulated
- **THEN** its trajectory equals the one recorded before the change with the same seed
