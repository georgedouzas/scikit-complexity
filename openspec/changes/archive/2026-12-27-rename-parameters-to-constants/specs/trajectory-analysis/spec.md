## MODIFIED Requirements

### Requirement: Orbit diagrams and basins come from sweeps
The analysis layer SHALL build orbit diagrams over a range of a param and basin stability estimates over initial
conditions, from experiment sweeps.

#### Scenario: Period doubling
- **WHEN** a user builds the orbit diagram of the logistic map for r in [2.8, 4]
- **THEN** the diagram has one point per r below 3, two between 3 and 3.449, and four between 3.449 and 3.544

### Requirement: Repeated Lyapunov spectra reuse their compiled tangent dynamics
`lyapunov_spectrum` SHALL compile the tangent dynamics of a system structure once, with the constants as an argument,
so repeated calls on systems of the same structure do not compile again.

#### Scenario: A sweep of a one-dimensional map
- **WHEN** a user computes the spectrum of the logistic map for 10 values of `r` with 2000 iterations each, after one
  call
- **THEN** the 10 calls take less than 1 second together, and each exponent equals the exponent of a fresh call

### Requirement: Aperiodic orbits have period 0
`orbit_diagram` SHALL report a period of 0 for a param value whose kept values never repeat within the rounding.

#### Scenario: Chaotic logistic map
- **WHEN** an orbit diagram of the logistic map keeps 64 values at r equal to 3.9
- **THEN** its period is 0, while r equal to 3.2 gives 2

### Requirement: Orbit diagrams scan many values quickly
`orbit_diagram` SHALL scan the logistic map over 1200 param values with 1000 transient steps in a few seconds when
it runs vectorized, and its docstring SHALL point large scans to the vectorized run.

#### Scenario: Scan time
- **WHEN** the vectorized scan runs on a laptop
- **THEN** it finishes in under 10 seconds with the same orbits as separate runs

### Requirement: A sweep of the master stability function compiles once
The kind `'master-stability'` SHALL compile the tangent dynamics of a system once, with `α` as a constant, so that the
exponents of every `α` of a call reuse one compiled function.

#### Scenario: Many values of the coupling
- **WHEN** a user takes the master stability function of the Rössler flow for 50 values of `α`, after one call
- **THEN** the tangent dynamics compile once for the 50 values, and every exponent equals that of a call with that
  `α` alone within 1e-12
