## ADDED Requirements

### Requirement: Master stability function of a flow or a map
`lyapunov` of kind `'master-stability'` SHALL follow the orbit of one uncoupled copy of a flow or a map from its
initial state, with the tangent dynamics `J_g − α J_h` for every `α` of the setting `alphas`, re-orthonormalised by QR,
and SHALL return the largest transverse exponent per `α` in `exponents`, with the values of `α` in `alphas`.

#### Scenario: Identity coupling shifts the spectrum
- **WHEN** a user takes the master stability function of the Lorenz-63 system with `σ = 10`, `ρ = 28`, `β = 8/3`,
  the identity as `J_h`, and `alphas = [0, 1, 2]`
- **THEN** the exponents are within 0.05 of `0.906`, `-0.094`, and `-1.094`

#### Scenario: Rössler flow coupled through x
- **WHEN** a user takes the master stability function of `RosslerSystem` with `a = b = 0.2` and `c = 5.7`, coupled
  through `rossler.x`, for `alphas = [0, 1, 10]`, averaged over 300 time units after a transient of 50
- **THEN** the exponent at `α = 0` is within 0.03 of the largest Lyapunov exponent of the flow, the exponent at `α = 1`
  is below -0.2, and the exponent at `α = 10` is above 0.05

#### Scenario: Coupled maps
- **WHEN** a user takes the master stability function of the logistic map at `r = 4` with the function
  `coupling=lambda x: [[4 - 8 * x[0]]]`, the derivative of the map itself, as for a coupled map lattice, for
  `alphas = [0, 0.5]`
- **THEN** the exponents are within 0.01 of `ln 2` and of `ln 2 + ln 0.5`, which is 0

### Requirement: The coupling of the master stability function is a matrix, names, or a function
The setting `coupling` SHALL take `J_h` as a square matrix over the state components in the order of the state, as
the dotted names of the coupled components, which stand for a diagonal matrix with ones on those components, or as a
function of the state vector that returns the matrix. A matrix of another size SHALL raise `AnalysisError`, naming
the size it needs and the state components.

#### Scenario: Names and matrix agree
- **WHEN** a user takes the master stability function of `RosslerSystem` once with `coupling=['rossler.x']` and once
  with `coupling=np.diag([1, 0, 0])`
- **THEN** both give the same exponents within 1e-12

#### Scenario: Matrix of the wrong size
- **WHEN** a user gives a 2 by 2 coupling matrix for a flow of three components
- **THEN** it raises `AnalysisError`, whose message names the size 3 and the components `rossler.x`, `rossler.y`, and
  `rossler.z`

#### Scenario: Missing settings
- **WHEN** a user takes the kind `'master-stability'` without `coupling` or without `alphas`
- **THEN** it raises `AnalysisError`, whose message names the missing setting

### Requirement: A sweep of the master stability function compiles once
The kind `'master-stability'` SHALL compile the tangent dynamics of a system once, with `α` as a parameter, so that the
exponents of every `α` of a call reuse one compiled function.

#### Scenario: Many values of the coupling
- **WHEN** a user takes the master stability function of the Rössler flow for 50 values of `α`, after one call
- **THEN** the tangent dynamics compile once for the 50 values, and every exponent equals that of a call with that
  `α` alone within 1e-12
