## ADDED Requirements

### Requirement: Interactions read their declarations again when an attribute is replaced
An interaction SHALL keep the variables it declares from data between reads, and SHALL read them again once one of its
attributes is set to another object, as `set_params` does.

#### Scenario: Roles replaced
- **WHEN** an interaction that declares variables from its `roles` is given new `roles` through `set_params`
- **THEN** its declarations follow the new roles

#### Scenario: Growing network
- **WHEN** a run grows its network many times without changing its interactions
- **THEN** each interaction reads its declarations once, and each growth validates the system once

### Requirement: Numba reductions search the same neighbours once
The Numba backend SHALL run a metric neighbour search once per evaluation of its reductions, and every later reduction
over the same members and neighbourhood SHALL reuse its neighbours, with the same results as separate searches.

#### Scenario: Components of a vector force
- **WHEN** a system sums a vector over the neighbours within a radius, one reduction per component
- **THEN** the generated code searches those neighbours once, and the trajectory equals that of the NumPy backend
