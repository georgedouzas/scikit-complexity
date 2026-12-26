## MODIFIED Requirements

### Requirement: Analyses are functions of results
Every analysis of a trajectory, an array, or a graph SHALL be a public function of that result with keyword settings,
in the role of a function of `sklearn.metrics`, and SHALL return its values as a frozen result. Settings worth reusing
SHALL be bound by one helper in the role of `make_scorer`, which returns a callable a function such as `simulate` or an
experiment accepts.

#### Scenario: Measuring a trajectory
- **WHEN** a user calls `lyapunov(trajectory, kind='largest', variables=['x'])`
- **THEN** it returns the exponents, with no object to prepare or run

#### Scenario: Reusing settings
- **WHEN** a user binds an analysis with fixed settings and passes it to a sweep
- **THEN** the sweep applies it to the trajectory of every run
