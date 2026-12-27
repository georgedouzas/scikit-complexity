## MODIFIED Requirements

### Requirement: Laws are written as scikit-learn estimators
Both laws SHALL derive from scikit-learn's `BaseEstimator` through the private `BaseLaw`. Their constructor SHALL take
every field by keyword and only store each argument unmodified under its own name, and `get_params`, `set_params`, and
`clone` SHALL work on them. A positional argument SHALL raise `TypeError`. A law SHALL check its fields in `_check`,
never in its constructor.

#### Scenario: Positional arguments
- **WHEN** a user writes `DynamicLaw(s.x, -s.g)`
- **THEN** a `TypeError` is raised

#### Scenario: Parameters of a law
- **WHEN** a user builds `DynamicLaw(target=s.x, rate=-s.k * s.x)` and calls `get_params()`
- **THEN** the result maps `target` to `s.x` and `rate` to `-s.k * s.x`, and every other field to `None` or `''`

#### Scenario: A cloned law
- **WHEN** a user clones that law and calls `set_params(rate=-s.x)` on the clone
- **THEN** the clone holds the new rate, and the first law keeps `-s.k * s.x`

#### Scenario: Checks wait for the owner
- **WHEN** a user builds `DynamicLaw(target=s.x, rate=-s.x, update=0)`
- **THEN** the law is created without error, and preparing the interaction that states it raises the error that
  `update` excludes `rate`

### Requirement: Settings of a term go in its params dict
`noise_params` SHALL take `convention`, `process`, `conserved`, and `hurst`, `update_params` SHALL take `source`,
`neighborhood`, `reads`, `rule`, `rule_params`, `arrays`, `score`, `stochastic`, `activity`, and `order`, and the
`objective_params` of a `StaticLaw` SHALL take `infeasible` and `duals`, each with the meaning of the field of the same
name before this change, and `order` that of the key of `schedule_params`. A key outside these SHALL be a validation
issue that names the law.

#### Scenario: Fractional noise
- **WHEN** a law holds `noise=s.sigma` and `noise_params={'hurst': 0.7}`
- **THEN** the increments of the run are positively correlated, as with `hurst=0.7` before this change

#### Scenario: Unknown key
- **WHEN** a law holds `update_params={'schedule': 'random'}`
- **THEN** validation reports an issue that names the law, the key `schedule`, and the solver param `schedules`

### Requirement: Run settings belong to the solver
The order of updates SHALL be solver params that name laws by label: `schedules` keyed by label for
`IterationSolver` and `LatticeSolver`, and the `laws` of each phase in the `phases` of `IterationSolver` and
`MesaSolver`. A label that a solver names and no law has SHALL be a validation issue `law-unknown`.

#### Scenario: A random schedule
- **WHEN** a lattice rule labelled `copy` runs under `LatticeSolver(schedules={'copy': 'random-sequential'})`
- **THEN** its cells update one at a time in a random order at each step, as the schedule on the law did

#### Scenario: A phase by label
- **WHEN** a count labelled `count` and its copy labelled `copy` run under
  `IterationSolver(phases={'count': {'laws': ['count']}, 'copy': {'laws': ['copy']}})`
- **THEN** the copy reads the count of the same step

#### Scenario: An unknown label
- **WHEN** a solver names `schedules={'walk': 'sequential'}` and no law is labelled `walk`
- **THEN** validation reports an issue with the code `law-unknown` that lists the labels of the laws
