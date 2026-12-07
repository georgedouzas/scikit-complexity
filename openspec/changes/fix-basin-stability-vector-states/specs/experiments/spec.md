## ADDED Requirements

### Requirement: Basin stability samples every component of a vector state
`basin_stability` SHALL draw every component of a state that is not a scalar, a vector or the states of the members
of a group, on its own from the range of its path, and SHALL record one entry per component in every row, labelled
`path[i]`. The serial and the vectorised runs SHALL start from the same drawn states.

#### Scenario: Two components off the diagonal
- **WHEN** a user runs `basin_stability` with seed 0 and 200 initial states over `{'bob.x': (-2, 2)}` on a system
  whose element `bob` holds a state `x` of shape `(2,)`
- **THEN** every row holds `bob.x[0]` and `bob.x[1]`, the runs start from those two values, and fewer than 1 percent
  of the rows have `|bob.x[0] - bob.x[1]| < 1e-9`

#### Scenario: Vectorised runs match the serial runs
- **WHEN** the same call runs with `vectorized=True` and with `vectorized=False` and the same seed
- **THEN** both results hold the same rows and the same labels

#### Scenario: Nodes of a network element
- **WHEN** a user runs `basin_stability` over `{'elements.x': (-2, 2)}` on `TippingCascadeNetworkSystem` on a path of
  two nodes
- **THEN** the two nodes of every run start from the two values `elements.x[0]` and `elements.x[1]` of its row

### Requirement: Experiments accept indexed paths
Every experiment that takes dotted paths SHALL accept an indexed path `path[i]`, or `path[i, j]` for a state of two
axes, that names one component of a vector state or one member of a group. An indexed path SHALL override the value
or range of its whole path for that component, and a component no path names SHALL keep the initial value of the
system. An index out of range or an index on a scalar SHALL raise `ValidationError` naming the path and its shape.

#### Scenario: Per-component ranges
- **WHEN** a user runs `basin_stability` over `{'bob.x[0]': (-2, 2), 'bob.x[1]': (5, 6)}` on a system whose state
  `bob.x` has shape `(2,)`
- **THEN** every run starts with its first component in `[-2, 2]` and its second in `[5, 6]`

#### Scenario: One component given
- **WHEN** a user runs `basin_stability` over `{'bob.x[1]': (5, 6)}` on a system whose state `bob.x` starts at
  `[1.0, 1.5]`
- **THEN** every run starts with its first component at 1.0 and its second in `[5, 6]`

#### Scenario: Index out of range
- **WHEN** a user runs `basin_stability` over `{'bob.x[2]': (-2, 2)}` on a system whose state `bob.x` has shape
  `(2,)`
- **THEN** it raises `ValidationError`, whose message names `bob.x[2]` and the shape `(2,)`

### Requirement: Classifiers of process runs are checked before the runs
With `executor='process'`, `basin_stability` SHALL check that its classifier can be pickled before it starts any run,
and SHALL raise `ExperimentError` otherwise, whose message names the classifier and tells the user to define it at
module level or to use `executor='thread'`. A classifier defined at module level SHALL run on processes.

#### Scenario: Module-level classifier on processes
- **WHEN** a script with a main guard runs `basin_stability(MagneticPendulumSystem, {'x': (-2, 2), 'y': (-2, 2)},
  cls, n=4, until=1, executor='process')` with a classifier `cls` defined at module level
- **THEN** it returns fractions that sum to 1 and raises no `AttributeError` about a local object

#### Scenario: Lambda classifier on processes
- **WHEN** a script runs the same call with a lambda classifier
- **THEN** it raises `ExperimentError` before any run, whose message names the classifier, module level, and
  `executor='thread'`

### Requirement: Basin labels keep their type
`basin_stability` SHALL keep every label as its classifier returned it, so a classifier MAY return any hashable value,
such as a string, a number, or a tuple, and the fractions and errors SHALL be keyed by those values.

#### Scenario: Tuple labels
- **WHEN** a user runs `basin_stability` of `LogisticGrowthSystem` with a classifier that returns `('a', 1)`
- **THEN** the labels are tuples and the fractions are `{('a', 1): 1.0}`
