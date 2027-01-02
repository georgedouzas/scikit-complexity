## MODIFIED Requirements

### Requirement: Data converts to one labelled structure
The library SHALL turn a dict of `name: (times, values)`, a pandas DataFrame indexed by time, an `xarray.Dataset` and a
`TrajectoryResult` into an `xarray.Dataset`, through the public function `as_dataset` of `skcomplex.systems`, which
`prepare`, `simulate` and the experiments call on the data they receive. Any other input SHALL raise a
`ValidationError` that names the accepted types.

#### Scenario: Observed series as a dict
- **WHEN** a user calls `as_dataset({'population.x': ([0.0, 1.0, 2.0], [10.0, 14.0, 19.0])})`
- **THEN** the result is an `xarray.Dataset` with the variable `population.x` over the dimension `time`, whose
  coordinate is `[0.0, 1.0, 2.0]`

#### Scenario: A table of forcing
- **WHEN** a user calls `as_dataset` on a DataFrame indexed by time with the columns `forcing.F` and `forcing.G`
- **THEN** the result holds both columns as variables over `time`

#### Scenario: An unknown input
- **WHEN** a user passes a list of numbers as data
- **THEN** a `ValidationError` names the accepted types of data

### Requirement: Start data sets states before the run
A variable with the role start SHALL set its state before the run, one value per member or one shared value, and the
run SHALL start at the time of the start data, or at 0 when it has none. A named starting value, such as `'ground'` for
the whole state of a quantum system, SHALL be accepted as today.

#### Scenario: Opinions of voters
- **WHEN** a voter system built from a group `voters` on `nx.star_graph(10)` and an update law is prepared with data
  `{'voters.opinion': x0}` and simulated
- **THEN** the opinions of the first frame equal `x0`

#### Scenario: Ground state of a chain
- **WHEN** a spin chain is prepared with data `{'chain.state': 'ground'}` and simulated
- **THEN** it starts from the lowest eigenstate of its Hamiltonian
