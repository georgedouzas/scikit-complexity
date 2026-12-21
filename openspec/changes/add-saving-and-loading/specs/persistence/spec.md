## Purpose

Lets a user keep a system, the data and runs it made, and the tables of its experiments on disk in portable files, and
load them back later, on another machine or with another version of the library, to read or to rerun them.

## ADDED Requirements

### Requirement: Systems are saved as descriptions of their parameters
`save_system(system, path)` SHALL write a JSON file that holds a format name, a format version, the version of the
library, and the description of the system: the import path of its class and its parameters as `get_params(deep=False)`
returns them, with every nested estimator described in the same way.

#### Scenario: System of a module
- **WHEN** a user copies `LotkaVolterraSystem` from its gallery script to a module `ecology`, saves
  `LotkaVolterraSystem(prey=10.0, random_state=0, solver='scipy_ode', solver_params={'method': 'LSODA'})` and loads the
  file
- **THEN** the loaded system is a `LotkaVolterraSystem`, it is not prepared, and its parameters equal those of the saved
  system

#### Scenario: Readable file
- **WHEN** a user saves `LotkaVolterraSystem()` and reads the file with `json.load`
- **THEN** the file names the format version 1, the version of the library, and the class
  `ecology:LotkaVolterraSystem`

### Requirement: Loaded systems are unprepared copies of the saved ones
`load_system(path)` SHALL return an unprepared system of the saved class whose parameters, and those of every nested
estimator, equal the saved ones. Saving a prepared system SHALL write its settings and nothing it derived.

#### Scenario: Prepared system
- **WHEN** a user prepares `LotkaVolterraSystem(random_state=0)`, saves it, and loads the file
- **THEN** the loaded system is not prepared, and its parameters equal those of the saved system

#### Scenario: Nested system of components
- **WHEN** a user saves a `System` that holds a `LotkaVolterraSystem` and a `System` of an `Element` and an
  `Interaction` whose laws are a module-level function, and loads the file
- **THEN** the loaded system holds the same nested systems, element, and interaction, each with the parameters of the
  saved one

#### Scenario: Every system of the gallery
- **WHEN** a gallery script calls `check_system` of `shared.checks` on its system
- **THEN** the system is saved and loaded, and its loaded parameters equal the saved ones

#### Scenario: Class of a script
- **WHEN** a user saves a system whose class a script or a notebook defines, and loads the file in a process that does
  not define it
- **THEN** `SerializationError` names `__main__` and the class, and asks for a class of an importable module

### Requirement: A description holds data and named code only
A description SHALL hold `None`, booleans, numbers, complex numbers, strings, lists, tuples, dicts, NumPy arrays and
scalars, estimators, frozen dataclasses, enums, module-level functions and classes, and `functools.partial` objects of
them. Saving SHALL raise `SerializationError` for any other value, naming the path of the parameter in the system and
the type of the value, and telling the user what to pass instead, before it writes anything.

#### Scenario: Lambda law
- **WHEN** a user saves a `System` whose first interaction takes its laws as a lambda
- **THEN** `SerializationError` names `interactions[0].laws` and asks for a module-level function, and no file is
  written

#### Scenario: Generator as seed
- **WHEN** a user saves a system whose `random_state` is a NumPy `Generator`
- **THEN** `SerializationError` names `random_state` and asks for an integer seed or `None`

#### Scenario: Observable of a partial
- **WHEN** a user saves `BeerGameSystem()`, whose observables read `functools.partial` objects of module-level
  functions, and loads the file
- **THEN** the loaded observables equal the saved ones

### Requirement: Loading rejects unknown formats, paths, and parameters
`load_system` SHALL raise `SerializationError` before it builds the system for a file of another format, a format
version above the one it reads, a path that does not import, a path to an object of the wrong kind, and a parameter
name that the class does not take, with a message that names the version, the path, or the class and the parameter.

#### Scenario: Unknown class
- **WHEN** a user loads a file whose system class is `ecology:MissingSystem`
- **THEN** `SerializationError` names `ecology:MissingSystem`

#### Scenario: Unknown parameter
- **WHEN** a user loads a file of `LotkaVolterraSystem` whose parameters hold `rate`
- **THEN** `SerializationError` names `LotkaVolterraSystem` and `rate`

#### Scenario: Newer format
- **WHEN** a user loads a file of format version 2
- **THEN** `SerializationError` names the format versions 2 and 1

#### Scenario: Path of another kind
- **WHEN** a user loads a file whose system class is `os:system`
- **THEN** `SerializationError` states that the path is no estimator class, and nothing is called

### Requirement: Loaded settings are checked as prepare checks them
`load_system` SHALL check the settings of the loaded system as `prepare` checks them first, and SHALL raise the
`ValidationError` of `prepare` for a setting the system cannot take. It SHALL load a file of another library version
whose classes and parameters still exist.

#### Scenario: Invalid setting
- **WHEN** a user loads a file of `LotkaVolterraSystem` whose `solver` is `'unknown'`
- **THEN** the `ValidationError` that `prepare` raises for that solver is raised

#### Scenario: File of an older library version
- **WHEN** a user loads a file whose library version differs from the installed one and whose class and parameters
  still exist
- **THEN** the system loads with the saved parameters

### Requirement: A loaded system reruns the saved run
A system loaded from a file SHALL, once prepared and simulated with the same horizon, return the trajectory of the saved
system when the system has an integer `random_state` or draws no random numbers.

#### Scenario: Deterministic run
- **WHEN** a user saves `LotkaVolterraSystem()`, loads it, and simulates both until 5
- **THEN** both trajectories hold equal times and equal states

#### Scenario: Seeded random run
- **WHEN** a user saves `OrnsteinUhlenbeckSystem(random_state=3)`, loads it, and simulates both until 2
- **THEN** both trajectories hold equal states

### Requirement: Data and runs are saved to NetCDF
`save_data(data, path, system=None)` SHALL write any data that `as_dataset` takes, a `TrajectoryResult` included, to a
NetCDF 3 file that tools outside the library read, with the description of the system in its attributes when a system
is given. `load_data(path)` SHALL return an `xarray.Dataset` whose variables, dimensions, coordinates, values, and types
equal those of `as_dataset(data)`.

#### Scenario: A run
- **WHEN** a user saves the trajectory of `LotkaVolterraSystem(random_state=0)` until 5 and loads the file
- **THEN** the loaded dataset equals `trajectory.to_dataset()`

#### Scenario: Values of a group
- **WHEN** a user saves the trajectory of a group of 11 voters and loads it
- **THEN** `voters.opinion` has the dimensions `time` and `member`, with 11 members and the saved values

### Requirement: Complex values and 64-bit integers round trip
`save_data` SHALL store complex variables and variables of 64-bit integers, which NetCDF 3 lacks, so that `load_data`
returns them with their types and values exactly.

#### Scenario: Complex and 64-bit values
- **WHEN** a user saves a dataset with a complex variable and a `uint64` variable that holds `2**63 + 1`, and loads it
- **THEN** both variables have their saved types and values exactly

#### Scenario: Loaded data as data
- **WHEN** a user saves the trajectory of a logistic growth run and passes the loaded dataset to `calibrate`
- **THEN** the calibration reads `population.x` as observed series, as it reads `trajectory.to_dataset()`

### Requirement: The system of a data file loads
`load_system` SHALL read the system of a file that `save_data` wrote with a system, and SHALL raise
`SerializationError` for a data file saved without one.

#### Scenario: A run and its system
- **WHEN** a user saves the trajectory of `LotkaVolterraSystem(random_state=0)` until 5 with the system and loads the
  system from the file
- **THEN** the loaded system, prepared and simulated through the saved times after the first, returns equal states

#### Scenario: Data without a system
- **WHEN** a user saves a dict of series without a system and calls `load_system` on the file
- **THEN** `SerializationError` states that the file holds no system

### Requirement: Experiment tables are saved and loaded
`save_experiment(result, path, system=None)` SHALL write the dict that `sweep`, `ensemble`, or `compare_scenarios`
returns to a NetCDF file along the dimension `run`, with the description of the system when one is given.
`load_experiment(path)` SHALL return a dict with the same keys and equal values, with `params` rebuilt from the
`param_<name>` entries.

#### Scenario: Sweep with seeds
- **WHEN** a user saves the result of `sweep` over two growth rates with 3 replicates and loads it
- **THEN** the loaded dict has the same keys, its `random_state` entry has type `uint64` and the saved seeds, and its
  `params` equal the saved rows

#### Scenario: Scores that are arrays
- **WHEN** a user saves the result of an `ensemble` whose scorer returns an array of 4 values per run and loads it
- **THEN** the score entry has one row of 4 values per run, equal to the saved ones

#### Scenario: Rerun of an experiment
- **WHEN** a user saves the result of a sweep with its system and loads the system from the file
- **THEN** the loaded system has the parameters of the saved one

### Requirement: Entries that cannot be stored raise
`save_experiment` SHALL raise `SerializationError` naming the entry for an entry whose values differ in shape or hold
values that are no numbers and no strings.

#### Scenario: Ragged scores
- **WHEN** a user saves a result whose score entry holds arrays of different lengths
- **THEN** `SerializationError` names the entry
