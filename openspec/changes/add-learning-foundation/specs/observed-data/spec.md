# Spec Delta

## Purpose

Lets a user hold observed runs as the data of systems, with one run per sample, irregular times and missing values as
NaN, inputs, conditions, and observations bound by their roles, choose the noise they were seen with as a plain option
of the function that reads it, simulate them from trajectories, split them into training and validation runs, and turn
them into the arrays `X` and `y` of scikit-learn, so every fit of the library reads one kind of data and any
scikit-learn pipeline trains on simulated or observed runs.

## ADDED Requirements

### Requirement: Observed runs are data with a sample dimension
Observed runs SHALL be the data of systems, an `xarray.Dataset` or any type `as_dataset` reads, with one run per value
of the dimension `sample` and the observation times on `time`. A variable not observed at a time of a run SHALL hold
NaN there, so every variable of every run keeps its own times. Inputs SHALL be bound with the role drive, conditions
with start, and observations with compare.

#### Scenario: Paths with their own times
- **WHEN** a run holds `prey.x` at 21 yearly times and `predators.x` at 7 of them, NaN elsewhere
- **THEN** a fit compares each variable only at the times where it holds a value

#### Scenario: Conditions of every run
- **WHEN** the data hold `prey.x` along `sample` without `time` and the observed `prey.x` along `sample` and `time`,
  with `bindings` giving the first the role start
- **THEN** every run starts from its own initial prey and is compared with its own series

### Requirement: Long frames are read as runs
`as_dataset` SHALL read a pandas data frame whose index has the levels `sample` and `time` as one run per sample, its
columns as variables, and NaN where a run has no row at a time of another run.

#### Scenario: Long data frame
- **WHEN** a data frame indexed by `sample` and `time` has the columns `prey.x` and `predators.x` for three runs of
  different lengths
- **THEN** `as_dataset` returns a dataset of 3 samples whose values equal the rows of each run, with NaN after the end
  of the shorter runs

### Requirement: Observed runs are checked where they are read
Every function of this capability that reads observed runs SHALL refuse data with no run, a `time` coordinate that does
not increase, and a run in which a variable it reads holds no value, naming the function, the run, and the variable or
time at fault.

#### Scenario: Times that decrease
- **WHEN** data whose `time` coordinate is `0, 2, 1` are passed to `split_runs`
- **THEN** `split_runs` raises `ValidationError` that names the first time out of order

#### Scenario: No runs
- **WHEN** data whose dimension `sample` has length 0 are passed to `split_runs`
- **THEN** `split_runs` raises `ValidationError` that says the data hold no run

#### Scenario: Variable never observed in a run
- **WHEN** one run holds only NaN for `predators.x` and the data are passed to `make_arrays` with that target
- **THEN** `make_arrays` raises `ValidationError` that names the run and `predators.x`

### Requirement: Observation noise is a string option of its reader
Every function or solver that reads observation noise SHALL take `noise`, one of `'none'`, `'gaussian'`, `'log-normal'`,
`'poisson'`, `'negative-binomial'`, and `'binomial'`, with `noise_params`, a dict whose key `scale` holds one value or a
dict from variable to value, and SHALL refuse an unknown noise, a negative scale, a binomial scale outside `(0, 1]`, and
a scale for `'none'`, naming itself and the parameter.

#### Scenario: Unknown noise
- **WHEN** `observe` is called with `noise='laplace'`
- **THEN** it raises `ValidationError` that names `observe` and `noise` and lists the six allowed values

#### Scenario: Under-reported counts
- **WHEN** `observe` reads the infected compartment of an SIR system of 1000 members with `noise='binomial'` and
  `noise_params={'scale': 0.3}`
- **THEN** it returns whole numbers no larger than the rounded infected counts, whose mean over 10000 draws at every
  time is within 2% of 0.3 times the rounded counts

#### Scenario: Readout of a compartment
- **WHEN** `observe` reads the observable `0.8 * infected.x` of an SIR system with `noise='poisson'`
- **THEN** it returns counts whose mean over 10000 draws at every time is within 2% of 0.8 times the infected states of
  the run

### Requirement: Simulated observations come from trajectories
`observe(source, variables, ...)` SHALL sample a trajectory, a list of trajectories, one run each, or observed runs at
given times or at their frames, apply its noise with a seeded generator, and return observed runs along `sample`.

#### Scenario: Same seed
- **WHEN** `observe` runs twice on one trajectory with `noise='gaussian'` and `random_state=0`
- **THEN** both results are equal

#### Scenario: Trajectories as runs
- **WHEN** `observe` reads a list of 5 trajectories of a logistic growth system with different rates `r`
- **THEN** it returns 5 samples, each holding the values of its own trajectory at the sampled times

### Requirement: Runs split into training and validation
`split_runs(data, validation, kind, random_state)` SHALL return a training and a validation data set. With
`kind='runs'` it SHALL split whole samples by the given share, at least one in each, the same for the same seed. With
`kind='time'` it SHALL hold out the last share of the observation times of every run, keeping its variables without
`time` in both parts.

#### Scenario: No run in both sets
- **WHEN** 10 runs are split with `validation=0.3`
- **THEN** the training set holds 7 samples, the validation set 3, and no sample appears in both

#### Scenario: Too few runs
- **WHEN** one run is split with `kind='runs'`
- **THEN** it raises `ValidationError` that says a split of runs needs at least two runs and names `kind='time'`

#### Scenario: Held-out years of one run
- **WHEN** the pelt records of 1900 to 1920 are split with `kind='time'` and `validation=0.25`
- **THEN** the training set holds the years 1900 to 1915, the validation set the years 1916 to 1920, and both keep the
  sample of the run

### Requirement: Runs become the arrays of scikit-learn
`make_arrays(data, ...)` SHALL turn observed runs, a trajectory, or a list of trajectories into a feature array `X`, a
target array `y`, and an array `groups` that holds the run of every row, and SHALL leave out rows with a missing
value.

#### Scenario: List of trajectories
- **WHEN** `make_arrays` reads a list of 3 trajectories of 101 frames each with `lags=1` and `steps_ahead=1`
- **THEN** `X` has 300 rows, and `groups` holds each of 0, 1, and 2 on 100 rows

#### Scenario: Pipeline trained on runs
- **WHEN** the arrays of 20 observed runs are passed with their `groups` to `cross_val_score` of a pipeline of
  `StandardScaler` and `Ridge` with `GroupKFold(5)`
- **THEN** it returns 5 scores, and no run has rows in both the training and the test rows of a fold

#### Scenario: Unknown path
- **WHEN** `targets` names a variable that the runs do not hold
- **THEN** it raises `ValidationError` that names the variable and lists the variables of the runs

### Requirement: Arrays hold transitions or whole runs
With `kind='transitions'`, every row of `make_arrays` SHALL hold the feature paths at the last `lags` observation times
of a run and the target paths `steps_ahead` observation times later. With `kind='runs'`, every row SHALL hold the
feature paths of one run, by default its variables without `time`, and a summary of its target paths.

#### Scenario: States to next states
- **WHEN** a trajectory of a Lotka-Volterra system with 101 frames is turned into arrays with `lags=2` and `steps_ahead=1`
- **THEN** `X` has 99 rows of 4 columns, `y` has 99 rows of 2 columns, and every row of `y` equals the states of the
  frame after the last frame of its row of `X`

#### Scenario: Conditions to summaries
- **WHEN** observed runs of 15 samples, each holding the rate `r` as a variable without `time` and the series
  `population.x`, are turned into arrays with `kind='runs'`, the target `population.x`, and `summary='mean'`
- **THEN** `X` holds the 15 values of `r` and `y` the mean of `population.x` over every run
