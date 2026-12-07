## ADDED Requirements

### Requirement: Analogue prediction gives skill against horizon
`embedding(kind='prediction')` SHALL embed one series, predict every point of a held-out test share a given number of
steps ahead from the futures of its nearest neighbours in the library share, and SHALL return for every horizon the
skill, the Pearson correlation of predicted and observed values, and the root mean squared error. The library share
SHALL precede the test share in time, and no point SHALL be its own neighbour.

#### Scenario: Chaos loses skill with horizon
- **WHEN** a user predicts 2000 iterates of the logistic map at `r = 4` with delay 1 and dimension 2 at horizons 1 to 20
- **THEN** the skill at horizon 1 is above 0.99 and the skill at horizon 20 is below 0.2

#### Scenario: Noise has no skill
- **WHEN** a user predicts 2000 samples of Gaussian white noise with delay 1 and dimension 2 at horizons 1 to 5
- **THEN** the absolute skill at every horizon is below 0.1

#### Scenario: Horizon out of range
- **WHEN** a user asks for a horizon below 1 or a test share outside `(0, 1)`
- **THEN** `embedding` raises `AnalysisError` that names the setting and its range

#### Scenario: Theiler window not accepted
- **WHEN** a user passes the setting `exclusion` to `'prediction'` or `'cross-mapping'`
- **THEN** `embedding` raises `AnalysisError` that lists the settings the kind accepts

#### Scenario: kEDM not installed
- **WHEN** a user asks for `'prediction'` or `'cross-mapping'` on a platform where kEDM is not installed, such as Linux
  aarch64
- **THEN** `embedding` raises `AnalysisError` that names kEDM and the platforms that have its wheels

### Requirement: Cross mapping gives skill against library size
`embedding(kind='cross-mapping')` SHALL embed every series of a source of two or more, and for every ordered pair
estimate one series from the nearest neighbours in the embedding of the other, over seeded random libraries of every
given size. Entry `[i, j, k]` of its skill SHALL be the mean skill of estimating series `i` from the embedding of
series `j` with the `k`-th size, NaN for `i == j`. A library size SHALL count time steps of the series, and no point
SHALL be its own neighbour.

#### Scenario: Same seed
- **WHEN** a user cross maps the same two series twice with the same `random_state`
- **THEN** both results hold the same skill array

#### Scenario: One series
- **WHEN** a user cross maps a source of one series
- **THEN** `embedding` raises `AnalysisError` that asks for two or more series

### Requirement: Cross mapping reads a drive from the response
A series that drives another SHALL be estimated well from the embedding of the response, with a skill that grows with
the library size, while the drive's embedding SHALL fail to estimate the response. This is the reading of Sugihara et
al. (2012), and the documentation SHALL state it.

#### Scenario: Coupled logistic maps
- **WHEN** a user cross maps 1000 iterates of `x' = x (3.8 - 3.8 x)` and `y' = y (3.5 - 3.5 y - 0.1 x)`, as columns
  `x` then `y`, with delay 1, dimension 2, and library sizes from 20 to 900
- **THEN** the skill `[0, 1]` at size 900 is above 0.9 and exceeds the skill at size 20 by at least 0.5, and the skill
  `[1, 0]` at size 900 is below 0.2
