## MODIFIED Requirements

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

#### Scenario: Analysis extra not installed
- **WHEN** a user asks for `'prediction'` or `'cross-mapping'` in the core install
- **THEN** `embedding` raises `MissingExtraError` that names the extra `analysis` and the install command

#### Scenario: kEDM not installed
- **WHEN** a user with the `analysis` extra asks for `'prediction'` or `'cross-mapping'` on a platform where kEDM is not
  installed, such as Linux aarch64
- **THEN** `embedding` raises `AnalysisError` that names kEDM and the platforms that have its wheels
