## ADDED Requirements

### Requirement: Neural-operator surrogates of fields
`identify(data, method='neural_operator')` SHALL learn a neural operator that maps the fields of a field system at one
time to its fields `lead` samples later, from one or more runs on the same grid, given as observed runs or
trajectories, with the last times of every run held out by `validation`, and SHALL return an `IdentificationResult`
with the training and validation errors and the network in `fitted`.

#### Scenario: Gray-Scott surrogate
- **WHEN** `identify` with the method `'neural_operator'` learns from 16 runs of `GrayScottSystem` on a 64 by 64 grid
  from random initial spots
- **THEN** the relative L2 error of the one-step predictions of its `system` on the held-out times is below 0.05

#### Scenario: Source that is not a field
- **WHEN** a user passes the trajectory of a system without fields
- **THEN** it raises `ValidationError` that names `identify` and the method and asks for runs of a field system

#### Scenario: Settings of the method
- **WHEN** a user passes `method_params={'kind': 'gno'}`
- **THEN** it raises `ValidationError` that names `method_params`, `kind`, and lists `'fno'`, `'tfno'`, and `'uno'`

### Requirement: Neural-operator surrogates are systems
The `system` of `identify` with the method `'neural_operator'` SHALL be a ready-made system of one element on the
lattice of the data whose update law applies the learned map at every step. Its model parameter `shape` SHALL accept a
grid of another size, so the learned map runs at a finer resolution than it was trained on.

#### Scenario: Surrogate runs
- **WHEN** the `system` of a surrogate of `KuramotoSivashinskySystem` is prepared and simulated with `horizon=50`
- **THEN** `prepare` reports no error, `form_` is the discrete map, and the trajectory holds the field at every step

#### Scenario: Finer grid
- **WHEN** a surrogate trained on a 64-point Kuramoto-Sivashinsky grid sets `shape=(128,)` on its system and steps once
  from the 128-point field of a true run
- **THEN** the relative error of the step is below twice the error at 64 points

### Requirement: Neural operators learn across parameters
When the data hold variables over `sample` without `time`, such as a parameter driven with one value per run,
`identify` with the method `'neural_operator'` SHALL take them as inputs of the map, and the surrogate system SHALL take
them as its model parameters.

#### Scenario: Surrogate over parameter values
- **WHEN** the method learns from runs of `GrayScottSystem` at several values of `F`, held as a variable without `time`,
  and its system is set to an `F` inside that range that no run used
- **THEN** the surrogate runs and its one-step error at that `F` is below 0.1
