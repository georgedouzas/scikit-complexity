## MODIFIED Requirements

### Requirement: Datasets feed inner parameters at every step
The key `values` of the `data` of a `TrainingInteraction` SHALL map dotted inner parameter paths to arrays of shape `(sequences, steps)` followed by the shape of
the parameter, and SHALL set each parameter to its value at the current inner step before the step's laws are evaluated,
as a schedule does in a simulation. The key `weights` SHALL take optional step weights of shape `(sequences, steps)`, and every
sequence SHALL start from the inner system's initial states.

#### Scenario: Inputs and targets
- **WHEN** a dataset maps `inputs.x` and `outputs.target` to arrays of shape `(996, 12, 1)` for an input group and an
  output group of one member each
- **THEN** at inner step `k` of sequence `i` the input reads the value at `[i, k]` and the target the value at `[i, k]`

#### Scenario: Masked steps
- **WHEN** the step weights are 0 on the first 3 steps of every sequence
- **THEN** the loss and its gradient do not depend on the inner outputs at those steps, within 1e-12

#### Scenario: Shape mismatch
- **WHEN** a dataset array has a different number of steps from another, or a trailing shape different from its
  parameter's shape
- **THEN** the compiler's report holds an issue with the code `learning-data-shape` that names the path, the expected
  shape, and the given shape
