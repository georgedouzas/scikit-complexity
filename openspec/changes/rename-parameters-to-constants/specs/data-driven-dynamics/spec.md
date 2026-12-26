## MODIFIED Requirements

### Requirement: Mode decomposition with control inputs
`identify(data, method='dmd')` SHALL take `inputs` in `method_params`, the names of the variables that are control
inputs, and SHALL then fit dynamic mode decomposition with control, `g(t + dt) = A g(t) + B u(t)`, on the variables or
on the observables of its dictionary. Its result SHALL hold `operator` and `input_matrix`, and its `system` SHALL take
every input as a bounded adaptive constant that its rate laws read and that drive data sets.

#### Scenario: Linear system with input
- **WHEN** the experiment with one input runs on runs of a known linear system driven by a random
  piecewise-constant input
- **THEN** `operator` and `input_matrix` equal the matrices of the system's one-sample map within 1e-6

#### Scenario: Input as a control
- **WHEN** the `system` of the result is simulated with drive data of its input constant
- **THEN** the trajectory records the input at every frame, and the states follow the fitted map
