## MODIFIED Requirements

### Requirement: Mode decomposition with control inputs
`identify(data, method='dmd')` SHALL take `inputs` in `method_params`, the names of the variables that are control
inputs, and SHALL then fit dynamic mode decomposition with control, `g(t + dt) = A g(t) + B u(t)`, on the variables or
on the observables of its dictionary. Its result SHALL hold `operator` and `input_matrix`, and its `system` SHALL take
every input as a bounded adaptive parameter that its rate laws read and that drive data sets.

#### Scenario: Linear system with input
- **WHEN** the experiment with one input runs on runs of a known linear system driven by a random
  piecewise-constant input
- **THEN** `operator` and `input_matrix` equal the matrices of the system's one-sample map within 1e-6

#### Scenario: Input as a control
- **WHEN** the `system` of the result is simulated with drive data of its input parameter
- **THEN** the trajectory records the input at every frame, and the states follow the fitted map

## ADDED Requirements

### Requirement: Identification reads the data of systems
`identify` SHALL take its data as any type `prepare` takes, or a list of them for several runs, and SHALL read the
sample spacing from the `time` coordinate, so it takes no `dt`. Runs whose times are not evenly spaced SHALL raise a
`ValidationError` that names the run and the method.

#### Scenario: A trajectory as data
- **WHEN** a user calls `identify(trajectory.to_dataset(), method='sindy')` on a run with frames 0.01 apart
- **THEN** the fit uses the spacing 0.01 and its `system` simulates like a hand-written system

#### Scenario: Uneven times
- **WHEN** a user calls `identify` with `method='dmd'` on a series at the times 0, 1, and 3
- **THEN** a `ValidationError` names the run and the method `'dmd'`
