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

### Requirement: Gradient-step laws evolve adaptive parameters over epochs
A `TrainingInteraction` bound to a nested system through
its role `system` SHALL train the parameters of that system named by dotted path in `trained`. A system holding it
SHALL advance one epoch, a pass over its dataset, per unit of time, record the trained parameters with
their inner paths and shapes, and hold the inner system's initial values in frame 0, without any subclass of `System`.

#### Scenario: Epochs as frames
- **WHEN** a system `elman` holding an Elman network `net` with 4 hidden units and a training interaction runs with
  `dt=1` until 200
- **THEN** the trajectory has 201 frames at times 0 to 200, `trajectory.values('net/readout.W')` has shape
  `(201, 1, 4)`, and its first row equals the initial readout weights of the inner system

#### Scenario: Time between frames
- **WHEN** a system holding a training interaction runs with `dt=0.5`
- **THEN** the simulation raises a named error that says the time between frames of a system that trains is a positive
  whole number of epochs and names the value

#### Scenario: Untrained parameter path
- **WHEN** a training interaction names `readout.V` as trained and the inner system has no such parameter
- **THEN** the compiler's report holds an issue with the code `learning-trained-path` whose path is the interaction and whose
  message names the path and lists the parameters of the inner system

#### Scenario: Parameter not adaptive
- **WHEN** a training interaction names in `trained` a parameter of the inner system that carries no marker
- **THEN** the compilation makes that parameter adaptive, since the paths of `trained` are the only declaration

### Requirement: Losses and metrics are observables of the inner system
The loss of a `TrainingInteraction` SHALL be an `Observable` over the symbols of its nested system, evaluated at every
inner step and averaged over the steps and sequences of a batch with the dataset's step weights. The interaction SHALL record
the mean training loss of each epoch as `<interaction path>/loss`, and every metric it names, another observable of the
nested system, as `<interaction path>/<metric>`, averaged over the whole dataset with the trained parameters at the end
of the epoch.

#### Scenario: Loss at the start
- **WHEN** a system holding a training interaction is compiled and its frame 0 is recorded
- **THEN** its metric equal to the loss matches the weighted mean of the loss observable over a NumPy run of the
  inner system on every sequence with the initial parameters, within 1e-10

#### Scenario: Unknown loss
- **WHEN** a training interaction is given a loss observable that reads a variable the nested system does not have
- **THEN** the compiler's report holds an issue with the code `learning-unknown-observable` that names the loss and the
  missing variable

### Requirement: Interactions take matrix-valued parameters
An array argument of an interaction with one axis per role, as long as the group of that role, SHALL hold a matrix with one row per member
of the group of the role `first` and one column per member of the group of the role `second`. The weights of `total`
and `mean` SHALL accept it, and it SHALL be addressed by path, recorded with its
shape, and changed or trained like a scalar parameter. The compiler SHALL report its roles not bound to groups.

#### Scenario: Weighted input
- **WHEN** a hidden group of 4 members reads `total(s.source.x, weights=s.W)` from a source group of 2 members with a
  matrix parameter `W` of shape `(4, 2)`
- **THEN** member `i` reads `(W x)_i` within 1e-12 on the NumPy, Numba, and JAX backends

#### Scenario: Wrong shape
- **WHEN** the `schedule` of `simulate` sets that parameter to an array of shape `(2, 4)`
- **THEN** it raises a named error that names the parameter, the expected shape `(4, 2)`, and the given shape

#### Scenario: Unbound roles
- **WHEN** a parameter is shaped by a role bound to a single element rather than a group
- **THEN** the compiler's report holds an issue with the code `parameter-shape` whose path is the parameter and whose
  fix asks for a group

### Requirement: Tensors couple k members
An array argument of an interaction with `k` axes as long as the group one role binds SHALL hold a k-body coupling tensor over the members of that
group, and the reduction `contraction` SHALL contract it with one expression per index after the first,
on the NumPy, Numba, and JAX backends.

#### Scenario: Contraction against NumPy
- **WHEN** a rate reads `contraction(T, x, x)` with a random tensor `T` of order 3 over 20 members
- **THEN** the compiled rate equals `numpy.einsum('ijk,j,k->i', T, x, x)` within 1e-12 on the NumPy, Numba, and JAX
  backends

#### Scenario: Tensor on an element
- **WHEN** a tensor parameter is bound to a single element
- **THEN** the compiler reports an issue with the code `parameter-shape` that suggests a group

#### Scenario: Tensor trains
- **WHEN** a training interaction fits a trained tensor of order 3 over 4 members that a rate reads through
  `contraction`
- **THEN** its gradient agrees with central finite differences within 1e-6 relative error

### Requirement: Couplings read matrix weights with terms of both members
A rate law SHALL multiply `total` with a shaped parameter as `weights` by terms of the reading member,
so member `i` gets `sum_j W_ij f(i, j)`.

#### Scenario: Generalized Lotka-Volterra coupling
- **WHEN** a group of 5 species couples by the rate `s.target.x * total(s.target.x, weights=s.a)`
  with a shaped parameter `a` of shape `(5, 5)`
- **THEN** the compiled rate of species `i` equals `x_i (a x)_i` within 1e-12 on the NumPy, Numba, and JAX backends
