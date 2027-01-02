# learning-dynamics Specification

## Purpose
Lets a user make the parameters of any differentiable system evolve by learning: a loss defined from the system's own
states over an unrolled run, its exact gradient, an optimizer, mini-batches of data, and epochs as the time of the
system that trains, so neural networks, adaptive controllers, learning agents, and parameter fits run through the same
system, simulation, trajectory, and visualization interface as every other system.

## Requirements

### Requirement: Gradient-step laws evolve adaptive constants over epochs
A `GradientDescentSolver` naming a nested system through its argument `system` SHALL train the constants of that
system named by dotted path in `trained`. A system holding it SHALL advance one epoch, a pass over its training data,
per unit of time, record the trained constants with their inner paths and shapes, and hold the inner system's initial
values in frame 0, without any subclass of `System`.

#### Scenario: Epochs as frames
- **WHEN** a system `elman` holding an Elman network `net` with 4 hidden units and a learning solver is simulated with
  `horizon=200`
- **THEN** the trajectory has 201 frames at times 0 to 200, `trajectory.values('net/readout.W')` has shape
  `(201, 1, 4)`, and its first row equals the initial readout weights of the inner system

#### Scenario: Time between frames
- **WHEN** a system holding a learning solver is simulated with `horizon=[0.5, 1.0]`
- **THEN** the simulation raises a named error that says the frame times of a system that trains are whole numbers of
  epochs and names the value

#### Scenario: Untrained parameter path
- **WHEN** a learning solver names `readout.V` as trained and the inner system has no such constant
- **THEN** the compiler's report holds an issue with the code `learning-trained-path` whose path is the solver and whose
  message names the path and lists the constants of the inner system

#### Scenario: Parameter not adaptive
- **WHEN** a learning solver names in `trained` a constant of the inner system that carries no marker
- **THEN** the compilation makes that constant adaptive, since the paths of `trained` are the only declaration

### Requirement: Losses and metrics are observables of the inner system
The loss of `GradientDescentSolver` SHALL be an `Observable` over the symbols of its nested system, evaluated at every
inner step and averaged over the steps and sequences of a batch with the step weights of the data. The solver SHALL
record the mean training loss of each epoch as `solver/loss`, and every metric it names, another observable of the
nested system, as `solver/<metric>`, averaged over all the data with the trained constants at the end of the epoch.

#### Scenario: Loss at the start
- **WHEN** a system whose solver is `GradientDescentSolver` is compiled and its frame 0 is recorded
- **THEN** its metric equal to the loss matches the weighted mean of the loss observable over a NumPy run of the
  inner system on every sequence with the initial constants, within 1e-10

#### Scenario: Unknown loss
- **WHEN** a `GradientDescentSolver` is given a loss observable that reads a variable the nested system does not have
- **THEN** the compiler's report holds an issue with the code `learning-unknown-observable` that names the loss and the
  missing variable

### Requirement: Datasets feed inner constants at every step
The training data of a system whose solver is `GradientDescentSolver` SHALL be the data of `prepare`. A variable bound
with the role drive to an inner constant SHALL hold values over `sample`, or `episode`, and `step`, then the shape of
the constant, and SHALL set it at each inner step before the step's laws run. Step weights SHALL be compare data of
the loss or a metric. Every sequence SHALL start from the inner initial states, and the solver SHALL take no `data`.

#### Scenario: Inputs and targets
- **WHEN** the data of `prepare` holds `inputs.x` and `outputs.target` over 996 samples, 12 steps, and one member for an
  input group and an output group of one member each
- **THEN** at inner step `k` of sample `i` the input reads the value at `[i, k]` and the target the value at `[i, k]`

#### Scenario: Masked steps
- **WHEN** a variable bound to the loss with the role compare holds weights that are 0 on the first 3 steps of every
  sample
- **THEN** the loss and its gradient do not depend on the inner outputs at those steps, within 1e-12

#### Scenario: Shape mismatch
- **WHEN** a training variable has a different number of steps from another, or a trailing shape different from its
  constant's shape
- **THEN** the compiler's report holds an issue with the code `learning-data-shape` that names the path, the expected
  shape, and the given shape

#### Scenario: Episodes of experience
- **WHEN** the data of `prepare` holds observations, actions, and rewards over `episode` and `step`
- **THEN** the solver reads each episode as one sequence, as it reads a sample

### Requirement: Mini-batches are drawn reproducibly
Each epoch SHALL shuffle the sequences with the simulation's random stream, split them into batches of the `batch_size`
of `GradientDescentSolver` with a smaller last batch when the size does not divide the count, and apply one optimizer
update per batch. Two runs with the same seed SHALL record identical trajectories, and a batch size of the number of
sequences SHALL give full batch gradient descent with one update per epoch.

#### Scenario: Same seed
- **WHEN** a system whose solver is `GradientDescentSolver` runs twice for 20 epochs with `random_state=0`
- **THEN** both trajectories are equal element by element

#### Scenario: Updates per epoch
- **WHEN** the data of `prepare` hold 996 samples and the batch size is 16
- **THEN** each epoch applies 63 updates, the last on 4 samples

### Requirement: Gradients are exact through the unrolled run
The gradient of the loss with respect to the trained constants SHALL be computed by automatic differentiation of the
unrolled nested system, for nested systems that hold only rate, update, and constraint laws on real states. The
compiler SHALL report a nested system with noise, jump, rule, or callable laws before compiling.

#### Scenario: Gradient against finite differences
- **WHEN** the gradient of the loss of an Elman network over one batch is compared with central finite differences of
  step 1e-6 in double precision
- **THEN** they agree within 1e-6 relative error for every trained constant

#### Scenario: Gradient through an ODE
- **WHEN** the loss of a Lotka-Volterra system is the squared error to observed prey and predator series at given times
- **THEN** its gradient with respect to the four rate constants agrees with central finite differences within 1e-5
  relative error

#### Scenario: Not differentiable
- **WHEN** a `GradientDescentSolver` trains a nested system with rule laws, jump laws, or a law given as a Python
  callable
- **THEN** the compiler's report holds an issue with the code `learning-not-differentiable` that names the law and
  says that learning needs a discrete map or ordinary differential equations written as symbolic laws

### Requirement: Backpropagation through time can be truncated
`GradientDescentSolver` SHALL take `truncation`, the number of inner steps the gradient flows back through the inner
states, or `None` for full backpropagation through time. A truncation of 1 SHALL treat the previous inner states as
inputs, as Elman's original training does.

#### Scenario: Truncation of one step
- **WHEN** an Elman network is trained with a truncation of 1
- **THEN** the gradient with respect to the recurrent weights equals the gradient computed with the previous hidden
  states held as constants, within 1e-12

#### Scenario: Full and truncated gradients
- **WHEN** the gradients of the same batch are computed with no truncation and with a truncation of 1
- **THEN** the gradients with respect to the input weights differ, and the gradients with respect to the readout
  weights are equal within 1e-12

### Requirement: Optimizers are configured and change while running
`GradientDescentSolver` SHALL take an optimizer by name, at least `'sgd'`, `'momentum'`, `'rmsprop'`, and `'adam'`, and
its settings SHALL be constants of the learning problem named `solver.<setting>`, so drive data of `simulate` changes
them between epochs. The optimizer's internal state SHALL persist across frames and SHALL reset at the start of every
`simulate` run.

#### Scenario: Zero learning rate
- **WHEN** a system holding a learning solver runs for 5 epochs with a learning rate of 0
- **THEN** every trained constant keeps its initial value exactly

#### Scenario: Learning rate schedule
- **WHEN** a simulation has drive data that halves `solver.learning_rate` every 50 epochs
- **THEN** the recorded constant `solver.learning_rate` halves at frames 50, 100, and 150

#### Scenario: Unknown optimizer
- **WHEN** a `GradientDescentSolver` names the optimizer `'lbfgs-b'`
- **THEN** `prepare` raises `ValidationError` that names the optimizer and lists the supported ones

### Requirement: The learning solver and the JAX backend declare their support
`GradientDescentSolver` SHALL solve the learning form, and `JaxBackend` SHALL declare support for continuous and
discrete time with rate, update, and equation laws. A system SHALL train only when its solver is a
`GradientDescentSolver`, which unrolls the nested system on JAX, so a system with `solver='auto'` never trains.

#### Scenario: Automatic solver
- **WHEN** a system that nests an Elman network keeps `solver='auto'` and is simulated
- **THEN** the run records no `solver/loss`, and the constants of the network keep their values

#### Scenario: Unsupported solver
- **WHEN** the learning compiler is given a solver whose tags do not show the learning form, such as `RK4Solver`
- **THEN** the compiler's report holds one error with the code `solver-unsupported` that names `GradientDescentSolver`

#### Scenario: Inner runs on JAX
- **WHEN** a system whose solver is `GradientDescentSolver` is simulated with the default backend
- **THEN** the nested system is unrolled on the traced function of `JaxBackend`

### Requirement: Interactions take matrix-valued constants
An array argument of an interaction with one axis per label argument, as long as the group it names, SHALL hold a matrix
with one row per member of the group that the label argument `first` names and one column per member of the group that
`second` names. The weights of `total`
and `mean` SHALL accept it, and it SHALL be addressed by path, recorded with its
shape, and changed by drive data or trained like a scalar constant. The compiler SHALL report its label arguments that
name no group.

#### Scenario: Weighted input
- **WHEN** a hidden group of 4 members reads `total(s.get_value('source.x'), weights=s.get_value('W'))` from a source
  group of 2 members with a matrix constant `W` of shape `(4, 2)`
- **THEN** member `i` reads `(W x)_i` within 1e-12 on the NumPy, Numba, and JAX backends

#### Scenario: Wrong shape
- **WHEN** drive data sets that constant to an array of shape `(2, 4)`
- **THEN** it raises a named error that names the constant, the expected shape `(4, 2)`, and the given shape

#### Scenario: Label arguments that name no group
- **WHEN** a constant is shaped by a label argument that names a single element rather than a group
- **THEN** the compiler's report holds an issue with the code `constant-shape` whose path is the constant and whose
  fix asks for a group

### Requirement: Tensors couple k members
An array argument of an interaction with `k` axes as long as the group one label argument names SHALL hold a k-body
coupling tensor over the members of that group, and the reduction `contraction` SHALL contract it with one expression
per index after the first, on the NumPy, Numba, and JAX backends.

#### Scenario: Contraction against NumPy
- **WHEN** a rate reads `contraction(T, x, x)` with a random tensor `T` of order 3 over 20 members
- **THEN** the compiled rate equals `numpy.einsum('ijk,j,k->i', T, x, x)` within 1e-12 on the NumPy, Numba, and JAX
  backends

#### Scenario: Tensor on an element
- **WHEN** a tensor constant is bound to a single element
- **THEN** the compiler reports an issue with the code `constant-shape` that suggests a group

#### Scenario: Tensor trains
- **WHEN** a `GradientDescentSolver` trains a tensor of order 3 over 4 members that a rate reads through `contraction`
- **THEN** its gradient agrees with central finite differences within 1e-6 relative error

### Requirement: The trained system is a system
The inner system with the trained constants of any recorded frame SHALL be the nested system with the recorded values
set through `set_params`, a system that runs with every backend and solver that supports it, so the trained system is
simulated, analysed, and visualised like any system.

#### Scenario: Trained system agrees with training
- **WHEN** the inner system takes the trained values of the last frame through `set_params` and runs with the NumPy
  backend on the first sequence, its inputs given as drive data and the loss given as an observable
- **THEN** the loss it records equals the one the learning solver evaluates for that sequence within 1e-10

### Requirement: Any differentiable system can be fitted
`GradientDescentSolver` SHALL train any nested system that validates as differentiable, not only neural networks, so
the constants of a system of any field can be fitted to observed series by gradient descent.

#### Scenario: Lotka-Volterra fit
- **WHEN** a `GradientDescentSolver` with Adam fits the four rate constants of `LotkaVolterraSystem`, started 30% off,
  to noise-free prey and predator series of 50 points over 20 time units given as data of `prepare`
- **THEN** after 500 epochs every constant is within 1% of its true value and the loss has fallen by at least four
  orders of magnitude

### Requirement: Local learning rules stay ordinary laws
A learning rule that changes a weight from quantities at its own synapse, such as Hebb's or Oja's rule, SHALL be
written as update or rate laws on weight states, with no learning solver.

#### Scenario: Oja's rule
- **WHEN** a neuron with 2 weight states follows Oja's rule as rate laws on inputs with a covariance of principal
  direction `(1, 1) / sqrt(2)`
- **THEN** its weight vector converges to that direction, up to sign, within 1e-2

### Requirement: Couplings read matrix weights with terms of both members
A rate law SHALL multiply `total` with a shaped constant as `weights` by terms of the reading member,
so member `i` gets `sum_j W_ij f(i, j)`.

#### Scenario: Generalized Lotka-Volterra coupling
- **WHEN** a group of 5 species couples by the rate `s.get_value('species.x') * total(s.get_value('species.x'),
  weights=s.get_value('a'))` with a shaped constant `a` of shape `(5, 5)`
- **THEN** the compiled rate of species `i` equals `x_i (a x)_i` within 1e-12 on the NumPy, Numba, and JAX backends
