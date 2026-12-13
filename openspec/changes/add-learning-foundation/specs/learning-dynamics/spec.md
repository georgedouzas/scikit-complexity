# Spec Delta

## ADDED Requirements

### Requirement: Observed runs train the inner system
The data of `prepare` of a system whose solver is `GradientDescentSolver` SHALL also take observed runs: compare data of
inner states or observables over `sample` and `time`, drive data as inputs held since their last time, and start data
per sample. Each run SHALL be unrolled on the union of its times, and missing values SHALL not enter the loss.

#### Scenario: Observed states as targets
- **WHEN** the data of `prepare` compare `prey.x` and `predators.x` of the nested system over 20 samples and 12 times
- **THEN** the loss of each sample is the error between the inner states and the data at those 12 times

#### Scenario: Missing observations
- **WHEN** the observed values of the first 3 times of every run are NaN
- **THEN** the loss and its gradient do not depend on the inner outputs at those times, within 1e-12

#### Scenario: Runs of different lengths
- **WHEN** the runs of a batch hold 8, 12, and 20 observation times, NaN after their ends
- **THEN** the batch compiles once, and the loss equals the sum of the losses of the three runs computed one by one,
  within 1e-12

#### Scenario: Unknown path
- **WHEN** the data compare a variable that the inner system does not have
- **THEN** the compiler's report holds an issue with the code `learning-data-path` that names the variable and lists the
  states, observables, and parameters of the inner system

### Requirement: Losses follow from the noise of the data
The `loss` of `GradientDescentSolver` SHALL be an observable of the inner system or one of the names `'squares'`,
`'log'`, and `'likelihood'`. The likelihood SHALL be that of the solver's `noise`, Gaussian, log-normal, Poisson,
negative binomial, or binomial, with its `noise_params`, evaluated at the predicted means of the compared variables.

#### Scenario: Poisson likelihood
- **WHEN** the data of an SIR system are compared with `loss='likelihood'` and `noise='poisson'`
- **THEN** the loss of one run equals the sum of `mu - y log mu + log y!` over its samples, where `mu` is the predicted
  mean, within 1e-10

#### Scenario: Likelihood without noise
- **WHEN** the loss is `'likelihood'` and the solver has `noise='none'`
- **THEN** the compiler's report holds an issue with the code `learning-loss` that names `GradientDescentSolver` and
  says a likelihood needs a noise

### Requirement: Validation runs stop training early
`GradientDescentSolver` SHALL take `validation`, the share held out, `split`, `'runs'` to hold out whole runs or
`'time'` to hold out the last times of every run, and `patience`, and SHALL record the loss of the held-out data every
epoch as `solver/validation_loss`, stop when it has not fallen for `patience` epochs, and keep the parameters of its
lowest value.

#### Scenario: Early stop
- **WHEN** a network that overfits 4 training runs is trained with `validation=0.5` and `patience=10`
- **THEN** the training stops before the last epoch, and the recorded parameters of the last frame are those of the
  epoch of lowest validation loss

#### Scenario: Held-out times of one run
- **WHEN** a system is trained on one run of 20 times with `validation=0.25` and `split='time'`
- **THEN** the loss reads the first 15 times, and `solver/validation_loss` the forecast of the last 5 from the start of
  the run

### Requirement: One optimizer loop serves every training
The epochs, batches, optimizer state, validation, and early stopping of `GradientDescentSolver` SHALL be one private loop
that also runs the training of policies and of learned analyses, given a function from parameters and a batch to a loss
and its gradient.

#### Scenario: Same optimizer path
- **WHEN** a quadratic loss is minimised once by `GradientDescentSolver` and once by the loop with the same batches,
  optimizer, and seed
- **THEN** the parameters of every epoch are equal
