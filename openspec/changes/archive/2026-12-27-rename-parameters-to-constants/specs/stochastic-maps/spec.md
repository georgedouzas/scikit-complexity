## MODIFIED Requirements

### Requirement: Update laws draw random values
The modelling layer SHALL provide uniform, normal, Bernoulli, and categorical draws as symbolic expressions that update
laws use like any other expression. The arguments of a draw MAY be expressions of states and constants, and SHALL take
their values from before the step. A draw SHALL take a fresh value at every step, independently for every member of a
group.

#### Scenario: Uniform draw statistics
- **WHEN** an element with the update `x ← uniform('u', 0, 1)` runs for 100000 steps
- **THEN** the mean of `x` is 0.5 within 0.005 and its lag-1 autocorrelation is below 0.01 in absolute value

#### Scenario: Independent members
- **WHEN** a group of 1000 members has the update `x ← x + normal('step', 0, 1)` and runs for 100 steps from 0
- **THEN** the variance of `x` over the members is 100 within 15%, and the correlation of the final values of the first
  500 members with those of the last 500 is 0 within 0.1

#### Scenario: State-dependent arguments
- **WHEN** the Bernoulli probability of a draw is the expression `p * x` of a state `x` and a constant `p`
- **THEN** each step uses the values of `x` and `p` before the step

### Requirement: Transition laws give discrete-time Markov chains
A transition law SHALL move a state over a finite alphabet, a categorical domain or the integers from 0 to `n - 1`, to
the value drawn from the row of a transition matrix that the state's current value selects. Matrix entries SHALL be
numbers or expressions of constants, and SHALL change live with them. A transition law SHALL be a kind of update law,
so it combines with other update laws in the discrete map form.

#### Scenario: Stationary distribution
- **WHEN** a two-symbol chain with transition matrix `[[0.9, 0.1], [0.4, 0.6]]` runs for 100000 steps
- **THEN** the fraction of steps in the first symbol is 0.8 within 0.01

#### Scenario: Live matrix change
- **WHEN** a running chain's stay probability constant changes from 0.9 to 0.5
- **THEN** the frames after the change follow the new matrix, and the run-length distribution of the first symbol
  changes from mean 10 to mean 2

### Requirement: Markov matrices are checked
Compiling a transition law SHALL check that its matrix is square without a source, has one column per value of the
target alphabet and one row per value of the selecting state, has nonnegative entries, and has rows that sum to one
within 1e-9, using the constant values at compile time. Changing a constant of a running simulation SHALL apply the
same check to every matrix that the constant enters.

#### Scenario: Row that does not sum to one
- **WHEN** a transition matrix has a row that sums to 0.9
- **THEN** compiling raises a named error that names the law, the row, and the sum

#### Scenario: Live change breaks a row
- **WHEN** a running simulation sets a constant so that a matrix entry becomes negative
- **THEN** the change is rejected with a named error that names the constant, the law, and the entry, and the
  simulation keeps the previous value
