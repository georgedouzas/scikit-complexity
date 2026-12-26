## MODIFIED Requirements

### Requirement: Simulations advance frame by frame
A simulation SHALL advance from frame to frame through the times its horizon gives, handing each frame, with its time,
state, and constants, to every observer. An array horizon SHALL give the frame times after the start frame. A number
SHALL give the end time, with frames 1 apart for discrete forms and, for continuous forms, 0.01 apart, raised to the
smallest 1, 2, or 5 times a power of ten that keeps a bounded run at most 1000 frames.

#### Scenario: Frames of an ODE run
- **WHEN** an ODE system is simulated with `horizon=np.linspace(0.0, 1.0, 11)`
- **THEN** its observers receive frames at times 0, 0.1, ..., 1

#### Scenario: Discrete time
- **WHEN** a discrete map is simulated with `horizon=10`
- **THEN** its observers receive frames at the integer times 0 to 10

#### Scenario: Default frames of a short run
- **WHEN** an ODE system is simulated with `horizon=1`
- **THEN** its observers receive 101 frames, 0.01 apart

#### Scenario: Default frames of a long run
- **WHEN** an ODE system is simulated with `horizon=1000`
- **THEN** its observers receive 1001 frames, 1 apart, instead of 100001

#### Scenario: Irregular frame times
- **WHEN** an ODE system is simulated with `horizon=[0.5, 2.0, 7.25]`
- **THEN** the trajectory holds the frames at times 0, 0.5, 2, and 7.25

#### Scenario: Frame times of a discrete form
- **WHEN** a discrete map is simulated with `horizon=[1.5, 3.0]`
- **THEN** it raises a `ValidationError` that names the form and the time 1.5, which is not a whole step

### Requirement: SciPy integrators persist across frames
The SciPy ODE solver SHALL keep one integrator across the frames of a run, and SHALL restart it only when the
constants change, when the state handed to it is not the state it returned, or at a breakpoint, event, or boundary.

#### Scenario: Many frames
- **WHEN** exponential decay runs with `ScipyODESolver` until time 10 with 1000 frames
- **THEN** the drift is evaluated at most twice as often as by one SciPy integration over the same interval, and the
  final state is the same within the solver tolerance

#### Scenario: Parameter change restarts
- **WHEN** the decay rate changes to zero at time 5 of the same run
- **THEN** the state stays constant from time 5 within the solver tolerance

### Requirement: Simulating checks states and scheduled values
With `checked=True`, `simulate` SHALL raise a `ValidationError` naming the state and the time when a state leaves its
domain, and `checked` SHALL default to `False`. A value that drive data sets SHALL be checked against the domain of its
constant, as an initial value is, and against the transition and emission matrices it enters, and a failure SHALL
raise a `ValidationError`, or a `ConstantError`, which derives from it, naming the constant and the time.

#### Scenario: Checked run
- **WHEN** a law moves a state of an alphabet of labels outside the alphabet in a run with `checked=True`
- **THEN** a `ValidationError` names the state, its values, and the time

#### Scenario: Scheduled probability above one
- **WHEN** drive data sets the probability of staying in a two-state chain to 1.5 at time 3
- **THEN** a `ConstantError`, caught by `except ValidationError`, names the constant, the time 3, and the negative
  entry of the transition matrix

### Requirement: Runs replay recorded draws with their log-probability
`simulate` SHALL take `replay`, a trajectory recorded with its draws, and SHALL force every named draw and every jump
firing to its recorded value while it computes the arguments of each distribution from the current constants and
states. The replayed trajectory SHALL hold the total log-probability of the forced draws as `log_probability`.

#### Scenario: Replay at the recording parameters
- **WHEN** a recorded run of the stochastic Deffuant system is replayed with the same constants
- **THEN** the replayed states equal the recorded states, and `log_probability` equals the sum of the log-probabilities
  of the recorded draws

#### Scenario: Replay of a jump process
- **WHEN** a recorded Gillespie run of the stochastic SIR system is replayed with other rates
- **THEN** `log_probability` equals the sum of the log propensities of the firings minus the integral of the total
  propensity over the run, at those rates

#### Scenario: Replay that does not match
- **WHEN** a trajectory is replayed on a system whose draws have other names
- **THEN** `simulate` raises `ValidationError`, whose message names the draws the system makes and the trajectory lacks
