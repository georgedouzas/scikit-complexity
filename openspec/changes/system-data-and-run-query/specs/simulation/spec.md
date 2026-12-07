## MODIFIED Requirements

### Requirement: A solver is chosen for each form
A simulation SHALL compile its system with the compiler it is given, `PassCompiler()` by default, and SHALL run the
default solver that the compiler names for the problem it compiled, or the solver given as an instance. The default ODE
solver SHALL detect stiffness and switch methods during the run, so stiff systems run with the default solver, and
SHALL choose a method whose storage fits the size of the state.

#### Scenario: Automatic solver
- **WHEN** a simulation of an ODE system runs with the solver left to its default
- **THEN** it uses the default ODE solver

#### Scenario: Solver for the wrong form
- **WHEN** a user gives a jump process solver to a simulation of an ODE system
- **THEN** running it raises a named error that names the form and the solver

#### Scenario: Stiff system built directly
- **WHEN** `NanoparticleCoronaSystem().prepare().simulate(horizon=10800)` runs with the solver left to its default
- **THEN** it finishes within 5 seconds, and its final state matches the run of its registered solver within a
  relative tolerance of 1e-4

#### Scenario: Non-stiff system keeps its accuracy
- **WHEN** a harmonic oscillator runs until 10 with the default solver
- **THEN** its final state matches the analytic solution within a relative tolerance of 1e-5

#### Scenario: Drift that vanishes at the start
- **WHEN** an oscillator at rest, forced by `sin(t)`, runs with the default solver
- **THEN** it leaves its zero drift at time 0 and follows the analytic solution within 1e-6

#### Scenario: Many coupled states
- **WHEN** 10 000 states coupled through their mean run with the default solver
- **THEN** the run uses a method other than `LSODA` and matches the analytic solution within 1e-5, and
  `ScipyODESolver(method='LSODA')` for the same system raises a named error that names the size of its dense matrix

#### Scenario: State resting on a discontinuity
- **WHEN** `bathtub` with 20 gallons runs until 6 with the default solver, so the empty tub rests on its drain switch
  once the faucet opens
- **THEN** the run warns that LSODA stalled, finishes with `RK45`, and the water drains to 0 by time 4, and
  `ScipyODESolver(method='LSODA')` for the same run raises a named error that says it stalled

### Requirement: Simulations advance frame by frame
A simulation SHALL advance from frame to frame through the times its horizon gives, handing each frame, with its time,
state, and parameters, to every observer. An array horizon SHALL give the frame times after the start frame. A number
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

### Requirement: A system package plugs in its own compiler
A compiler defined outside the engine, on the public `BaseCompiler`, SHALL compile a system whose `compiler` run setting
names it, or a system passed to `simulate` with `compiler=`, and the run SHALL use the solver that compiler names,
without the engine importing the package. The compilers of the library's own forms SHALL stay private, and `simulate`
SHALL choose them from the form the system holds.

#### Scenario: Rewriting from the systems library
- **WHEN** `KochCurveSystem().prepare().simulate(horizon=3)` runs without a compiler
- **THEN** the compiler of the rewriting form is chosen automatically, the run rewrites the word once per frame, and
  `skcomplex.core.engine` imports nothing from `skcomplex.systems`

#### Scenario: Quantum system without its compiler
- **WHEN** a quantum system runs through `simulate` without a compiler
- **THEN** the compiler of the operator form is chosen automatically and the run succeeds

### Requirement: Simulations take initial states
A system SHALL take initial values that replace those of the components, by dotted state name, as start data of
`prepare`. The whole state of a quantum system SHALL be named `<system label>.state` and take a vector, a density
matrix, or `'ground'`. A ready-made system SHALL be able to tune its initial values in `initial_state_`. Limits of a
solver, such as the largest dimension of a Hilbert space, SHALL be arguments of the solver.

#### Scenario: Ground state of a chain
- **WHEN** a spin chain is prepared with the data `{'chain.state': 'ground'}` and simulated
- **THEN** it starts from the lowest eigenstate of its Hamiltonian, and every expectation stays constant

#### Scenario: Unknown state name
- **WHEN** a system is prepared with start data of a state the system does not have
- **THEN** it raises a validation error that names the state

#### Scenario: Dimension limit of the solver
- **WHEN** a quantum system above the `max_dimension` of its solver is compiled for that solver
- **THEN** it raises an error that names the subsystems, the dimension, and the limit

### Requirement: A simulation holds a default end time
`system.simulate()` on a prepared system SHALL run to the horizon its class tunes in the private class attribute
`_horizon`, which takes the values `horizon` takes. A `horizon` passed to `simulate` SHALL take precedence, a static
system SHALL need none, and any other system with neither SHALL raise a `ValidationError` that asks for one.

#### Scenario: Stored end time
- **WHEN** a user calls `system.prepare().simulate()` for a system class whose `_horizon` is 20
- **THEN** the run ends at time 20

#### Scenario: Passed end time wins
- **WHEN** a user calls `system.prepare().simulate(horizon=5)` for a system class whose `_horizon` is 20
- **THEN** the run ends at time 5

#### Scenario: No end time
- **WHEN** a user calls `system.prepare().simulate()` for a system with no `_horizon` that is not static
- **THEN** it raises a `ValidationError` that shows how to pass a horizon

#### Scenario: No run settings on the constructor
- **WHEN** a user builds `System(until=5.0)` or `LotkaVolterraSystem(dt=0.1)`
- **THEN** Python raises a `TypeError` for the unexpected keyword

### Requirement: Simulating is a method of a prepared system
`system.simulate(horizon=None, data=None, observers=(), ...)` SHALL run a prepared system from its prepared state
through the times of `horizon`, with the drivers of `data`, and return a `TrajectoryResult`, as `predict` follows
`fit`. The solver and the backend SHALL be settings of the system, chosen by `prepare` when left as `'auto'`, and
observers, such as a Rerun recording, SHALL take the role of callbacks.

#### Scenario: Simulating a ready-made system
- **WHEN** a user calls `SIRSystem().prepare().simulate(horizon=10)`
- **THEN** it returns a trajectory of the system up to time 10, with the solver `prepare` chose

#### Scenario: Tuned settings of a system class
- **WHEN** a user calls `SIRSystem().prepare().simulate()` with no arguments
- **THEN** the run uses the horizon, solver, observables, and initial state the class tunes

#### Scenario: No removed arguments
- **WHEN** a user calls `simulate(until=10)`, `simulate(dt=0.1)`, `simulate(initial_state={...})` or
  `simulate(schedule={...})`
- **THEN** Python raises a `TypeError` for the unexpected keyword

### Requirement: Simulating is paced by a clock
`system.simulate(..., clock=None)` SHALL pace the frames against wall time with `clock`, as fast as possible by default, and in
real time with `RealTimeClock()`, to watch a run in Rerun as it goes.

#### Scenario: Real-time pacing through a clock
- **WHEN** a user calls `system.simulate(horizon=np.linspace(0.0, 0.5, 6), clock=RealTimeClock(speed=1.0))`
- **THEN** the run takes at least 0.5 seconds of wall time, and the clock records how far the run fell behind

### Requirement: Simulating checks states and scheduled values
With `checked=True`, `simulate` SHALL raise a `ValidationError` naming the state and the time when a state leaves its
domain, and `checked` SHALL default to `False`. A value that drive data sets SHALL be checked against the domain of its
parameter, as an initial value is, and against the transition and emission matrices it enters, and a failure SHALL
raise a `ValidationError`, or a `ParameterError`, which derives from it, naming the parameter and the time.

#### Scenario: Checked run
- **WHEN** a law moves a state of an alphabet of labels outside the alphabet in a run with `checked=True`
- **THEN** a `ValidationError` names the state, its values, and the time

#### Scenario: Scheduled probability above one
- **WHEN** drive data sets the probability of staying in a two-state chain to 1.5 at time 3
- **THEN** a `ParameterError`, caught by `except ValidationError`, names the parameter, the time 3, and the negative
  entry of the transition matrix

### Requirement: One prepared system simulates many times
A prepared system SHALL simulate any number of times with different horizons, drivers, and observers without compiling
again, and SHALL be prepared again with other start values or drive data without compiling again.

#### Scenario: Two runs from one preparation
- **WHEN** a user prepares a system once and calls `simulate(horizon=1.4)` and `simulate(horizon=2.0)`, then prepares
  it with the data `{'ball.x': 20.0}` and calls `simulate(horizon=2.0)`
- **THEN** all three return trajectories, the last starts from `ball.x = 20`, and the problem is compiled once

### Requirement: Agent simulations take initial states
A simulation of agents SHALL take initial values of the states of an agent group by dotted name, as start data of
`prepare`, one value per agent or one shared value, including the state that places an agent on a node or a cell. A
name that is no state of the group SHALL raise a `ValidationError` that names it, and a value of the wrong length SHALL
raise one that names the group size.

#### Scenario: Opinions of voters
- **WHEN** a `VoterSystem` on `nx.star_graph(10)` is prepared with the data `{'voters.opinion': x0}` and simulated
- **THEN** the opinions of the first frame equal `x0`

#### Scenario: Node of walkers
- **WHEN** a `RandomWalkSystem(walk='network')` of 5 walkers is prepared with the data `{'walkers.node': [0, 0, 1, 1, 2]}` and simulated
- **THEN** the walkers sit at those nodes in the first frame

#### Scenario: Wrong length
- **WHEN** the data `{'voters.opinion': [1, 0]}` is given to `prepare` of a group of 11 voters
- **THEN** a `ValidationError` names `voters.opinion` and the size 11
