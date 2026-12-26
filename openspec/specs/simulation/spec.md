# simulation Specification

## Purpose

Runs a compiled problem with a solver that fits its form, offline or paced in real time, lets a user change parameters
while it runs, and records the result as a trajectory.

## Requirements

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
- **WHEN** the nanoparticle corona system of `docs/examples/chemistry/kinetics/plot_nanoparticle_corona.py` runs to
  `horizon=10800` with the solver left to its default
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

### Requirement: Runs can be paced in real time
A simulation SHALL accept a clock, and the real-time clock SHALL pace frames so that simulated time advances at a given
speed relative to wall time, and SHALL record how far the run fell behind.

#### Scenario: Real-time pacing
- **WHEN** a simulation with a real-time clock of speed 1 runs from time 0 to 0.5
- **THEN** the run takes at least 0.5 seconds of wall time

### Requirement: Runs are recorded as trajectories
A simulation SHALL record its frames as a trajectory that returns the time points and the values of any state by its
dotted name.

#### Scenario: Read a state over time
- **WHEN** a user asks a trajectory for `rabbits.n`
- **THEN** it returns an array with one value per recorded frame

### Requirement: Stochastic runs are reproducible
A simulation SHALL accept a random state, and two runs with the same random state SHALL produce the same trajectory.
Runs of the same system with the same random state, solver, and step SHALL produce the same trajectory on the NumPy and
the Numba backends, within floating-point rounding, from any start time to any end time.

#### Scenario: Same seed
- **WHEN** a stochastic epidemic is simulated twice with random state 0
- **THEN** the two trajectories are equal

#### Scenario: Same seed on both backends
- **WHEN** geometric Brownian motion runs with Euler-Maruyama, a step of 0.1, and random state 0 from time 0.1 to time
  0.4 on the NumPy backend and on the Numba backend
- **THEN** both runs take the same number of steps and their final states agree to within 1e-12 relative error

### Requirement: Trajectories return group variables as arrays
A trajectory SHALL return a group variable by name as an array with one leading entry per frame followed by the group
shape.

#### Scenario: Positions of a gas over time
- **WHEN** a user asks the trajectory of a 100-frame run for `gas.x` of a group of 500 molecules in two dimensions
- **THEN** it returns an array of shape `(100, 500, 2)`

### Requirement: Groups run large in real time
A simulation SHALL advance a group of 10000 non-interacting members fast enough to keep a real-time clock of
speed 1 with frames every 0.01 time units.

#### Scenario: Ideal gas in real time
- **WHEN** an ideal gas of 10000 molecules runs for 5 seconds with a real-time clock of speed 1 and dt 0.01
- **THEN** the run falls behind by no more than 0.1 seconds

### Requirement: Fixed-step steppers run compiled
The fixed-step steppers SHALL run all internal steps of a frame in compiled code, and SHALL include a fourth-order
Runge-Kutta stepper for ODE systems and a velocity Verlet stepper for systems of positions and velocities.

#### Scenario: RK4 accuracy
- **WHEN** exponential growth is integrated with `RK4` and step 0.001 until time 1
- **THEN** the result matches `e` within 1e-10 relative error

#### Scenario: Velocity Verlet conserves energy
- **WHEN** a harmonic oscillator is integrated with `VelocityVerletSolver` and step 0.01 for 1000 time units
- **THEN** its energy stays within 1e-3 relative error of the initial energy

#### Scenario: Velocity Verlet needs position and velocity pairs
- **WHEN** a population system is given to `VelocityVerletSolver`
- **THEN** a named solver error names the states that are not positions or velocities

#### Scenario: Same stochastic results as before
- **WHEN** a stochastic epidemic is simulated with a fixed random state by the compiled Gillespie stepper twice
- **THEN** the two trajectories are equal

### Requirement: Large groups run in real time with interactions
A simulation SHALL advance a group of 100000 members with a short-range pair interaction fast enough to keep a
real-time clock of speed 1 with frames every 0.01 time units.

#### Scenario: Interacting gas in real time
- **WHEN** a gas of 100000 soft spheres with cutoff pair forces runs with `VelocityVerletSolver` and step 0.01 for 2 seconds
  with a real-time clock
- **THEN** the run falls behind by no more than 0.2 seconds

### Requirement: Trajectories record observables
Trajectories SHALL hold the value of every observable of every system at every frame under the observable's path,
alongside the states.

#### Scenario: Observable by path
- **WHEN** a user asks a trajectory for `market/volume`, an observable of the subsystem `market`
- **THEN** it returns one value per frame

### Requirement: SciPy integrators persist across frames
The SciPy ODE solver SHALL keep one integrator across the frames of a run, and SHALL restart it only when the
parameters change, when the state handed to it is not the state it returned, or at a breakpoint, event, or boundary.

#### Scenario: Many frames
- **WHEN** exponential decay runs with `ScipyODESolver` until time 10 with 1000 frames
- **THEN** the drift is evaluated at most twice as often as by one SciPy integration over the same interval, and the
  final state is the same within the solver tolerance

#### Scenario: Parameter change restarts
- **WHEN** the decay rate changes to zero at time 5 of the same run
- **THEN** the state stays constant from time 5 within the solver tolerance

### Requirement: Frames and trajectories carry rewritten structures
A frame of a rewriting system SHALL carry the structure of every rewriting element at that generation, its word,
patch, or host graph, with its geometry where an interpretation is declared. A trajectory SHALL return the structure of
an element at a frame by the element's path, and the recorded structures SHALL be copies that later generations do not
change.

#### Scenario: Structure of a generation
- **WHEN** the Cantor substitution has run 4 generations and the user asks the trajectory for the structure of
  `cantor` at frame 2
- **THEN** it returns a patch of 4 intervals, and their geometry is the same after the run as during it

#### Scenario: Unknown element
- **WHEN** the user asks a trajectory for the structure of a path that is not a rewriting element
- **THEN** it raises a key error that lists the rewriting elements of the system

### Requirement: Simulations take initial states
A system SHALL take initial values that replace those of the components, by dotted state name, as start data of
`prepare`. The whole state of a quantum system SHALL be named `<system label>.state` and take a vector, a density
matrix, or `'ground'`. A system class SHALL be able to tune its initial values in `initial_state_`. Limits of a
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

### Requirement: SDE steppers draw shared and correlated increments
The SDE steppers SHALL draw the increments of shared and correlated Wiener processes from the run's random stream, in
Python and in compiled code. Two runs with the same random state SHALL be equal, and a system that names no process
SHALL reproduce the trajectory it had before shared processes existed. A backend that cannot apply a shared process
SHALL not declare support for it, so validation rejects the combination before compilation.

#### Scenario: Same seed with correlated noise
- **WHEN** a system with a correlated Wiener element runs twice with random state 0 on the Numba backend
- **THEN** the two trajectories are equal

#### Scenario: Unchanged seeded runs
- **WHEN** geometric Brownian motion runs with random state 0 and `EulerMaruyamaSolver`
- **THEN** its trajectory equals the one stored before this change

#### Scenario: Shared process on both backends
- **WHEN** one process drives two states with unit noise on the NumPy and on the Numba backend
- **THEN** on each backend the two states keep their initial difference at every frame

#### Scenario: Backend without shared noise
- **WHEN** a system with a shared process is validated with the LAMMPS backend
- **THEN** the report holds an error that names the process's first law and lists the backends that support shared noise

### Requirement: A system package plugs in its own compiler
A compiler defined outside the engine, on the public `BaseCompiler`, SHALL compile a system whose `compiler` run setting
names it, or a system passed to `simulate` with `compiler=`, and the run SHALL use the solver that compiler names,
without the engine importing the package. The compilers of the library's own forms SHALL stay private, and `simulate`
SHALL choose them from the form the system holds.

#### Scenario: Rewriting from the systems library
- **WHEN** the Koch curve system of `docs/examples/mathematics/fractals/plot_koch_curve.py`, built on
  `shared.general.rewriting`, runs `prepare().simulate(horizon=3)` without a compiler
- **THEN** the compiler of the rewriting form is chosen automatically, the run rewrites the word once per frame, and
  `skcomplex.engine` imports nothing from the gallery

#### Scenario: Quantum system without its compiler
- **WHEN** a quantum system runs through `simulate` without a compiler
- **THEN** the compiler of the operator form is chosen automatically and the run succeeds

### Requirement: A symplectic solver of fourth order
`Yoshida4Solver` SHALL integrate continuous-time systems by three velocity Verlet steps with the Yoshida coefficients,
after splitting the states into two blocks whose rates each read only the other block, a state of order 2 into its
position and velocity and states of order 1 by the sparsity of the Jacobian of the problem. A system with no such split
SHALL raise `SolverError` naming the state that prevents it and a solver that needs no split.

#### Scenario: Fourth order
- **WHEN** a harmonic oscillator whose states `q` and `p` take the rate laws of Hamilton's equations runs to time 10
  with steps of 0.1 and of 0.05
- **THEN** the error at the end shrinks by a factor between 14 and 18

#### Scenario: Non-separable Hamiltonian
- **WHEN** the restricted three-body problem, whose Hamiltonian couples coordinates and momenta in one term, is prepared
  with `Yoshida4Solver`
- **THEN** `SolverError` is raised that names a momentum whose rate reads a momentum and suggests `RK4Solver`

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

### Requirement: Runs record their draws on request
`simulate` SHALL take `record_draws`, and with `record_draws=True` the trajectory SHALL hold every named draw of the
run by name and step, with the arguments of its distribution, and every firing of a jump law with its time and law.
Draws of laws and draws that agent rules make through the named draw of the system view SHALL both be recorded.

#### Scenario: Draws of a law
- **WHEN** a map with the law `x + normal('kick', 0, s)` runs 100 steps with `record_draws=True`
- **THEN** the trajectory holds 100 values of `kick`, each with the deviation `s` it was drawn with

#### Scenario: Draws of an agent rule
- **WHEN** the stochastic Deffuant system runs 10 steps with `record_draws=True`
- **THEN** the trajectory holds the outcome draw of every encounter of every step

#### Scenario: Gillespie firings
- **WHEN** the stochastic SIR system runs under Gillespie with `record_draws=True`
- **THEN** the trajectory holds the time and the law of every firing, and the states rebuilt from them match the
  recorded states

### Requirement: Runs replay recorded draws with their log-probability
`simulate` SHALL take `replay`, a trajectory recorded with its draws, and SHALL force every named draw and every jump
firing to its recorded value while it computes the arguments of each distribution from the current parameters and
states. The replayed trajectory SHALL hold the total log-probability of the forced draws as `log_probability`.

#### Scenario: Replay at the recording parameters
- **WHEN** a recorded run of the stochastic Deffuant system is replayed with the same parameters
- **THEN** the replayed states equal the recorded states, and `log_probability` equals the sum of the log-probabilities
  of the recorded draws

#### Scenario: Replay of a jump process
- **WHEN** a recorded Gillespie run of the stochastic SIR system is replayed with other rates
- **THEN** `log_probability` equals the sum of the log propensities of the firings minus the integral of the total
  propensity over the run, at those rates

#### Scenario: Replay that does not match
- **WHEN** a trajectory is replayed on a system whose draws have other names
- **THEN** `simulate` raises `ValidationError`, whose message names the draws the system makes and the trajectory lacks

### Requirement: One prepared system simulates many times
A prepared system SHALL simulate any number of times with different horizons, drivers, and observers without compiling
again, and SHALL be prepared again with other start values or drive data without compiling again.

#### Scenario: Two runs from one preparation
- **WHEN** a user prepares a system once and calls `simulate(horizon=1.4)` and `simulate(horizon=2.0)`, then prepares
  it with the data `{'ball.x': 20.0}` and calls `simulate(horizon=2.0)`
- **THEN** all three return trajectories, the last starts from `ball.x = 20`, and the problem is compiled once

### Requirement: The solver follows from the problem unless the system names one
`prepare` SHALL infer the problem from the kinds of law present and SHALL choose the default solver of that problem
when the system's `solver` is `'auto'`. A solver or backend that does not support the problem SHALL be rejected when
preparing, with an error that names the problem and the solvers that support it.

#### Scenario: Same reactions, two solvers
- **WHEN** a conversion of units at a rate is prepared once with `solver='auto'` and once with `ScipyODESolver()`
- **THEN** the first runs as a jump process with the Gillespie solver, the second as its mean, and the model is the
  same object

#### Scenario: An unsuitable solver
- **WHEN** a system of update laws is prepared with an ODE solver
- **THEN** preparing raises `SolverError`, which names the discrete map and the solvers that support it, such as
  `IterationSolver`

### Requirement: Values of groups whose size changes
`Trajectory.get_values` SHALL return the per-agent values of a group whose size changes as a list of one array per
frame, in the order of the members at that frame.

#### Scenario: Growing vocabulary
- **WHEN** a Simon Yule run grows its words and the count of every word is read with `get_values`
- **THEN** it returns one array per frame whose length is the number of words at that frame, equal to what
  `get_agents` gives

### Requirement: Stiff reaction diffusion runs fast
Reaction diffusion systems SHALL run 40 by 40 sites to the end times of Turing pattern studies in seconds.

#### Scenario: Schnakenberg
- **WHEN** the Schnakenberg system of `docs/examples/chemistry/pattern_formation/plot_schnakenberg.py` with
  `shape=(40, 40)` and `Dv=40` simulates until 40
- **THEN** it finishes in under 30 seconds and forms the same pattern as before

### Requirement: Agent simulations take initial states
A simulation of agents SHALL take initial values of the states of an agent group by dotted name, as start data of
`prepare`, one value per agent or one shared value, including the state that places an agent on a node or a cell. A
name that is no state of the group SHALL raise a `ValidationError` that names it, and a value of the wrong length SHALL
raise one that names the group size.

#### Scenario: Opinions of voters
- **WHEN** a voter system built from a group `voters` on `nx.star_graph(10)` and an update law is prepared with the data
  `{'voters.opinion': x0}` and simulated
- **THEN** the opinions of the first frame equal `x0`

#### Scenario: Node of walkers
- **WHEN** a random walk of 5 walkers on a network, built from a group `walkers` and an update law, is prepared with the
  data `{'walkers.node': [0, 0, 1, 1, 2]}` and simulated
- **THEN** the walkers sit at those nodes in the first frame

#### Scenario: Wrong length
- **WHEN** the data `{'voters.opinion': [1, 0]}` is given to `prepare` of a group of 11 voters
- **THEN** a `ValidationError` names `voters.opinion` and the size 11

### Requirement: Linear SDEs are sampled exactly at any step
The library SHALL provide a solver that samples an SDE whose drift is affine in the state with constant coefficients
and whose noise amplitudes are constant from its exact Gaussian transition over each frame interval, with shared and
correlated noise, so that recorded states carry no discretisation error whatever the step. Its draws SHALL come from
the run's random stream.

#### Scenario: Ornstein-Uhlenbeck at a coarse step
- **WHEN** 20000 members of `dx = -x dt + sqrt(0.5) dW` start at 0 and are recorded with the exact solver every 1
  time unit
- **THEN** the variance after one frame is within 3% of `0.25 (1 - e^(-2))`, and the lag-1 autocorrelation of a
  stationary series of 20000 frames is within 0.02 of `e^(-1)`

#### Scenario: Deterministic linear flow
- **WHEN** the flow `dx/dt = A x` with `A = [[-1, -2], [2, -1]]` and no noise is recorded every 0.7 with the exact
  solver
- **THEN** every frame equals `expm(0.7 A)` applied to the previous one within 1e-12

#### Scenario: Same seed
- **WHEN** a linear SDE runs twice with the exact solver and random state 0
- **THEN** the two trajectories are equal

### Requirement: The exact sampler refuses problems that are not linear
The exact solver SHALL raise a `SolverError` that names the first offending state and suggests the numerical SDE
solver when the drift is not affine in the state, when a coefficient depends on time, or when a noise amplitude depends
on the state, and validation SHALL reject events, jumps, boundaries, delays, and renewals under it.

#### Scenario: Nonlinear drift
- **WHEN** a group `particles` whose state `x` has a drift that is not affine in `x` is simulated with the exact
  solver
- **THEN** it raises a `SolverError` that names `particles.x` and suggests `SDESolver`

#### Scenario: Multiplicative noise
- **WHEN** a state with the rate `-x` and the noise amplitude `0.3 x` is simulated with the exact solver
- **THEN** it raises a `SolverError` that names the state

### Requirement: A simulation takes its horizon from the call
`system.simulate(horizon=...)` on a prepared system SHALL run to the horizon of the call, an end time or an array of
frame times. No system SHALL keep a default horizon. A static system SHALL need none, and any other system called
without one SHALL raise a `ValidationError` that shows how to pass one.

#### Scenario: Passed end time
- **WHEN** a user calls `system.prepare().simulate(horizon=5)`
- **THEN** the run ends at time 5

#### Scenario: No end time
- **WHEN** a user calls `prepare().simulate()` with no horizon on an SIR system built from three elements and jump laws
- **THEN** it raises a `ValidationError` that shows `simulate(horizon=10)` and an array of frame times

#### Scenario: Static system
- **WHEN** a user calls `simulate()` on a prepared static system
- **THEN** it returns the one frame at the start time

#### Scenario: No default on the class
- **WHEN** a reviewer reads `BaseSystem` and the system classes of the gallery
- **THEN** no class sets `_horizon`, and no docstring states a default run

#### Scenario: No run settings on the constructor
- **WHEN** a user builds `System(until=5.0)` or `System(dt=0.1)`
- **THEN** Python raises a `TypeError` for the unexpected keyword

### Requirement: Simulating runs a prepared system
`system.simulate(horizon, data=None, observers=(), ...)` SHALL run a prepared system from its prepared state through
the times of `horizon`, with the drivers of `data`, and return a `TrajectoryResult`, as `predict` follows `fit`. The
solver and the backend SHALL be settings of the system, chosen by `prepare` when left as `'auto'`, and observers, such
as a Rerun recording, SHALL take the role of callbacks.

#### Scenario: Simulating a ready-made system
- **WHEN** a user calls `prepare().simulate(horizon=10)` on an SIR system built from three elements and jump laws
- **THEN** it returns a trajectory of the system up to time 10, with the solver `prepare` chose

#### Scenario: Settings of a system class
- **WHEN** a user calls `prepare().simulate(horizon=10)` with no other arguments on an instance of an SIR system
  class
- **THEN** the run uses the solver, observables, and initial state the class sets

#### Scenario: No removed arguments
- **WHEN** a user calls `simulate(until=10)`, `simulate(dt=0.1)`, `simulate(initial_state={...})` or
  `simulate(schedule={...})`
- **THEN** Python raises a `TypeError` for the unexpected keyword

### Requirement: The library holds the laws of the operator form
A `DynamicLaw` whose `target` lies in a Hilbert space SHALL state the operator form. Its `rate` SHALL add a Hermitian
operator to the generator, and each of its `jumps` SHALL add the collapse operator of its `change` at the non-negative
`frequency` of the jump. The law SHALL lower them into the private terms of the generator and of the
dissipators, and `OperatorCompiler` SHALL compile them, checking at compile time that the generator is Hermitian.

#### Scenario: Interaction over a lattice
- **WHEN** a nearest-neighbour exchange interaction acts on a group of 8 spins on a periodic lattice
- **THEN** the compiled generator holds 8 exchange terms, one per bond, and equals the matrix of their sum

#### Scenario: Non-Hermitian generator
- **WHEN** a user declares the generator `q.plus` for a qubit `q`
- **THEN** compiling raises a named error that names the law and says to add its adjoint

#### Scenario: A law of another form
- **WHEN** an element of a Hilbert space returns a `DynamicLaw` with `noise`, `update`, or `events`
- **THEN** compiling raises the issue `operator-term`, which names the law and `OperatorCompiler`

### Requirement: The library solves the operator form
The library SHALL hold the solvers of the operator form in `skcomplex.engine.solvers`: `UnitarySolver` for the
Schrödinger equation, `LindbladSolver` for the master equation, and `JumpTrajectoriesSolver` for quantum trajectories
drawn from the run's random stream, on QuTiP from the `physics-quantum` extra. `OperatorCompiler` SHALL name
`LindbladSolver` as its default, so an operator problem runs without the gallery.

#### Scenario: Rabi oscillation
- **WHEN** a two-level operator problem with Hamiltonian `omega / 2 * sigma_x` starts in the up state and runs with
  `UnitarySolver` to time `pi / omega`
- **THEN** the expectation of `sigma_z` goes from 1 to -1 as `cos(omega t)` within 1e-6 and the norm stays 1 within
  1e-8

#### Scenario: Spontaneous decay
- **WHEN** a two-level operator problem starts excited with the dissipator `sigma_minus` of rate `gamma` and runs with
  the default solver
- **THEN** the run uses `LindbladSolver`, the excited population decays as `exp(-gamma t)` within 1e-6, and the trace
  stays 1 within 1e-10

#### Scenario: Reproducible jumps
- **WHEN** the decaying two-level problem runs twice with `JumpTrajectoriesSolver` and the same seed
- **THEN** the two trajectories are identical, including the jump times

#### Scenario: Solvers without the gallery
- **WHEN** `skcomplex.engine.solvers` is imported and an operator problem built from core names runs
- **THEN** nothing is imported from `docs/examples/shared` or `skcomplex.systems`
