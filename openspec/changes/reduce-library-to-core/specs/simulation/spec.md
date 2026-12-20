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

## ADDED Requirements

### Requirement: The library holds the laws of the operator form
The library SHALL hold `GeneratorLaw`, which adds a Hermitian operator to the generator, and `DissipatorLaw`, which adds
a jump operator with a non-negative rate, in `skcomplex.core.components.laws`, and `OperatorCompiler` SHALL compile
them for any element whose value names a Hilbert space, checking at compile time that the generator is Hermitian.

#### Scenario: Interaction over a lattice
- **WHEN** a nearest-neighbour exchange interaction acts on a group of 8 spins on a periodic lattice
- **THEN** the compiled generator holds 8 exchange terms, one per bond, and equals the matrix of their sum

#### Scenario: Non-Hermitian generator
- **WHEN** a user declares the generator `q.plus` for a qubit `q`
- **THEN** compiling raises a named error that names the law and says to add its adjoint

#### Scenario: A law of another form
- **WHEN** an element of a Hilbert space returns a `RateLaw`
- **THEN** compiling raises a named error that names the law and `OperatorCompiler`

### Requirement: The library solves the operator form
The library SHALL hold the solvers of the operator form in `skcomplex.core.engine.solvers`: `UnitarySolver` for the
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
- **WHEN** `skcomplex.core.engine.solvers` is imported and an operator problem built from core names runs
- **THEN** nothing is imported from `docs/examples/shared` or `skcomplex.systems`

