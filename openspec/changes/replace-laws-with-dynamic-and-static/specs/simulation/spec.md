## MODIFIED Requirements

### Requirement: The library holds the laws of the operator form
A `DynamicLaw` whose `target` lies in a Hilbert space SHALL state the operator form. Its `rate` SHALL add a Hermitian
operator to the generator, and each of its `jumps` SHALL add the collapse operator of its `change` at the non-negative
`frequency` of the jump. `LawTermsPass` SHALL lower them into the private terms of the generator and of the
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
