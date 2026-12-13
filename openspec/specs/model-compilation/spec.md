# system-compilation Specification

## Purpose

Turns a described system into a problem of one mathematical form, with a flat state vector, a parameter vector, and
fast numeric functions that solvers evaluate.

## Requirements

### Requirement: State and parameters are addressed by path
The compiled problem SHALL give every state variable and parameter a unique dotted name built from its element or
interaction path, and SHALL map each name to its position in the flat state or parameter vector.

#### Scenario: Name of a nested state
- **WHEN** the element `rabbits` inside the subsystem `meadow` has the state `n`
- **THEN** the problem names that state `meadow/rabbits.n`

### Requirement: Parameters stay symbolic until run time
The compiled numeric functions SHALL take the parameter vector as an argument, so changing a parameter value does not
require compiling again.

#### Scenario: Same problem with new parameters
- **WHEN** the drift function of a compiled problem is evaluated twice with two parameter vectors
- **THEN** the two results reflect the two parameter values

### Requirement: The compiled problem keeps its equations
The compiled problem SHALL keep the symbolic equations of every symbolic law, so they can be displayed and analysed.

#### Scenario: Equations of an oscillator
- **WHEN** a harmonic oscillator is compiled
- **THEN** the problem lists one equation per state variable, with the velocity equation equal to `-k * x / m`

### Requirement: Groups compile independently of their size
Compiling a system SHALL build one set of numeric functions per group and law, so the compile time of a group does not
grow with its size.

#### Scenario: Large group compiles fast
- **WHEN** a group of 100000 molecules with reflecting walls is compiled
- **THEN** compiling takes no longer than compiling the same system with a group of 10 molecules, within a factor of 2

### Requirement: Group variables are addressed by group path
The compiled problem SHALL name each group variable by the group path and variable name, with a leading dimension of
the group size.

#### Scenario: Name of a group state
- **WHEN** the group `gas` of 500 molecules in a two-dimensional space has the state `x`
- **THEN** the problem has a state named `gas.x` with shape `(500, 2)`

### Requirement: Validation and compilation decide partitions by one rule
Validation and compilation SHALL decide partitions by the same rule, so a system that validates without an error SHALL
compile, and a system the compiler would reject SHALL fail validation.

#### Scenario: Validation and compilation agree
- **WHEN** every registered system is validated and compiled
- **THEN** each system that validates without an error compiles, and no system fails compilation with a partition error

### Requirement: Laws compile to a chosen backend
Compiling a system SHALL accept a backend, `numba`, `numpy` as the reference, or `auto` by default, which picks `numba`
for systems whose groups hold at least 1000 members in total and `numpy` otherwise, and both backends SHALL produce the
same numeric functions for the same system.

#### Scenario: Backends agree
- **WHEN** an ideal gas with pair interactions is compiled with both backends and evaluated on the same state
- **THEN** the drift, boundary, and update results agree to within 1e-12 relative error

#### Scenario: Automatic choice
- **WHEN** a system with a group of 1000 members and a system with two single elements are compiled with `auto`
- **THEN** the first uses the Numba backend and the second uses the NumPy backend

#### Scenario: Unknown backend
- **WHEN** a user asks for a backend that is not registered
- **THEN** a named error is raised that lists the registered backends

### Requirement: Backend substitutions are reported
When the chosen backend cannot serve the form of a problem, or a compiled kernel falls back to Python, compilation
SHALL report it with a warning that names the backend used, the part affected, and the reason, and the compiled problem
SHALL record which backend runs each part.

#### Scenario: Backend substituted for a form
- **WHEN** a lattice system is compiled with `backend='numba'` and its form runs on NumPy kernels
- **THEN** compilation warns that the lattice form runs on NumPy, and the problem records NumPy for that form

#### Scenario: Kernel falls back to Python
- **WHEN** a law holds a reduction that the Numba printer cannot translate
- **THEN** compilation warns once, naming the law kind and the reduction, and the problem records which law kinds run
  compiled

### Requirement: The Numba backend is faster on large groups
The Numba backend SHALL evaluate the functions of a large group faster than the NumPy backend.

#### Scenario: Million-member gas
- **WHEN** one step of an ideal gas of 1000000 members is evaluated with both backends after compilation
- **THEN** the Numba backend takes at most a third of the time of the NumPy backend

### Requirement: Compiled callables run inside kernels
A law value that is a Numba-compiled function SHALL be called from inside the compiled kernels, and a plain Python
callable SHALL still work through a Python path.

#### Scenario: Compiled callable law
- **WHEN** a rate law value is a Numba-compiled function of time and member values
- **THEN** the system compiles with the Numba backend and its results equal those of the NumPy backend

#### Scenario: Python callable law
- **WHEN** a rate law value is a plain Python callable and the backend is Numba
- **THEN** the system compiles and runs, with that law evaluated in Python

### Requirement: Compiled kernels are cached
The Numba backend SHALL cache compiled kernels on disk, keyed by the lowered expressions, so compiling the same system
in a new process reuses them.

#### Scenario: Second compilation
- **WHEN** the same system is compiled in two separate processes
- **THEN** the second compilation is at least five times faster than the first

### Requirement: Event loops run serial kernels
The Numba backend SHALL compile the kernels that an event loop calls once per event as serial code, whatever its
parallel setting, and SHALL keep parallel loops for the drift and pair kernels of large groups.

#### Scenario: Compiled Gillespie with the default backend
- **WHEN** a stochastic epidemic of 1000 individuals runs with the compiled Gillespie stepper on a Numba backend with
  the default parallel setting and on one with `parallel=False`, after compilation
- **THEN** the default backend takes at most 1.5 times as long as the serial one, and both give the same trajectory
  for the same random state

### Requirement: Kernels read the layout without per-call arithmetic
Compiled numeric functions SHALL compute the positions and shapes of their variables once, when they are compiled,
and SHALL NOT recompute them at every evaluation.

#### Scenario: Small system of many elements
- **WHEN** the NumPy drift of 20 populations, each with its own logistic growth interaction, is evaluated after
  compilation
- **THEN** one evaluation takes at most 250 microseconds and returns the logistic rate of every population

### Requirement: Calls over a whole group couple every member in the Jacobian pattern

The Jacobian pattern of a law whose value is a call over the whole group (`Call(..., vectorized=True)`) SHALL let
the value of every member depend on the arguments of every member, since the call receives the arguments of all
members at once.

#### Scenario: Mean-field call

- **WHEN** a rate law of a group of four members is a call over the whole group that returns the mean of a state
- **THEN** every entry of the Jacobian pattern of that state is set, and finite differences of the drift stay inside it

### Requirement: The form is derived from the laws
Compiling a validated system SHALL derive its form from the laws it lowers, and the form SHALL be an internal property
of the compiled problem rather than part of the system's definition. A system whose nested systems have different law
classes SHALL be split into partitions. Unsupported mixes SHALL be reported by validation before compilation, not by the
compiler.

#### Scenario: Deterministic ecology
- **WHEN** a system contains only rate laws
- **THEN** the compiled problem has the ODE form

#### Scenario: Stochastic epidemic
- **WHEN** a system contains only jump laws
- **THEN** the compiled problem has the jump process form

#### Scenario: Unsupported mix
- **WHEN** one system without children contains both update laws and rate laws
- **THEN** validation reports the mix, names the components by law class, and suggests moving them into nested systems,
  before the compiler runs

#### Scenario: Mix across subsystems
- **WHEN** one nested system contains only update laws and a sibling contains only rate laws
- **THEN** compiling produces a partitioned problem with a discrete map partition and an ODE partition

### Requirement: Linear programs keep the form of their system
A linear program law SHALL NOT change the form of the system that holds it. Beside rate laws under continuous time the
system SHALL keep the ODE form whose drift solves the program first, and alone or beside update laws under discrete
time it SHALL keep the map form whose step solves the program first.

#### Scenario: Program with rate laws
- **WHEN** one system under continuous time holds a linear program law and rate laws that read its variables
- **THEN** the compiled problem has the ODE form, and its drift solves the program before evaluating the rates

#### Scenario: Program under discrete time
- **WHEN** a system under discrete time holds only a linear program law
- **THEN** the compiled problem has the discrete map form, and each step solves the program once

#### Scenario: Program beside an ODE system
- **WHEN** a linear program law sits in a discrete-time nested system beside a sibling with rate laws
- **THEN** compiling produces a discrete map partition and an ODE partition
