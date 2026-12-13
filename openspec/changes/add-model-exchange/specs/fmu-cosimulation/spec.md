## Purpose

Lets a user run a Functional Mock-up Unit for co-simulation of FMI 2.0 or 3.0 as an element of a system, alone or
beside native partitions, so models exported by Modelica tools and other simulators join the library's systems.

## ADDED Requirements

### Requirement: An FMU is an element of a system
`FmuElement(label, path=...)` SHALL hold an FMU for co-simulation of FMI 2.0 or 3.0. When prepared, it SHALL read the
model description of the FMU, and its numeric outputs SHALL become its states, its parameters its parameters, and its
inputs the values it reads.

#### Scenario: Variables of the element
- **WHEN** a user prepares an element on the Reference FMU `Dahlquist` of FMI 3.0
- **THEN** the element has the state `x` with the start value 1 and the parameter `k` with the value 1

### Requirement: Names and types of FMU variables are checked
A name of the FMU SHALL become a state or parameter name by replacing every character that no identifier holds with an
underscore, and two names that become one SHALL raise a named error. String, binary, and clock variables SHALL stay out
of the element unless a user names them, which SHALL raise a named error.

#### Scenario: Names that collide
- **WHEN** an FMU has the outputs `a.b` and `a_b`
- **THEN** a `ValidationError` names both outputs and the state name `a_b` they share

#### Scenario: String output named
- **WHEN** a user lists the string output of the Reference FMU `Feedthrough` in `outputs`
- **THEN** a `ValidationError` names the output and its type, and says that outputs are numbers

### Requirement: An FMU runs alone as a system
A system that holds only an `FmuElement` SHALL compile to a problem of the form `'functional mock-up unit'` and run
with `FmuSolver` by default, which steps the FMU with its own integrator and reads its outputs at every communication
step. The trajectory SHALL name its states `<element>.<output>`, and a run SHALL equal a run of the same FMU with
fmpy at the same communication step.

#### Scenario: Dahlquist steps exactly
- **WHEN** the Reference FMU `Dahlquist` of FMI 2.0 and of FMI 3.0 runs alone with `k = 1` for 10 steps of 0.1
- **THEN** the trajectory holds `x` equal to `0.9^n` at the step `n` within 1e-12 for both versions

#### Scenario: Same as fmpy
- **WHEN** the Reference FMU `VanDerPol` runs alone until time 20 with frames every 0.1
- **THEN** its outputs equal fmpy's `simulate_fmu` of the same FMU with the output interval 0.1 within 1e-12

#### Scenario: Parameters from the system
- **WHEN** a user sets the parameter `k` of the `Dahlquist` element to 2 with `set_params` before the run
- **THEN** the trajectory holds `x` equal to `0.8^n` within 1e-12

### Requirement: Unsupported FMUs are rejected before running
`FmuSolver` SHALL check the FMU before the first frame and SHALL raise one named error that lists every reason it cannot
run it: no interface for co-simulation, an FMI version other than 2.0 and 3.0, and no binary for the running platform.

#### Scenario: Model exchange only
- **WHEN** a user runs an FMU that offers only the interface for model exchange
- **THEN** a `BackendError` names the FMU and says that it needs the interface for co-simulation

#### Scenario: Missing binary
- **WHEN** a user runs an FMU that holds binaries for Windows alone
- **THEN** a `BackendError` names the running platform and the platforms the FMU holds

### Requirement: Inputs and outputs connect an FMU to other partitions
An `FmuElement` SHALL bind each of its inputs to a state of the system by its dotted name, and inside a co-simulation
the FMU SHALL read that state held from the last synchronisation point. A law of another partition SHALL read an output
of the FMU by the state name of the element, held in the same way. An input bound to no state SHALL keep its start
value or the value given in `values`.

#### Scenario: Feedthrough of a native state
- **WHEN** the continuous input of the Reference FMU `Feedthrough` is bound to the state `source.x` of a native element
  with `dx/dt = 1` and the system runs with `CoSimulationSolver` at `sync_dt = 0.1`
- **THEN** the continuous output of the FMU at every synchronisation point equals `source.x` at the previous one within
  1e-12

#### Scenario: Native law reads an FMU output
- **WHEN** a native element follows `dy/dt = x - y`, where `x` is the output of the `Dahlquist` element, and the system
  runs with `CoSimulationSolver` at `sync_dt = 0.1`
- **THEN** over every synchronisation interval `y` follows `dy/dt = x_k - y` within 1e-6, where `x_k` is the output of
  the FMU at the start of the interval

#### Scenario: Unknown state
- **WHEN** an input of an `FmuElement` is bound to a dotted name that no state of the system has
- **THEN** a `ValidationError` names the input and the dotted name

### Requirement: Tunable parameters change live
A running FMU SHALL apply a change of a tunable parameter before its next communication step, and a change of a fixed
parameter after the start SHALL raise a named error that names the parameter.

#### Scenario: Tunable parameter
- **WHEN** a user changes the tunable parameter of the Reference FMU `Feedthrough` in the middle of a run
- **THEN** the output that reads it shows the new value from the next communication step

#### Scenario: Fixed parameter
- **WHEN** a user changes the fixed parameter of the Reference FMU `Feedthrough` in the middle of a run
- **THEN** a `SolverError` names the parameter and says that it is fixed after initialization

### Requirement: FMUs need the extra exchange
`FmuElement` and `FmuSolver` SHALL load fmpy from the optional extra `exchange` when they are prepared, SHALL name
`exchange` in their tags, and SHALL raise `MissingExtraError` naming the class, the extra, and the install command when
the extra is not installed. Importing the package SHALL NOT import fmpy.

#### Scenario: Extra missing
- **WHEN** a user prepares an `FmuElement` in an environment without the `exchange` extra
- **THEN** a `MissingExtraError` says `pip install 'scikit-complexity[exchange]'`
