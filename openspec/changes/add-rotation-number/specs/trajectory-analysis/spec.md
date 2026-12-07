## ADDED Requirements

### Requirement: Phases have a mean rotation frequency
`rotation_number` of kind `'phase'` SHALL return, for every phase series of a trajectory or an array, the mean
frequency, the slope of the unwrapped phase against time fitted by least squares after a transient. It SHALL unwrap
every step into one period around an expected step, and SHALL take the period from the state, `2π` when the state
declares none, or a `period` setting.

#### Scenario: Phase slips of the Adler equation
- **WHEN** a user takes the rotation number of `difference.phi` of `AdlerEquationSystem` with detuning 2 and coupling
  1, run to 200
- **THEN** the mean frequency is within 1e-2 of `sqrt(3)`

#### Scenario: Locked phase
- **WHEN** the same system runs with detuning 0.5 and coupling 1
- **THEN** the mean frequency is within 1e-3 of 0

#### Scenario: Wrapped phase of a group
- **WHEN** a user takes the rotation number of `oscillators.theta` of `KuramotoSystem` with 50 oscillators at four
  times the critical coupling, after a transient of 50
- **THEN** it returns one frequency per oscillator, labelled `oscillators.theta[i]`, and at least 40 of them are
  within 1e-2 of their median

### Requirement: Maps have a winding number
`rotation_number` SHALL return the winding number of every series, its mean frequency divided by the period, in turns
per iteration for a map and per unit time for a flow, or the mean frequency divided by a `reference` frequency when
one is given.

#### Scenario: Rigid rotation
- **WHEN** a user takes the rotation number of `map.theta` of `CircleMapSystem` with `K = 0` and `Omega = 0.3`, run
  for 1000 iterations with `period=1`
- **THEN** the winding number is within 1e-9 of 0.3

#### Scenario: Mode locking
- **WHEN** a user takes the rotation number of the circle map with `K = 0.9` for `Omega = 0.1` and for `Omega = 0.5`,
  with `period=1` and the expected step `Omega`
- **THEN** the winding numbers are within 1e-3 of 0 and of 1/2

#### Scenario: Ratio to a drive
- **WHEN** a user takes the rotation number of a phase that turns at 1.5 radians per unit time with `reference=3`
- **THEN** the winding number is within 1e-6 of 0.5

### Requirement: Phase-plane angles have a mean rotation frequency
`rotation_number` of kind `'plane'` SHALL read a pair of series `(x, v)`, or one state and its derivative named by the
state alone, and SHALL measure the angle `atan2(-(v - v0), x - x0)` around a centre `(x0, v0)`, by default the time
mean of the pair, so a clockwise turn in the phase plane has a positive frequency. It SHALL return its mean frequency
and winding number as the kind `'phase'` does.

#### Scenario: Harmonic motion
- **WHEN** a user takes the rotation number of kind `'plane'` of the columns `cos(2 t)` and `-2 sin(2 t)` sampled
  every 0.01 up to 100
- **THEN** the mean frequency is within 1e-6 of 2

#### Scenario: Van der Pol limit cycle
- **WHEN** a user takes the rotation number of kind `'plane'` of `oscillator.x` of `VanDerPolSystem` with `mu = 0.1`
  and no force, after a transient of 100
- **THEN** it reads `oscillator.x` and `oscillator.x'`, and the mean frequency is within 1e-2 of 1

#### Scenario: Wrong number of series
- **WHEN** a user takes the rotation number of kind `'plane'` of three series
- **THEN** it raises `AnalysisError`, whose message says that the kind reads a pair `(x, v)` or one state with a
  derivative
