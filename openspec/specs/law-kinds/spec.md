# law-kinds Specification

## Purpose

Defines the two laws in which every model states its rules: a dynamic law for how states change over time and a static
law for which states are allowed or chosen, their keyword-only fields, the checks of those fields, and how the terms a
law holds decide the problem a system is.

## Requirements

### Requirement: Two laws state every rule
The library SHALL expose exactly two law classes, `DynamicLaw` and `StaticLaw`, from `skcomplex.components.laws`, and no
other public law class. An element or an interaction SHALL hold its rules as instances of these two in `laws_`. The
scenarios below write `x`, `k`, and the other single letters for the values a law reads with `system.get_value`, such as
`x = s.get_value('ball.x')`, and `t` for `s.get_value('time')`.

#### Scenario: The public laws
- **WHEN** a user lists the public names of `skcomplex.components.laws` that are law classes
- **THEN** the list holds `DynamicLaw` and `StaticLaw` alone

#### Scenario: A former class
- **WHEN** a user imports `RateLaw` from `skcomplex.components.laws`
- **THEN** the import fails with `ImportError`

### Requirement: Laws are written as scikit-learn estimators
Both laws SHALL derive from scikit-learn's `BaseEstimator` through the private `BaseLaw`. Their constructor SHALL take
every field by keyword and only store each argument unmodified under its own name, and `get_params`, `set_params`, and
`clone` SHALL work on them. A positional argument SHALL raise `TypeError`. A law SHALL check its fields in `_check`,
never in its constructor.

#### Scenario: Positional arguments
- **WHEN** a user writes `DynamicLaw(x, -g)`
- **THEN** a `TypeError` is raised

#### Scenario: Parameters of a law
- **WHEN** a user builds `DynamicLaw(target=x, rate=-k * x)` and calls `get_params()`
- **THEN** the result maps `target` to `x` and `rate` to `-k * x`, and every other field to `None` or `''`

#### Scenario: A cloned law
- **WHEN** a user clones that law and calls `set_params(rate=-x)` on the clone
- **THEN** the clone holds the new rate, and the first law keeps `-k * x`

#### Scenario: Checks wait for the owner
- **WHEN** a user builds `DynamicLaw(target=x, rate=-x, update=0)`
- **THEN** the law is created without error, and preparing the interaction that states it raises the error that
  `update` excludes `rate`

### Requirement: A dynamic law states how its target changes
`DynamicLaw` SHALL take `target`, `rate`, `noise`, `noise_params`, `update`, `increment`, `update_params`, `jumps`,
`events`, and `label`. `rate` SHALL give the rate of change of `target` in continuous time, `noise` the size of a random
kick added to that change, `update` the next value of `target` after a step of discrete time, and `increment` a change
added to it at each step.

#### Scenario: A falling ball
- **WHEN** a system holds `DynamicLaw(target=s.get_value('ball.x', order=2), rate=-9.81)` on a ball at height 10 at rest
- **THEN** a run gives the height `10 - 9.81 * t**2 / 2` at every frame within 1e-8

#### Scenario: A logistic map
- **WHEN** a system holds `DynamicLaw(target=x, update=r * x * (1 - x))` with `r = 2` and `x = 0.2`
- **THEN** a run of 50 steps ends within 1e-10 of 0.5

### Requirement: A dynamic law on a Hilbert space states an open quantum evolution
A `DynamicLaw` whose target lies in a Hilbert space SHALL read its `rate` as the Hermitian generator `H` of
`dx/dt = -i H x` and each of its `jumps` as one Lindblad term, the collapse operator `change` at the rate `frequency`,
and `OperatorCompiler` SHALL compile them. Any other term on such a target SHALL raise the issue `operator-term`, which
names the term and the law.

#### Scenario: Decay of a qubit
- **WHEN** a qubit `q` has `DynamicLaw(target=q.psi, jumps={'decay': {'frequency': 0.5, 'change': q.minus}})`
- **THEN** the run with the default solver uses `LindbladSolver` and the excited population decays as `exp(-0.5 t)`
  within 1e-6

#### Scenario: Noise on an operator target
- **WHEN** a law on a Hilbert-space target holds `noise`
- **THEN** validation raises the issue `operator-term`, naming `noise` and the label of the law

### Requirement: Jumps and events are named groups of a dynamic law
`jumps` SHALL be a dict from the name of each jump to a dict of `frequency`, `probability`, or `waiting`, with `change`
and `reset`. `events` SHALL be a dict from the name of each event to a dict of `when`, `reset`, `direction`, and
`stop`. A trajectory SHALL record each firing under its name.

#### Scenario: A reaction
- **WHEN** a law holds `jumps={'binding': {'frequency': k * a * b, 'change': {a: -1, b: -1, c: +1}}}`
- **THEN** a jump run fires `binding`, records its firings under that name, and conserves `a + c` and `b + c`

#### Scenario: A bouncing ball
- **WHEN** a law holds `events={'bounce': {'when': x, 'reset': {v: -0.9 * v}, 'direction': -1}}`
- **THEN** the velocity changes sign at each crossing of zero and the trajectory records each `bounce`

### Requirement: Settings of a term go in its params dict
`noise_params` SHALL take `convention`, `process`, `conserved`, and `hurst`, `update_params` SHALL take `source`,
`neighborhood`, `reads`, `rule`, `rule_params`, `arrays`, `score`, `stochastic`, `activity`, and `order`, and the
`objective_params` of a `StaticLaw` SHALL take `infeasible` and `duals`, each with the meaning of the field of the same
name before this change, and `order` that of the key of `schedule_params`. A key outside these SHALL be a validation
issue that names the law.

#### Scenario: Fractional noise
- **WHEN** a law holds `noise=sigma` and `noise_params={'hurst': 0.7}`
- **THEN** the increments of the run are positively correlated, as with `hurst=0.7` before this change

#### Scenario: Unknown key
- **WHEN** a law holds `update_params={'schedule': 'random'}`
- **THEN** validation reports an issue that names the law, the key `schedule`, and the solver param `schedules`

### Requirement: A static law states what holds or is chosen
`StaticLaw` SHALL take `constraint`, `objective`, `over`, `active`, `objective_params`, and `label`. `constraint` SHALL
be an expression equal to zero or a relation `==`, `<=`, or `>=`, and `objective` an expression, or a sequence of them
minimised in order, that the values in `over` minimise or are sampled by.

#### Scenario: A circuit node
- **WHEN** a system holds `StaticLaw(constraint=i1 + i2 - i3)` with rate laws for two of the currents
- **THEN** every frame of a run satisfies `i1 + i2 = i3` within 1e-9

#### Scenario: A magnet
- **WHEN** a lattice system holds `StaticLaw(objective=energy / T, over=spin)` and runs under Metropolis sampling
- **THEN** below the critical temperature the magnetisation stays away from zero

### Requirement: The owner checks the fields of a law
The interaction that returns a law SHALL check its fields when it is prepared, and each error SHALL name the label of
the law, the field, and the fix. `update` and `increment` SHALL exclude each other and exclude `rate` and `noise`,
`probability` SHALL need discrete time and `frequency` continuous time, `waiting` SHALL exclude both and
`change`, and a `StaticLaw` SHALL hold one of `constraint` and `objective`.

#### Scenario: Rate and update together
- **WHEN** a law holds both `rate` and `update`
- **THEN** preparing its interaction raises a validation error that names the law and both fields

#### Scenario: Constraint and objective together
- **WHEN** a `StaticLaw` holds both `constraint` and `objective`
- **THEN** preparing its interaction raises a validation error that names the law and both fields

### Requirement: The terms of the laws decide the problem
The compiler SHALL decide the form of a system from the terms its laws hold, not from their classes: rates alone an ODE,
rates and noise an SDE, frequencies a jump process, updates a map, constraints with rates a differential-algebraic
system, and objectives alone a static problem, as the seven classes decided before this change.

#### Scenario: Same form as before
- **WHEN** a system of today is rewritten with the two laws field for field
- **THEN** it compiles to the same form, picks the same default solver, and runs to the same trajectory with the same
seed

### Requirement: Run settings belong to the solver
The order of updates SHALL be solver params that name laws by label: `schedules` keyed by label for
`IterationSolver` and `LatticeSolver`, and the `laws` of each phase in the `phases` of `IterationSolver` and
`MesaSolver`. A label that a solver names and no law has SHALL be a validation issue `law-unknown`.

#### Scenario: A random schedule
- **WHEN** a lattice rule labelled `copy` runs under `LatticeSolver(schedules={'copy': 'random-sequential'})`
- **THEN** its cells update one at a time in a random order at each step, as the schedule on the law did

#### Scenario: A phase by label
- **WHEN** a count labelled `count` and its copy labelled `copy` run under
  `IterationSolver(phases={'count': {'laws': ['count']}, 'copy': {'laws': ['copy']}})`
- **THEN** the copy reads the count of the same step

#### Scenario: An unknown label
- **WHEN** a solver names `schedules={'walk': 'sequential'}` and no law is labelled `walk`
- **THEN** validation reports an issue with the code `law-unknown` that lists the labels of the laws

### Requirement: An objective over the run states optimal control
A `StaticLaw` whose objective holds `integral(...)` or `final(...)` SHALL be a run objective over the values in
`over`, which no dynamic law may change and whose bounds come from their elements' domains. `integral` or `final`
outside an objective SHALL be a validation issue.

#### Scenario: A linear quadratic regulator
- **WHEN** a system holds `DynamicLaw(target=s.get_value('plant.x', order=1), rate=a * x + b * u)` and
  `StaticLaw(objective=integral(x**2 + r * u**2), over=u)`
- **THEN** the compiler marks the problem as a run objective with the control `u`

#### Scenario: A changed control
- **WHEN** `over` names a value that a dynamic law changes
- **THEN** validation reports an issue that names the value and the law that changes it

### Requirement: Objectives that read each other form a game
Two or more `StaticLaw` objectives whose `over` sets are disjoint and whose objectives read values in each other's
`over` SHALL form a game with one player per law, labelled by the law. Objectives that read no value of another's
`over` SHALL stay separate minimisations.

#### Scenario: A duopoly
- **WHEN** two firms each hold an objective over their own quantity that reads the other's quantity through the price
- **THEN** the compiler marks the problem as a game with two players, labelled by the two laws

#### Scenario: Two separate cells
- **WHEN** two cells each hold a linear objective over their own fluxes that reads nothing of the other
- **THEN** the compiler keeps two separate linear programs, as before this change
