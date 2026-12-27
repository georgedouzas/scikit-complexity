## MODIFIED Requirements

### Requirement: Estimators are the components and the engine
The estimators of the library SHALL be the systems, which are prepared and simulated, and the engine classes, which
are prepared and run. Elements and interactions SHALL be systems, so each can be prepared and simulated on its own.
Spaces, laws, and neighbourhoods SHALL be components that a system prepares, with no `run` and no `simulate`.
Experiments and calibration SHALL be functions.

#### Scenario: Listing estimators
- **WHEN** a test lists the public classes of `skcomplex` that have `simulate` or `run`
- **THEN** every one is a system or an engine class, elements and interactions among the systems, and none is a space,
  a law, or an experiment

#### Scenario: A lone element runs
- **WHEN** a user calls `Element('ball', states={'x': 10.0}).prepare().simulate(horizon=1.0)`
- **THEN** the trajectory holds `ball.x` at 10.0 at every frame

#### Scenario: A lone interaction runs
- **WHEN** a user prepares and simulates an interaction with constants and no element to act on
- **THEN** the run is static and the system lists its constants in `constants_`

### Requirement: Systems form a class hierarchy
`BaseSystem` SHALL be the one class of every component that is a system, with `prepare`, `simulate`, nesting, and
`get_tags()` derived from the components. Its constructor SHALL take `label`, `states`, `constants`, `laws`,
`components`, `space`, and the arguments of a run, each empty by default. `Element`, `Interaction`, and `System` SHALL
be its three named uses, which add no argument, and no class SHALL be chosen by mathematical form.

#### Scenario: Generic composite
- **WHEN** a user builds `System(components=[ball, gravity])`
- **THEN** it is a `BaseSystem`, and its tags come from its components

#### Scenario: One signature
- **WHEN** a test compares the constructor arguments of `Element`, `Interaction`, and `System`
- **THEN** they are the same arguments, with the same defaults

## ADDED Requirements

### Requirement: Each named use rejects what it does not hold
Checking an `Element` SHALL reject components that are not elements, checking an `Interaction` SHALL reject components
that are not interactions, and checking a `System` SHALL accept every argument. Each error SHALL name the component, its
kind, and the named use that holds it.

#### Scenario: An interaction inside an element
- **WHEN** a user prepares `Element('ball', states={'x': 1.0}, components=[gravity])` with an interaction `gravity`
- **THEN** a named validation error says that an element holds elements and that a system holds both kinds

#### Scenario: An element inside an interaction
- **WHEN** a user prepares an interaction with `components=[ball]`
- **THEN** a named validation error says that an interaction holds interactions and that a system holds both kinds
