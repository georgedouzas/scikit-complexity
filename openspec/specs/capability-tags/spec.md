# capability-tags Specification

## Purpose
Lets components, roles, and functions declare what they can do as capability tags, so a system derives its tags from
its components and a function checks them before it runs, apart from the topics that file a system in the catalog.

## Requirements

### Requirement: Roles accept tags
An interaction SHALL declare, per role, the tags of the elements it accepts, and `prepare` SHALL reject an element
whose tags it does not accept, with a message that names the role, the element, and the tag.

#### Scenario: A rate law on a boolean state
- **WHEN** a rate interaction binds an element whose state has the domain `boolean`
- **THEN** preparing the system raises an error that names the role, the element, and the domain `boolean`

### Requirement: Functions read tags
`simulate`, solvers, backends, analyses, and experiments SHALL declare the tags they support or need, and SHALL read
the tags of the system or of the trajectory before doing any work. `simulate` SHALL choose the default solver from the
tags, and SHALL reject a solver or a backend that does not support them, naming the tag.

#### Scenario: A solver that does not fit
- **WHEN** a system whose laws all have the law form `rate` is prepared with `GillespieSolver`
- **THEN** preparing raises a `TagError` naming the solver and the law form `rate`

#### Scenario: A jump law under an ODE solver
- **WHEN** a system with a jump law is prepared with an ODE solver such as `RungeKuttaSolver(method='euler')`
- **THEN** the jump runs as the rate laws of its mean, and no error is raised

#### Scenario: An analysis that needs a deterministic system
- **WHEN** a Lyapunov analysis is given a trajectory of a system whose randomness is `stochastic`
- **THEN** it raises an error that names the tag `randomness`

### Requirement: Capability tags are separate from catalog topics
Capability tags SHALL be general and SHALL live in the core. Topical tags of the catalog, such as `epidemic` or
`chaos`, SHALL stay catalog metadata of `skcomplex.systems`, and the catalog SHALL show and filter by both.

#### Scenario: Filtering the catalog by capability
- **WHEN** a user filters the catalog for discrete-time stochastic systems on networks
- **THEN** the listing holds every such system and no other, whatever its topical tags

### Requirement: Systems derive their tags from their components
A `System` SHALL derive its tags from its components and SHALL NOT declare them: time and space SHALL agree
across its components, law kinds and domains SHALL be the union of those of its components, and randomness SHALL be
stochastic when any component is. Components whose time or space disagree SHALL make `get_tags()` raise an error that
names the components and the tag.

#### Scenario: A stochastic system
- **WHEN** a system holds a rate interaction and a noise interaction
- **THEN** its tags hold the law kinds `rate` and `noise` and the randomness `stochastic`

#### Scenario: Components that disagree
- **WHEN** a system holds an element on a lattice and an element on a network with no space that joins them
- **THEN** `get_tags()` raises an error that names both elements and the tag `space`

### Requirement: Components return capability tags
Every element, interaction, and law SHALL return its capability tags from a plain method `get_tags()`, as a frozen
`Tags` value with the fields `time`, `domains`, `space`, `laws`, `randomness`, and `structure`, and flags such as
`differentiable`. Tags SHALL depend only on the parameters of the component, so they are known before `prepare`.

#### Scenario: Tags that follow a parameter
- **WHEN** an interaction whose `kind` parameter selects a jump law is given `kind='stochastic'`
- **THEN** its tags hold the law kind `jump` and the randomness `stochastic`

### Requirement: Tag fields take named values
The fields of `Tags` SHALL take these values: `time` (continuous, discrete, static), `domains` (real, integer, boolean,
categorical, complex, vector, matrix group, power series), `space` (none, continuous, lattice, network, hypergraph, cell
complex, phase space, curved spacetime), `laws` (rate, noise, jump, update, equation, sampling, topology), `randomness`
(deterministic, stochastic), and `structure` (fixed, variable membership, changing topology).

#### Scenario: Tags of an element
- **WHEN** `get_tags()` is called on an element with a boolean state on a lattice
- **THEN** its tags hold the domain `boolean` and the space `lattice`, before the element is prepared

### Requirement: Tags name the extras an object needs
The tags of every component, system, law, solver, backend, analysis, and experiment SHALL hold the extras it needs, by
name, and an object that runs in the core install SHALL hold none. A system SHALL report the extras its class declares
and those of the solver and the backend it is given. The validation report that `prepare` raises SHALL hold an error for
every such extra that is not installed, whose fix gives the install command.

#### Scenario: Solver of an extra
- **WHEN** a user reads the tags of `LammpsSolver`
- **THEN** its extras are `physics-particles`

#### Scenario: System given a backend of an extra
- **WHEN** a user reads the tags of `LorenzSystem(backend='jax')`
- **THEN** its extras are `learning`, while the tags of `LorenzSystem()` hold none

#### Scenario: Missing extra in validation
- **WHEN** a user prepares a system with the backend `'jax'` without the `learning` extra
- **THEN** `prepare` raises before compiling, and its report holds one error with the code `missing-extra` whose fix
  is `pip install 'scikit-complexity[learning]'`
