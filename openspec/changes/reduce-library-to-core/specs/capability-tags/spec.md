## MODIFIED Requirements

### Requirement: Tags name the extras an object needs
The tags of every component, system, law, solver, backend, analysis, and experiment SHALL hold the extras it needs, by
name, and an object that runs in the core install SHALL hold none. A system SHALL report the extras its class declares
and those of the solver and the backend it is given. The validation report that `prepare` raises SHALL hold an error for
every such extra that is not installed, whose fix gives the install command.

#### Scenario: Solver of an extra
- **WHEN** a user reads the tags of `LammpsSolver`
- **THEN** its extras are `physics-particles`

#### Scenario: System given a backend of an extra
- **WHEN** a user reads the tags of a `System` given the backend `'jax'`
- **THEN** its extras are `learning`, while the tags of the same system without that backend hold none

#### Scenario: Missing extra in validation
- **WHEN** a user prepares a system with the backend `'jax'` without the `learning` extra
- **THEN** `prepare` raises before compiling, and its report holds one error with the code `missing-extra` whose fix
  is `pip install 'scikit-complexity[learning]'`

## REMOVED Requirements

### Requirement: Capability tags are separate from catalog topics
**Reason**: The catalogue and the topics of system classes are removed, so capability tags are the only tags.
**Migration**: Read the capability tags with `get_tags`, which the top-level package `skcomplex` re-exports.
