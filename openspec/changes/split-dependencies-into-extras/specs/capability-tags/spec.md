## ADDED Requirements

### Requirement: Tags name the extras an object needs
The tags of every component, system, law, solver, backend, analysis, and experiment SHALL hold the extras it needs, by
name, and an object that runs in the core install SHALL hold none. A system SHALL report the extras its class declares
and those of the solver and the backend it is given. Validation SHALL report an object whose extra is not installed as
an error whose fix gives the install command.

#### Scenario: Solver of an extra
- **WHEN** a user reads the tags of `MesaSolver`
- **THEN** its extras are `agents`

#### Scenario: System given a backend of an extra
- **WHEN** a user reads the tags of `LorenzSystem(backend='jax')`
- **THEN** its extras are `jax`, while the tags of `LorenzSystem()` hold none

#### Scenario: Missing extra in validation
- **WHEN** a user validates a system with the backend `'jax'` without the `jax` extra
- **THEN** the report holds one error with the code `missing-extra` whose fix is `pip install 'scikit-complexity[jax]'`
