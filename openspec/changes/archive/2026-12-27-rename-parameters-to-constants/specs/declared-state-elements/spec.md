## MODIFIED Requirements

### Requirement: An element declares its variables from data

An element SHALL accept its states and constants as data at construction, each with its spec, and the compiler SHALL
treat them as it treats annotated constructor arguments.

#### Scenario: Same results as annotated states

- **WHEN** a system is built once with annotated states and once with the same states given as data
- **THEN** both simulations give the same trajectory within 1e-12

#### Scenario: Cloning

- **WHEN** a user clones an element declared from data
- **THEN** the clone has the same states and specs, and a change to the clone's constants leaves the original unchanged
