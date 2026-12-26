## RENAMED Requirements

- FROM: `### Requirement: Parameters change live in LAMMPS`
- TO: `### Requirement: Constants change live in LAMMPS`

## MODIFIED Requirements

### Requirement: Constants change live in LAMMPS
A running LAMMPS simulation SHALL apply constant changes before the next frame by reissuing the affected LAMMPS
commands.

#### Scenario: Thermostat temperature change
- **WHEN** a user raises the Langevin thermostat temperature during a LAMMPS run
- **THEN** the kinetic temperature of the gas rises towards the new value in the following frames
