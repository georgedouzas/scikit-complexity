## MODIFIED Requirements

### Requirement: LAMMPS is available after installation
Installing the package with the `physics-particles` extra SHALL install a LAMMPS build that loads on macOS and Linux without
further steps. Without the extra, the LAMMPS backend SHALL raise `MissingExtraError` naming the extra `physics-particles`.

#### Scenario: LAMMPS loads
- **WHEN** the package is installed with pip and the `physics-particles` extra in a new virtual environment on macOS or Linux
- **THEN** the LAMMPS backend starts a LAMMPS instance without a missing library error

#### Scenario: LAMMPS without the extra
- **WHEN** a user runs a system on the LAMMPS backend in the core install
- **THEN** `MissingExtraError` names the backend, the extra `physics-particles`, and the install command
