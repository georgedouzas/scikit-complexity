## MODIFIED Requirements

### Requirement: Systems are selected by their extras
`extras=None` SHALL keep every system, `extras='installed'` the systems whose extras are all installed, and a
sequence of extra names the systems whose extras are all among them, so `extras=()` keeps the systems that run in the
core install. An unknown extra name SHALL raise `ValidationError`.

#### Scenario: Systems of the core
- **WHEN** a user calls `all_systems(extras=())`
- **THEN** `LotkaVolterraSystem` is listed, `QuantumHeisenbergSystem` is not, and no system module is imported to
  decide it

#### Scenario: Systems of the current install
- **WHEN** a user with only the `physics-quantum` extra calls `all_systems(extras='installed')`
- **THEN** `QuantumHeisenbergSystem` and the systems of the core are listed, and no system that needs `physics-particles` is

#### Scenario: Unknown extra
- **WHEN** a user calls `all_systems(extras=['quantm'])`
- **THEN** `ValidationError` names the unknown extra and lists the extras of the package
