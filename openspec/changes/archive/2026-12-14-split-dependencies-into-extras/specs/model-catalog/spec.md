## MODIFIED Requirements

### Requirement: Systems are discovered with all_systems
`all_systems(field=None, topics=(), tags=None, extras=None)` SHALL return the name and class of every ready-made
system, in the role of `sklearn.utils.all_estimators()`. Selecting by field, topics, or extras SHALL read the class
definitions statically and import only the modules of the systems it returns. Filtering by capability tags SHALL import
the systems it filters.

#### Scenario: Listing by field without imports
- **WHEN** a user calls `all_systems(field='physics/mechanics')` in a fresh interpreter
- **THEN** the systems of that field are returned, and no module of another subfield is imported

#### Scenario: Filtering by capability
- **WHEN** a user calls `all_systems(tags={'randomness': 'stochastic', 'space': 'network'})`
- **THEN** every listed system has those tags

## ADDED Requirements

### Requirement: Systems are selected by their extras
`extras=None` SHALL keep every system, `extras='installed'` the systems whose extras are all installed, and a
sequence of extra names the systems whose extras are all among them, so `extras=()` keeps the systems that run in the
core install. An unknown extra name SHALL raise `ValidationError`.

#### Scenario: Systems of the core
- **WHEN** a user calls `all_systems(extras=())`
- **THEN** `LotkaVolterraSystem` is listed, `QuantumHeisenbergSystem` is not, and no system module is imported to
  decide it

#### Scenario: Systems of the current install
- **WHEN** a user with only the `quantum` extra calls `all_systems(extras='installed')`
- **THEN** `QuantumHeisenbergSystem` and the systems of the core are listed, and no system that needs `particles` is

#### Scenario: Unknown extra
- **WHEN** a user calls `all_systems(extras=['quantm'])`
- **THEN** `ValidationError` names the unknown extra and lists the extras of the package
