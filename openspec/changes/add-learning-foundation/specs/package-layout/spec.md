# Spec Delta

## MODIFIED Requirements

### Requirement: Dependencies run from experiments to analysis to engine to components
The packages of `skcomplex.core` SHALL import downward in the order `experiments`, `analysis`, `data`, `systems`,
`engine`, `components`, so no package imports one before it, with the root modules `base`, `types`, `enums`, and
`errors` below them, which import no package. `data` SHALL import only `skcomplex.core.systems`, the runtime of the
engine, and the root modules. Within `components` and within `engine`,
each package SHALL import only the packages listed before it.

#### Scenario: Upward import
- **WHEN** a module of `skcomplex.core.engine.backends` imports from `skcomplex.core.engine.solvers`
- **THEN** the import contracts of the checks session fail and name the importing module and the imported one

#### Scenario: Core reaching the engine
- **WHEN** a module of `skcomplex.core.components.elements` imports from `skcomplex.core.engine.compile`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Analysis reaching experiments
- **WHEN** a module of `skcomplex.core.analysis` imports from `skcomplex.core.experiments`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Data reaching experiments
- **WHEN** a module of `skcomplex.core.data` imports from `skcomplex.core.experiments`, `skcomplex.core.analysis`, or
  `skcomplex.core.components`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Systems and engine reaching upward
- **WHEN** a module of `skcomplex.core.systems` imports from `skcomplex.core.data`, `skcomplex.core.analysis`, or
  `skcomplex.core.experiments`, or a module of `skcomplex.core.engine` imports from `skcomplex.core.systems`
- **THEN** the import contracts of the checks session fail and name the module

### Requirement: The package holds two subpackages
The package SHALL expose exactly two subpackages, `skcomplex.core` and the catalog `skcomplex.systems`, and no module
beside them. The root modules `base`, `types`, `enums`, and `errors` of `skcomplex.core` SHALL hold `BaseConfig`, the
aliases, enums, and errors, and its packages `components`, `systems`, `engine`, `analysis`, `data`, and `experiments`
SHALL hold the parts of a system, the systems of the core, what runs a system, what measures a run, observed data, and
what runs many systems.

#### Scenario: Framework imports
- **WHEN** a user imports `Element` from `skcomplex.core.components.elements`, `System` from `skcomplex.core.systems`,
  `run_problem` from `skcomplex.core.engine.runtime`, `RK4Solver` from `skcomplex.core.engine.solvers`, `entropy` from
  `skcomplex.core.analysis`, `observe` from `skcomplex.core.data`, and `sweep` from `skcomplex.core.experiments`
- **THEN** every import succeeds

#### Scenario: The data package
- **WHEN** a user lists the public names of `skcomplex.core.data`
- **THEN** they are the functions that simulate and split observed runs and turn them into arrays, `observe`,
  `split_runs`, and `make_arrays`

#### Scenario: Old paths
- **WHEN** a user imports `skcomplex.engine`, `skcomplex.analysis`, `skcomplex.errors`, `skcomplex.core.specs`, or
  `skcomplex.models`
- **THEN** the import fails, since the old paths keep no alias
