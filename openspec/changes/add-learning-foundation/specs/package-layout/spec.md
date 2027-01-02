# Spec Delta

## ADDED Requirements

### Requirement: The data package holds observed runs
`skcomplex` SHALL hold the package `data` beside its other packages, with the functions that simulate and split observed
runs and turn them into arrays.

#### Scenario: The data package
- **WHEN** a user lists the public names of `skcomplex.data`
- **THEN** they are `observe`, `split_runs`, and `make_arrays`

## MODIFIED Requirements

### Requirement: Dependencies run from experiments to analysis to engine to components
The packages of `skcomplex` SHALL import downward in the order `experiments`, `analysis`, `data`, `systems`, `engine`,
`components`, so no package imports one before it, with the root modules `base`, `types`, `extras`, `enums`, and
`errors` below them, which import no package. `data` SHALL import only `skcomplex.systems`, the runtime of the engine,
and the root modules. Within `components` and within `engine`, each package SHALL import only the packages listed before
it.

#### Scenario: Upward import
- **WHEN** a module of `skcomplex.engine.backends` imports from `skcomplex.engine.solvers`
- **THEN** the import contracts of the checks session fail and name the importing module and the imported one

#### Scenario: Core reaching the engine
- **WHEN** a module of `skcomplex.components.elements` imports from `skcomplex.engine.compile`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Analysis reaching experiments
- **WHEN** a module of `skcomplex.analysis` imports from `skcomplex.experiments`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Data reaching experiments
- **WHEN** a module of `skcomplex.data` imports from `skcomplex.experiments`, `skcomplex.analysis`, or
  `skcomplex.components`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Systems and engine reaching upward
- **WHEN** a module of `skcomplex.systems` imports from `skcomplex.data`, `skcomplex.analysis`, or
  `skcomplex.experiments`, or a module of `skcomplex.engine` imports from `skcomplex.systems`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Extras below every package
- **WHEN** a module of `skcomplex.components.spaces` loads a library of an extra
- **THEN** it imports `load_extra` from `skcomplex.extras`, and the import contracts pass
