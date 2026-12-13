## MODIFIED Requirements

### Requirement: Dependencies run from experiments to analysis to engine to components
The packages of `skcomplex.core` SHALL import downward in the order `experiments`, `analysis`, `engine`, `components`,
and the modules `base`, `types`, `extras`, `enums`, and `errors` of `skcomplex.core` below them, so `analysis` never
imports `experiments`, `engine` imports neither, `components` imports none of them, and those modules import no package.
Within `components` and within `engine`, each package SHALL import only the packages listed before it.

#### Scenario: Upward import
- **WHEN** a module of `skcomplex.core.engine.backends` imports from `skcomplex.core.engine.solvers`
- **THEN** the import contracts of the checks session fail and name the importing module and the imported one

#### Scenario: Core reaching the engine
- **WHEN** a module of `skcomplex.core.components.elements` imports from `skcomplex.core.engine.compile`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Analysis reaching experiments
- **WHEN** a module of `skcomplex.core.analysis` imports from `skcomplex.core.experiments`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Extras below every package
- **WHEN** a module of `skcomplex.core.components.spaces` loads a library of an extra
- **THEN** it imports `load_extra` from `skcomplex.core.extras`, and the import contracts pass

### Requirement: What every package shares lives in root modules
A module used by every package of the core SHALL live at the root of `skcomplex.core`: `base` SHALL define
`BaseConfig`, `errors` every error and warning, `enums` the shared named choices, `extras` the loading of the
libraries of the extras, and `types` every type alias built from Python, NumPy, SciPy, and Sage types, one per type,
such as `Array`. An alias that names a class SHALL stay in the module that holds or imports that class, and the catalog
SHALL keep its own aliases.

#### Scenario: Root imports
- **WHEN** a user imports `BaseConfig` from `skcomplex.core.base`, `ValidationError` from `skcomplex.core.errors`,
  `load_extra` from `skcomplex.core.extras`, and `Array` from `skcomplex.core.types`
- **THEN** every import succeeds and none of these modules imports a package

#### Scenario: One alias per type
- **WHEN** a module of the components, the engine, analysis, or experiments needs a float array
- **THEN** it imports `Array` from `skcomplex.core.types` instead of defining its own alias
