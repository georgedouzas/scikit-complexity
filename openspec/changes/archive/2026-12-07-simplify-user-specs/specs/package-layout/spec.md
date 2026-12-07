## MODIFIED Requirements

### Requirement: Every class derives from the base it is
Every element and group SHALL derive from `BaseElement`, every interaction from `BaseInteraction`, every space from
`BaseSpace`, every law from `BaseLaw`, every problem from `BaseProblemSpec`, every solver from `BaseSolver`, every backend
from `BaseBackend`, and every spec from `BaseSpec`, and every one of these bases
SHALL derive from `BaseConfig`. Validation SHALL read a domain's kind from the domain.

#### Scenario: Derived classes
- **WHEN** a test checks every class whose name starts with `Base` in `skcomplex.core.components`, `skcomplex.core.engine`,
  `skcomplex.core.analysis`, and `skcomplex.core.experiments` against `BaseConfig`
- **THEN** every check holds

#### Scenario: Domain of a state
- **WHEN** a quantum state lives in a subsystem whose space follows `HilbertSpaceProtocol` and the system is validated
- **THEN** validation reads its kind from that space

#### Scenario: Solver over a base problem
- **WHEN** a solver is written against `BaseSolver` alone and prepared with a `BaseProblemSpec` of its form
- **THEN** it advances the problem through `run`

### Requirement: Bases are unrelated
No base class SHALL derive from another, except that `BaseElement`, `BaseInteraction`,
`BaseNeighborhood`, `BaseSpace`, and `BaseSystem` SHALL derive from `BaseComponent`, that `BaseLaw`
SHALL derive from `BaseSpec`, and that every
configurable base, such as `BaseComponent`, `BaseSolver`, `BaseBackend`, and `BaseCompiler`, SHALL derive from
`BaseConfig`, which derives from scikit-learn's `BaseEstimator`. `BaseSpec` SHALL derive from no base.

#### Scenario: Unrelated bases
- **WHEN** a test checks every pair of base classes with `issubclass`
- **THEN** no base is a subclass of another, except the bases of components, which are subclasses of
  `BaseComponent`, `BaseLaw`, which is a subclass of `BaseSpec`, and the configurable bases, which are subclasses of
  `BaseConfig`

#### Scenario: System and interaction
- **WHEN** a test checks `System` and `BaseInteraction` against `BaseElement`
- **THEN** neither is a subclass, and a system built with a nested system and an interaction compiles and runs

### Requirement: Classes are named after their base
Every class whose ancestry reaches a base, or the concrete roots `Problem`, `Solver`, `System`, and `Schedule`, SHALL
end with that concept's name, such as `Element`, `Interaction`, `Space`, `Time`, `Law`, `Domain`, `Problem`,
`Solver`, or `Backend`, in the library, its systems, its tests, its documents, and the names given to `define`.

#### Scenario: Framework names
- **WHEN** a user imports `RateLaw` from `skcomplex.core.components.laws`, `Element` from
  `skcomplex.core.components.elements`, and `RK4Solver` from `skcomplex.core.engine.solvers`
- **THEN** every import succeeds

#### Scenario: System names
- **WHEN** every class that the system library defines or creates with `define` is listed after importing it
- **THEN** each class's name ends with the concept of the base it derives from, and none ends with `Component`

### Requirement: What every package shares lives in root modules
A module used by every package of the core SHALL live at the root of `skcomplex.core`: `base` SHALL define
`BaseConfig`, the root of every configurable class, `errors` every error and warning, `enums` the shared named
choices, and `types` every type alias built from Python, NumPy, SciPy, and Sage types, one alias per type, such as
`Array` for every float array. An alias that names a class of the library SHALL stay in the module of that class, and
the catalog SHALL keep its own aliases.

#### Scenario: Root imports
- **WHEN** a user imports `BaseConfig` from `skcomplex.core.base`, `ValidationError` from `skcomplex.core.errors`,
  and `Array` from `skcomplex.core.types`
- **THEN** every import succeeds and none of these modules imports a package

#### Scenario: One alias per type
- **WHEN** a module of the components, the engine, analysis, or experiments needs a float array
- **THEN** it imports `Array` from `skcomplex.core.types` instead of defining its own alias

### Requirement: The engine names no realization of a system package
The engine SHALL NOT list a compiler, a form, or a law kind other than those of its own packages. A form, its laws,
its compiler, and its solver that serve the systems of one field SHALL live in that field of the systems library.

#### Scenario: No realization in the engine
- **WHEN** a test searches the public names of `skcomplex.core.components`, `skcomplex.core.engine`, `skcomplex.core.systems`, and `skcomplex.core.types`
  for `KochCurveSystem`, `CantorInteraction`, `SierpinskiInteraction`, and `grigorchuk_group`
- **THEN** it finds none

#### Scenario: Rewriting in the core and the engine
- **WHEN** a user imports `WordElement`, `PatchElement`, `ProductionLaw`, `SubstitutionLaw`, and `RewritingSolver`
  from `skcomplex.systems.general.rewriting`
- **THEN** every import succeeds, the package imports no field package of `skcomplex.systems`, and the public names of
  `skcomplex.core.engine.compile` hold no compiler of a form of the library

### Requirement: Systems of the core form a components package
The systems of the core SHALL live in the package `skcomplex.core.systems`, laid out like the packages of
the components of a system: a `_base` module with the base, one private module per class, and an `__init__`
that re-exports the public names. The package SHALL re-export `BaseSystem` and `System`.
`skcomplex.core.components` SHALL hold no module of systems.

#### Scenario: Import the systems of the core
- **WHEN** a user imports `BaseSystem` and `System` from `skcomplex.core.systems`
- **THEN** every import succeeds, and the modules of the package are `_base` and `_system`

#### Scenario: Former modules are gone
- **WHEN** a user imports `skcomplex.core.components.system` or `skcomplex.core.components.mass_action`
- **THEN** the import fails with `ModuleNotFoundError`, since the project ships no alias for a moved module

#### Scenario: Former class names are gone
- **WHEN** a user imports `ReactionNetworkSystem` or the former name of the general reaction network system from
  `skcomplex.core.systems`
- **THEN** the import fails with `ImportError`, since the project ships no alias for a renamed or moved class

#### Scenario: Systems import the public package
- **WHEN** a module of `skcomplex.systems` imports `BaseSystem` or `System`
- **THEN** it imports them from `skcomplex.core.systems`, and the import contracts of the checks session
  pass

### Requirement: The base of systems imports no other module of its package
The `_base` module of `skcomplex.core.systems` SHALL define `BaseSystem` and SHALL import
no other module of its package. A concrete system module SHALL import the base downward.

#### Scenario: Base module stands alone
- **WHEN** the imports of `skcomplex.core.systems._base` are listed
- **THEN** none of them names `_system`, `_reaction_network`, or any other module of the package

#### Scenario: Building a system that is not a composite
- **WHEN** a subclass of `BaseSystem` builds its components as a `BaseSystem` that is not its own composite and is
  prepared
- **THEN** `prepare` raises `ValidationError` naming the class, as before the move

#### Scenario: Composite of a ready-made system
- **WHEN** `LotkaVolterraSystem().prepare().system_` is read
- **THEN** it is an instance of `System` imported from `skcomplex.core.systems`

### Requirement: Core elements and neighbourhoods hold no parametrised copies
The elements and spaces of the core SHALL hold no class that only fixes the arguments, the state name, or the order of
another core class. Such a class SHALL become an argument of the general class, or a realization in the systems that
subclasses the general class: in the package of the field that has its own term for it, or in
`skcomplex.systems.general` when several fields share it. A pure math convenience that the core does not build itself
SHALL get no class.

#### Scenario: Nonnegative scalar in a field
- **WHEN** a biology, physics, chemistry, economics, or social system needs a compartment, a density, or a species
- **THEN** it uses `NonnegativeElement` of `skcomplex.systems.general.elements` or a realization of its own field that
  subclasses it, and no two fields share one realization

#### Scenario: Pure math convenience
- **WHEN** a system needs the Moore neighbourhood, the von Neumann neighbourhood, or a group on the sites of a lattice
- **THEN** it uses `Neighborhood('radius')` with a metric, which the lattice also builds as its default neighbourhood, or
  an `Element` with `space=` the lattice, and no field package defines a copy of either

#### Scenario: Cones are radius neighbourhoods
- **WHEN** a flock looks at the neighbours within a radius and an angle around its heading
- **THEN** it uses `Neighborhood('radius', {'radius': radius, 'angle': angle, 'direction': 'theta'})`, the pairs are those of the cone of
  that radius and angle, and `Neighborhood('radius', {'radius': radius})` has the angle `pi`

### Requirement: The components package holds the base of every component
`skcomplex.core.components.base` SHALL define `BaseComponent`, the base of every component, and SHALL import only the
root modules of `skcomplex.core`. The base of each family of components SHALL live in the `_base` module of its
package: `BaseElement` in `elements`, `BaseInteraction` in `interactions`, `BaseNeighborhood` and `BaseSpace` in
`spaces`, and `BaseSystem` in `systems`. The base of any other concept SHALL live in that concept's
package, such as `BaseLaw`, the base of every law, in `laws`.

#### Scenario: The bases of components
- **WHEN** a user imports `BaseComponent` from `skcomplex.core.components.base`, and `BaseElement`,
  `BaseInteraction`, `BaseLaw`, `BaseSpace`, and `BaseSystem` from their packages
- **THEN** every import succeeds, and every base but `BaseComponent` and `BaseLaw` is a subclass of `BaseComponent`

#### Scenario: Other bases
- **WHEN** a user imports `BaseSolver` from `skcomplex.core.engine.solvers` and `BaseBackend` from
  `skcomplex.core.engine.backends`
- **THEN** every import succeeds, and neither is a subclass of `BaseComponent`

### Requirement: One word names the building blocks of a system
The building blocks of a system, which are its elements, interactions, spaces, neighbourhoods, times, and the
system itself, SHALL be called components in names, messages, docstrings, documentation pages, specs, and plans. The
laws that interactions hold SHALL be called laws, and are values, not components.
Part SHALL keep only its other meanings. A mathematical component, such as a vector, tensor, or connected component,
SHALL be qualified in prose, so that the bare word names a building block.

#### Scenario: The base of every component
- **WHEN** a user imports `BaseComponent` from `skcomplex.core.components.base`
- **THEN** the import succeeds, and `BaseElement`, `BaseInteraction`, `BaseNeighborhood`, `BaseSpace`,
  and `BaseSystem` are subclasses of it, and `BaseLaw` is not

#### Scenario: Other meanings of part
- **WHEN** a reader searches the library for part
- **THEN** every match is a real or imaginary part, a part of a tensor or of the rates, a site, edge, or hyperedge of
  a space, a piece of a delay, a word, a patch, or a string, a domain word of one model, or ordinary English

### Requirement: Dependencies run from experiments to analysis to engine to components
The packages of `skcomplex.core` SHALL import downward in the order `experiments`, `analysis`, `engine`, `components`,
and the modules `base`, `types`, `enums`, and `errors` of `skcomplex.core` below them, so `analysis` never imports
`experiments`, `engine` imports neither, `components` imports none of them, and those modules import no package.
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

### Requirement: Systems use only the public core
Modules of `skcomplex.systems` SHALL import only public names of the packages of `skcomplex.core` and third-party
libraries, never private modules or names.

#### Scenario: Private core import
- **WHEN** a module of `skcomplex.systems` imports a private module, such as `skcomplex.core.engine.compile._compilation`
- **THEN** the import contracts of the checks session fail and name the module and the import

### Requirement: The package holds two subpackages
The package SHALL expose exactly two subpackages, `skcomplex.core` and `skcomplex.systems`, the catalog of systems,
and no module beside them. The root modules `base`, `types`, `enums`, and `errors` of `skcomplex.core` SHALL hold
`BaseConfig`, the aliases, the enums, and the errors, and its packages `components`, `systems`, `engine`,
`analysis`, and `experiments` SHALL hold the parts of a system, the systems of the core, what runs a system, what
measures a run, and what runs many systems.

#### Scenario: Framework imports
- **WHEN** a user imports `Element` from `skcomplex.core.components.elements`, `run_problem` from
  `skcomplex.core.engine.runtime`, `RK4Solver` from `skcomplex.core.engine.solvers`, `entropy` from
  `skcomplex.core.analysis`, and `sweep` from `skcomplex.core.experiments`
- **THEN** every import succeeds

#### Scenario: Old paths
- **WHEN** a user imports `skcomplex.engine`, `skcomplex.analysis`, `skcomplex.errors`, or `skcomplex.models`
- **THEN** the import fails, since the old paths keep no alias
