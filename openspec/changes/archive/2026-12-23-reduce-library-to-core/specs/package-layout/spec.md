## ADDED Requirements

### Requirement: The package holds the library alone
The package SHALL hold the packages `skcomplex.components`, `skcomplex.engine`, `skcomplex.systems`,
`skcomplex.analysis`, and `skcomplex.experiments`, and the root modules `base`, `types`, `extras`, `enums`, `errors`,
and `_tags`, and SHALL hold no `skcomplex.core`. `skcomplex.systems` SHALL hold `BaseSystem` and `System`. The
distribution SHALL contain no ready-made system and no package of a field. The top-level package SHALL re-export the
tags.

#### Scenario: Library imports
- **WHEN** a user imports `Element` from `skcomplex.components.elements`, `RK4Solver` from `skcomplex.engine.solvers`,
  `System` from `skcomplex.systems`, `ValidationError` from `skcomplex.errors`, and `Tags` and `get_tags` from
  `skcomplex`
- **THEN** every import succeeds

#### Scenario: Former paths
- **WHEN** a user imports `skcomplex.core` or `skcomplex.systems.biology.ecology`
- **THEN** the import fails with `ModuleNotFoundError`, since the project ships no alias for a moved or removed module

#### Scenario: Contents of the distribution
- **WHEN** a reviewer lists the modules of the built wheel
- **THEN** none lies under `skcomplex/core` or a package of a field, and no module defines a ready-made system

## MODIFIED Requirements

### Requirement: Dependencies run from experiments to analysis to engine to components
The packages of `skcomplex` SHALL import downward in the order `experiments`, `analysis`, `engine`, `components`,
and the modules `base`, `types`, `extras`, `enums`, and `errors` of `skcomplex` below them, so `analysis` never
imports `experiments`, `engine` imports neither, `components` imports none of them, and those modules import no package.
Within `components` and within `engine`, each package SHALL import only the packages listed before it.

#### Scenario: Upward import
- **WHEN** a module of `skcomplex.engine.backends` imports from `skcomplex.engine.solvers`
- **THEN** the import contracts of the checks session fail and name the importing module and the imported one

#### Scenario: Core reaching the engine
- **WHEN** a module of `skcomplex.components.elements` imports from `skcomplex.engine.compile`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Analysis reaching experiments
- **WHEN** a module of `skcomplex.analysis` imports from `skcomplex.experiments`
- **THEN** the import contracts of the checks session fail and name the module

#### Scenario: Extras below every package
- **WHEN** a module of `skcomplex.components.spaces` loads a library of an extra
- **THEN** it imports `load_extra` from `skcomplex.extras`, and the import contracts pass

### Requirement: The test tree mirrors the source tree
Every test module SHALL test one module of `skcomplex` and SHALL live at the path that mirrors it, so
`tests/<package>/test_<module>.py` tests `skcomplex.<package>._<module>`. No test module SHALL
check repository conventions, documentation tooling, or documentation data.

#### Scenario: Test without a mirrored module
- **WHEN** the test modules under `tests` are listed
- **THEN** each one names a module of `skcomplex` at the mirrored path

### Requirement: The engine problems package holds what a system compiles to
`skcomplex.engine.problems` SHALL hold `BaseProblem`, the compiler's `Problem`, and the kernels, printers,
and searches that a problem's numeric functions are written from. It SHALL import no other package of
`skcomplex.engine` than `types`. A backend SHALL be passed to compilation as an instance, and without one the
compiler SHALL choose `NumbaBackend` for large systems and `NumpyBackend` for the others.

#### Scenario: Problem bases
- **WHEN** a user imports `BaseProblem`, `Problem`, and `BaseKernel` from `skcomplex.engine.problems`
- **THEN** every import succeeds

#### Scenario: Backend chosen by size
- **WHEN** a system whose groups hold 10 members in total is compiled without a backend
- **THEN** the compiled problem runs on `NumpyBackend`

### Requirement: The runtime reads the base problem
The runtime SHALL run any problem through what `BaseProblem` holds, and SHALL read the compiler's fields only of
a `Problem`. The operator and rewriting problems SHALL derive from `BaseProblem` alone, with the fields they
use.

#### Scenario: Problems beyond the compiler's
- **WHEN** a quantum system and a rewriting system are simulated and recorded
- **THEN** both runs succeed, and neither problem is a subclass of `skcomplex.engine.problems.Problem`

### Requirement: A system compiler is not a pass
`BaseCompiler` of `skcomplex.engine.compile` SHALL be the public base of the compilers that compile a whole system
of one form to a problem, the compilers of the library's forms included, and SHALL be unrelated to `BasePass`,
whose subclasses are steps of one compilation.

#### Scenario: Quantum compiler
- **WHEN** a test checks the compiler that `simulate` chooses for a quantum system against `BaseCompiler` and `BasePass`
- **THEN** it derives from the first and not from the second

### Requirement: Every class derives from the base it is
Every element and group SHALL derive from `BaseElement`, every interaction from `BaseInteraction`, every space from
`BaseSpace`, every law from `BaseLaw`, every problem from `BaseProblemSpec`, every solver from `BaseSolver`, every backend
from `BaseBackend`, and every spec from `BaseSpec`, and every one of these bases
SHALL derive from `BaseConfig`. Validation SHALL read a domain's kind from the domain.

#### Scenario: Derived classes
- **WHEN** a test checks every class whose name starts with `Base` in `skcomplex.components`, `skcomplex.engine`,
  `skcomplex.analysis`, and `skcomplex.experiments` against `BaseConfig`
- **THEN** every check holds

#### Scenario: Domain of a state
- **WHEN** a quantum state lives in a subsystem whose space follows `HilbertSpaceProtocol` and the system is validated
- **THEN** validation reads its kind from that space

#### Scenario: Solver over a base problem
- **WHEN** a solver is written against `BaseSolver` alone and prepared with a `BaseProblemSpec` of its form
- **THEN** it advances the problem through `run`

### Requirement: Classes are named after their base
Every class whose ancestry reaches a base, or the concrete roots `Problem`, `Solver`, `System`, and `Schedule`, SHALL
end with that concept's name, such as `Element`, `Interaction`, `Space`, `Time`, `Law`, `Domain`, `Problem`,
`Solver`, or `Backend`, in the library, its gallery, its tests, its documents, and the names given to `define`.

#### Scenario: Framework names
- **WHEN** a user imports `RateLaw` from `skcomplex.components.laws`, `Element` from
  `skcomplex.components.elements`, and `RK4Solver` from `skcomplex.engine.solvers`
- **THEN** every import succeeds

#### Scenario: System names
- **WHEN** every class that the gallery scripts and `docs/examples/shared` define or create with `define` is listed
  after running them
- **THEN** each class's name ends with the concept of the base it derives from, and none ends with `Component`

### Requirement: What every package shares lives in root modules
A module used by every package of the core SHALL live at the root of `skcomplex`: `base` SHALL define
`BaseConfig`, `errors` every error and warning, `enums` the shared named choices, `extras` the loading of the
libraries of the extras, and `types` every type alias built from Python, NumPy, SciPy, and Sage types, one per type,
such as `Array`. An alias that names a class SHALL stay in the module that holds or imports that class.

#### Scenario: Root imports
- **WHEN** a user imports `BaseConfig` from `skcomplex.base`, `ValidationError` from `skcomplex.errors`,
  `load_extra` from `skcomplex.extras`, and `Array` from `skcomplex.types`
- **THEN** every import succeeds and none of these modules imports a package

#### Scenario: One alias per type
- **WHEN** a module of the components, the engine, analysis, or experiments needs a float array
- **THEN** it imports `Array` from `skcomplex.types` instead of defining its own alias

### Requirement: Library packages hold general operations
The core, the engine, analysis, and experiments SHALL hold general operations named mathematically: every public class
SHALL name what it computes or simulates, and its choices SHALL name variants of that operation. A name taken from one
application field SHALL appear only in the gallery, as a realization that subclasses the general class in a gallery
script or in `docs/examples/shared` and fixes its settings.

#### Scenario: Field name in a library package
- **WHEN** a reviewer lists the public classes and the choices of the core, the engine, analysis, and experiments
- **THEN** none is named after a quantity of one application field, such as the Binder cumulant, the polar order, or
  the segregation index

#### Scenario: Field measure in the systems library
- **WHEN** a physics gallery script reports the Binder cumulant of its magnetisation
- **THEN** it uses a realization of the physics field that subclasses the general distribution analysis and only fixes
  its settings

### Requirement: The engine surface is its pipeline
Every package of `skcomplex.engine` SHALL re-export only classes: the bases a developer subclasses, the classes of
the pipeline from a system to a trajectory, and the frozen values a client reads, with no public function. Every helper
of one class SHALL be a private method of that class.

#### Scenario: Engine surface listing
- **WHEN** a user lists the public names of every package of `skcomplex.engine`
- **THEN** every name is a class derived from a base of its package, and none is `compile_system`, `validate`, or a
  helper of a single pass, such as `values_of`, `member_of`, or `hilbert_of`

#### Scenario: A user solver
- **WHEN** a user subclasses the solver base, implements its hooks, and passes an instance to a simulation
- **THEN** the simulation runs with that solver

### Requirement: The engine names no realization of a system package
The engine SHALL NOT list a compiler, a form, or a law kind other than those of its own packages. A form, its laws,
its compiler, and its solver that serve the systems of one field SHALL live in `docs/examples/shared`.

#### Scenario: No realization in the engine
- **WHEN** a test searches the public names of `skcomplex.components`, `skcomplex.engine`, `skcomplex.systems`, and
  `skcomplex.types` for `KochCurveSystem`, `CantorInteraction`, `SierpinskiInteraction`, and `grigorchuk_group`
- **THEN** it finds none

#### Scenario: Rewriting in the core and the engine
- **WHEN** a gallery script imports `WordElement`, `PatchElement`, `ProductionLaw`, `SubstitutionLaw`, and
  `RewritingSolver` from `shared.general.rewriting`
- **THEN** every import succeeds, the module imports no field package of `shared`, and the public names of
  `skcomplex.engine.compile` hold no compiler of a form of the library

### Requirement: The library calls its ready-made items systems
Every identifier, path, documentation page, and sentence of the library SHALL call a ready-made item of the gallery a
system, never a model, including scientific names such as "the SIR system". Identifiers of other libraries, such as
`mesa.Model`, and the titles of cited references SHALL keep their own wording.

#### Scenario: Catalog identifiers
- **WHEN** a user lists the classes that the gallery scripts define
- **THEN** every ready-made system class ends in `System`

#### Scenario: Prose of the documentation
- **WHEN** a reviewer searches the README, the user guide, and the docstrings for the word model as a name of a
  ready-made system
- **THEN** it appears only in identifiers of other libraries and in the titles of cited references

### Requirement: A system module defines its system completely
Every gallery script that defines a system class SHALL hold the elements,
interactions, views, and helpers that only that system uses, so the script reads as a complete example.
`docs/examples/shared` SHALL NOT hold a component module that serves a single system.

#### Scenario: Reading one system
- **WHEN** a reader opens the gallery script that defines the class of `ActiveWalkersSystem`
- **THEN** the element, interaction, and view classes that only `ActiveWalkersSystem` uses are defined in that script

#### Scenario: Component module of one system
- **WHEN** `docs/examples/shared` holds a module that defines no system class and is imported by the script of only
  one system
- **THEN** the convention check fails and names the module and the script that should hold it

### Requirement: Estimators for what is defined, functions for what is done
The public API SHALL hold systems and engine classes as estimators, elements, interactions, spaces, and laws as their
configurable parts and values, and public functions for analysing and running experiments. Simulating SHALL be the
method `simulate` of a prepared system, and no free function `simulate` SHALL exist.

#### Scenario: Public surface
- **WHEN** a test lists the public names of `skcomplex.engine`
- **THEN** it finds solvers, backends, observers, and `Trajectory`, and no `simulate`

#### Scenario: A system package brings its own form
- **WHEN** a gallery script or a module of `docs/examples/shared` defines a solver on the public engine bases for a
  law of its own
- **THEN** a system of that script prepares with it, and the engine core names no class of the field

### Requirement: Systems of the core form a components package
The systems of the core SHALL live in the package `skcomplex.systems`, laid out like the packages of
the components of a system: a `_base` module with the base, one private module per class, and an `__init__`
that re-exports the public names. The package SHALL re-export `BaseSystem` and `System`.
`skcomplex.components` SHALL hold no module of systems.

#### Scenario: Import the systems of the core
- **WHEN** a user imports `BaseSystem` and `System` from `skcomplex.systems`
- **THEN** every import succeeds, and the modules of the package are `_base` and `_system`

#### Scenario: Former modules are gone
- **WHEN** a user imports `skcomplex.components.system` or `skcomplex.components.mass_action`
- **THEN** the import fails with `ModuleNotFoundError`, since the project ships no alias for a moved module

#### Scenario: Former class names are gone
- **WHEN** a user imports `ReactionNetworkSystem` or the former name of the general reaction network system from
  `skcomplex.systems`
- **THEN** the import fails with `ImportError`, since the project ships no alias for a renamed or moved class

#### Scenario: Systems import the public package
- **WHEN** a gallery script imports `BaseSystem` or `System`
- **THEN** it imports them from `skcomplex.systems`

### Requirement: The base of systems imports no other module of its package
The `_base` module of `skcomplex.systems` SHALL define `BaseSystem` and SHALL import
no other module of its package. A concrete system module SHALL import the base downward.

#### Scenario: Base module stands alone
- **WHEN** the imports of `skcomplex.systems._base` are listed
- **THEN** none of them names `_system`, `_reaction_network`, or any other module of the package

#### Scenario: Building a system that is not a composite
- **WHEN** a subclass of `BaseSystem` builds its components as a `BaseSystem` that is not its own composite and is
  prepared
- **THEN** `prepare` raises `ValidationError` naming the class, as before the move

#### Scenario: Composite of a ready-made system
- **WHEN** `LotkaVolterraSystem().prepare().system_` is read in its gallery script
- **THEN** it is an instance of `System` imported from `skcomplex.systems`

### Requirement: Core elements and neighbourhoods hold no parametrised copies
The elements and spaces of the core SHALL hold no class that only fixes the arguments, the state name, or the order of
another core class. Such a class SHALL become an argument of the general class, or a realization in the gallery that
subclasses the general class: in `shared/<field>` of the field that has its own term for it, or in `shared/general`
when several fields share it. A pure math convenience that the core does not build itself SHALL get no class.

#### Scenario: Nonnegative scalar in a field
- **WHEN** a biology, physics, chemistry, economics, or social system needs a compartment, a density, or a species
- **THEN** it uses `NonnegativeElement` of `shared.general.elements` or a realization of its own field that
  subclasses it, and no two fields share one realization

#### Scenario: Pure math convenience
- **WHEN** a system needs the Moore neighbourhood, the von Neumann neighbourhood, or a group on the sites of a lattice
- **THEN** it uses `Neighborhood('radius')` with a metric, which the lattice also builds as its default neighbourhood, or
  an `Element` with `space=` the lattice, and no field package of `docs/examples/shared` defines a copy of either

#### Scenario: Cones are radius neighbourhoods
- **WHEN** a flock looks at the neighbours within a radius and an angle around its heading
- **THEN** it uses `Neighborhood('radius', {'radius': radius, 'angle': angle, 'direction': 'theta'})`, the pairs are those of the cone of
  that radius and angle, and `Neighborhood('radius', {'radius': radius})` has the angle `pi`

### Requirement: One word names the building blocks of a system
The building blocks of a system, which are its elements, interactions, spaces, neighbourhoods, times, and the
system itself, SHALL be called components in names, messages, docstrings, documentation pages, specs, and plans. The
laws that interactions hold SHALL be called laws, and are values, not components.
Part SHALL keep only its other meanings. A mathematical component, such as a vector, tensor, or connected component,
SHALL be qualified in prose, so that the bare word names a building block.

#### Scenario: The base of every component
- **WHEN** a user imports `BaseComponent` from `skcomplex.components.base`
- **THEN** the import succeeds, and `BaseElement`, `BaseInteraction`, `BaseNeighborhood`, `BaseSpace`,
  and `BaseSystem` are subclasses of it, and `BaseLaw` is not

#### Scenario: Other meanings of part
- **WHEN** a reader searches the library for part
- **THEN** every match is a real or imaginary part, a part of a tensor or of the rates, a site, edge, or hyperedge of
  a space, a piece of a delay, a word, a patch, or a string, a domain word of one model, or ordinary English

### Requirement: Concrete systems consume the core
The concrete systems of a field SHALL be built from the public core and from the shared package of their field in
`docs/examples/shared`, and SHALL live in the gallery scripts of that field. The core SHALL hold no concrete system.

#### Scenario: A falling particle
- **WHEN** a contributor adds a free-fall system
- **THEN** it lives in a gallery script under `docs/examples/physics/mechanics`, built from the point mass and gravity
  of `shared.physics.particles` and from the core `System`

### Requirement: Field-specific components live in their field
A component that systems of one field use SHALL live in `docs/examples/shared/<field>/<family>.py`, and a component that
several fields share as a recipe SHALL live in `docs/examples/shared/general/<concept>.py`. Moving a component out of
the core SHALL keep its behaviour and its checks, and the checks SHALL move to the gallery scripts that use it.

#### Scenario: A quantum law
- **WHEN** a reviewer looks for the Lindblad dissipator
- **THEN** it lives in `shared.physics.quantum` with the solver that lowers it, and no module of the
  core names it

### Requirement: Engine records are private
A record that only the engine reads SHALL be a private dataclass of the package that defines it, and no record SHALL
be public only because another package imports it.

#### Scenario: Subsystem record
- **WHEN** the operator compiler and the operator lowering name the subsystem of a tensor product
- **THEN** both use one private record, and `skcomplex.components.specs` no longer exists as a public package

### Requirement: Components are placed by one ordered test
A structural base, a law kind, an operator generated from one function, or a space that systems of several fields use
SHALL go to the core under a mathematical name. Any other component SHALL go to `docs/examples/shared/general/<concept>`
for several fields, to `docs/examples/shared/<field>/<family>` for one field, or to its system's gallery script for one
system. Analyses follow the same test by their users. The core SHALL never import the gallery.

#### Scenario: A law kind
- **WHEN** a contributor asks where `JumpLaw` lives
- **THEN** it lives in the core, since reactions, epidemics, and births and deaths of several fields use it

#### Scenario: A recipe of several fields
- **WHEN** a contributor adds an agent rule that systems of economics and social use
- **THEN** it goes to a concept module of `docs/examples/shared/general`, built on `Interaction` and `UpdateLaw`

#### Scenario: Source tests guard the rule
- **WHEN** the source tests run
- **THEN** no module under `src/skcomplex` imports `shared`, and every public class of
  `skcomplex.components` is a base, a law kind, a generated interaction, or a space used by systems of several
  fields

#### Scenario: One text of the rule
- **WHEN** a reviewer reads `openspec/constitution.md`, `CONTRIBUTING.md`, and the extension page of the user guide
- **THEN** each states the same ordered test as this requirement

### Requirement: The bases of component families
`skcomplex.components.base` SHALL define `BaseComponent`, the base of every component, and SHALL import only the
root modules of `skcomplex`. The base of each family of components SHALL live in the `_base` module of its
package: `BaseElement` in `elements`, `BaseInteraction` in `interactions`, `BaseNeighborhood` and `BaseSpace` in
`spaces`, and `BaseSystem` in `systems`.

#### Scenario: The bases of components
- **WHEN** a user imports `BaseComponent` from `skcomplex.components.base`, and `BaseElement`,
  `BaseInteraction`, `BaseLaw`, `BaseSpace`, and `BaseSystem` from their packages
- **THEN** every import succeeds, and every base but `BaseComponent` and `BaseLaw` is a subclass of `BaseComponent`

### Requirement: Other bases live in the package of their concept
The base of any concept other than a family of components SHALL live in that concept's package, such as `BaseLaw`, the
base of every law, in `laws`.

#### Scenario: Other bases
- **WHEN** a user imports `BaseSolver` from `skcomplex.engine.solvers` and `BaseBackend` from
  `skcomplex.engine.backends`
- **THEN** every import succeeds, and neither is a subclass of `BaseComponent`

### Requirement: The engine holds no dead code
No private class, function, or method of `skcomplex.engine` SHALL be without a caller in the sources, and a private
helper with a single plain call in the same module SHALL be folded into that caller, unless the fold would break a
rule on function size or nesting, change the control flow, or hide a named step of a long caller.

#### Scenario: Dead code search
- **WHEN** a reviewer runs the dead code search over `src/skcomplex/engine` and checks each finding with a caller
  search
- **THEN** no private engine name is unused

#### Scenario: A single-caller helper
- **WHEN** a private engine helper has exactly one plain call in its module, and folding it in keeps that caller within
  the size rules, its control flow, and its named steps
- **THEN** the helper does not exist and its body lives in the caller

#### Scenario: A private docstring
- **WHEN** a reviewer reads the docstring of a private engine function that is not an abstract hook or its override
- **THEN** it holds the summary line alone

### Requirement: Engine code that serves one field lives outside the engine
Engine code that serves one field or one system SHALL live in that field's package of `docs/examples/shared` or in the
system's gallery script, as the placement rule says, and the engine SHALL keep only code that is cross-domain in
principle.

#### Scenario: A lowering of one field
- **WHEN** a reviewer finds an engine module that only systems of one field reach
- **THEN** it lives in `docs/examples/shared/<field>/<family>.py`, the gallery scripts that use it check it, and no
  engine module names it

### Requirement: Shrinking the engine keeps behaviour and the public API
A change that removes, merges, or moves engine code SHALL leave every public name and every observable result
unchanged, and the existing tests SHALL pass with no change except the removal of tests of removed private code. A
package move, split, or new package SHALL need the user's approval first.

#### Scenario: The tests after shrinking
- **WHEN** the engine tests, the gallery run, and the engine docstring examples run after the engine is shrunk
- **THEN** every test passes, and the only tests removed are tests of private code that no longer exists

#### Scenario: Public names unchanged
- **WHEN** a reviewer compares the `__all__` of every engine package before and after
- **THEN** the lists are the same

#### Scenario: Size recorded
- **WHEN** the change is complete
- **THEN** it records the modules and lines of each engine package before and after

## REMOVED Requirements

### Requirement: The core never depends on systems
**Reason**: `skcomplex.systems` no longer names the package of ready-made systems. It holds `BaseSystem` and
`System`, which the rest of the library imports.
**Migration**: The ready-made systems are gallery scripts, and the rule that the library never imports the gallery
lives in "Components are placed by one ordered test".

### Requirement: Systems use only the public core
**Reason**: The package of ready-made systems is removed.
**Migration**: Each gallery script uses only public names of `skcomplex`, as the `model-gallery` capability states.

### Requirement: System packages are self-contained
**Reason**: The subfield packages of ready-made systems are removed, and with them their import contracts.
**Migration**: Each system is a gallery script that defines it inline, and its shared code lives in
`docs/examples/shared`.

### Requirement: The package holds two subpackages
**Reason**: The `core` level and the package of ready-made systems are removed, so `skcomplex.engine` and
`skcomplex.errors` are now the paths of the library.
**Migration**: See "The package holds the library alone". Replace `skcomplex.core.<name>` with `skcomplex.<name>`.
