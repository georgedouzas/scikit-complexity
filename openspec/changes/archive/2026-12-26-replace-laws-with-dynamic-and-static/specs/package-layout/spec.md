## MODIFIED Requirements

### Requirement: Classes are named after their base
Every class whose ancestry reaches a base, or the concrete roots `Problem`, `Solver`, `System`, and `Schedule`, SHALL
end with that concept's name, such as `Element`, `Interaction`, `Space`, `Time`, `Law`, `Domain`, `Problem`,
`Solver`, or `Backend`, in the library, its gallery, its tests, its documents, and the names given to `define`.

#### Scenario: Framework names
- **WHEN** a user imports `DynamicLaw` from `skcomplex.components.laws`, `Element` from
  `skcomplex.components.elements`, and `RK4Solver` from `skcomplex.engine.solvers`
- **THEN** every import succeeds

#### Scenario: System names
- **WHEN** every class that the gallery scripts and `docs/examples/shared` define or create with `define` is listed
  after running them
- **THEN** each class's name ends with the concept of the base it derives from, and none ends with `Component`

### Requirement: Every engine class follows the common API
Every class of the engine SHALL derive from exactly one base of its package, SHALL store only its settings in
`__init__`, SHALL validate them in `prepare`, SHALL take the one object it serves in `prepare(target)` and set the
attributes that end in `_`, and SHALL take the one input it acts on in `run(inputs)`. A base SHALL take no argument in
its main public methods that its peers do not take, and a variation between subclasses SHALL be a setting.

#### Scenario: Compiling a system
- **WHEN** a user builds the system compiler, checks it, prepares it on a system, and runs it
- **THEN** `prepare` sets `report_` with the issues of the system, and `run` returns the compiled problem or raises the
  report's errors

#### Scenario: A user kernel
- **WHEN** a developer subclasses the kernel base for a new form of the terms of the two laws, with the pass that
  builds it and a solver that runs it
- **THEN** the kernel is prepared on the problem and run on the state like every built-in kernel

### Requirement: The engine names no realization of a system package
The engine SHALL NOT list a compiler, a form, or a law kind other than those of its own packages. A form, its laws,
its compiler, and its solver that serve the systems of one field SHALL live in `docs/examples/shared`.

#### Scenario: No realization in the engine
- **WHEN** a test searches the public names of `skcomplex.components`, `skcomplex.engine`, `skcomplex.systems`, and
  `skcomplex.types` for `KochCurveSystem`, `CantorInteraction`, `SierpinskiInteraction`, and `grigorchuk_group`
- **THEN** it finds none

#### Scenario: Rewriting in the core and the engine
- **WHEN** a gallery script imports `WordElement`, `PatchElement`, and `RewritingSolver` from
  `shared.general.rewriting`, and writes its rewriting rules as `DynamicLaw`s whose `update` is the rewrite function
- **THEN** every import succeeds, the module imports no field package of `shared`, and the public names of
  `skcomplex.engine.compile` hold no compiler of a form of the library

### Requirement: Components are placed by one ordered test
A structural base, a law kind, an operator generated from one function, or a space that systems of several fields use
SHALL go to the core under a mathematical name. Any other component SHALL go to `docs/examples/shared/general/<concept>`
for several fields, to `docs/examples/shared/<field>/<family>` for one field, or to its system's gallery script for one
system. Analyses follow the same test by their users. The core SHALL never import the gallery.

#### Scenario: A law kind
- **WHEN** a contributor asks where `DynamicLaw`, whose `jumps` hold the jumps of a system, lives
- **THEN** it lives in the core, since reactions, epidemics, and births and deaths of several fields use it

#### Scenario: A recipe of several fields
- **WHEN** a contributor adds an agent rule that systems of economics and social use
- **THEN** it goes to a concept module of `docs/examples/shared/general`, built on `Interaction` and `DynamicLaw`

#### Scenario: Source tests guard the rule
- **WHEN** the source tests run
- **THEN** no module under `src/skcomplex` imports `shared`, and every public class of
  `skcomplex.components` is a base, a law kind, a generated interaction, or a space used by systems of several
  fields

#### Scenario: One text of the rule
- **WHEN** a reviewer reads `openspec/constitution.md`, `CONTRIBUTING.md`, and the extension page of the user guide
- **THEN** each states the same ordered test as this requirement
