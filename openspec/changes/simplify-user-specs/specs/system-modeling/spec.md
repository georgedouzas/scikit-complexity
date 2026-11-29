## MODIFIED Requirements

### Requirement: Noise processes are not elements
A Wiener process SHALL be the tuple `(label, dimension, covariance)`, which is no component, and an interaction
SHALL bind it through a role that takes noise processes, an argument annotated `WienerProcess` or a role
declared with `role(noise=True)`, where interactions that bind one label share the processes.

#### Scenario: Correlated noise
- **WHEN** an interaction binds a Wiener process `('market', 2, C)` with covariance `C` and two noise laws draw
  its processes
- **THEN** the increments over a step `h` have the covariance `h C`, and the process is a tuple, not a
  `BaseComponent`

### Requirement: The core names mathematics and holds no realization
Every public name and module of `skcomplex.core.components` SHALL be a mathematical, modelling, or engineering term,
and no core name or argument SHALL name a quantity of a field. The core SHALL hold each primitive in its general form,
one class per mathematical operation. Every specific realization and every recipe SHALL live in `skcomplex.systems`,
and the core SHALL import nothing from `skcomplex.systems`.

#### Scenario: Forbidden field terms
- **WHEN** the test suite checks the public names and modules of `skcomplex.core.components` against the reviewed list
  of field terms
- **THEN** none of them contains a field term

#### Scenario: No import of systems
- **WHEN** the import graph of `skcomplex.core.components` is computed
- **THEN** it contains no module of `skcomplex.systems`

#### Scenario: Recipes outside the core
- **WHEN** a user builds a `ChoiceInteraction` with the `'fermi'` rule and a `MatchingInteraction` with
  `rule='stable'`
- **THEN** both come from `skcomplex.systems.general`, built on the core `RuleLaw`, `UpdateLaw`, and `MatchLaw`, and no
  field defines either again

### Requirement: Elements are drawn as their class and values say
An element class SHALL give its default drawing in its class attribute `visual`, whose numeric options MAY be
expressions of the element's parameters. A group SHALL be drawn as its prepared member, or as its space when the space
cannot show that drawing. A visualisation observer SHALL draw chosen elements otherwise by path.

#### Scenario: A radius from a parameter
- **WHEN** a group of cells whose class is drawn with `{'radius': 'R_0 / 2'}` is prepared with `R_0 = 2.0`
- **THEN** the cells are drawn as points of radius 1.0

#### Scenario: A drawing the space cannot show
- **WHEN** a group whose class is drawn as an image lives on the nodes of a graph
- **THEN** it is drawn as the sites of the graph

#### Scenario: A drawing chosen at the run
- **WHEN** a user simulates with `RerunObserver(visuals={'oscillators': ('sites', {'states': ['theta']})})`
- **THEN** the oscillators are drawn as sites, whatever their class says
