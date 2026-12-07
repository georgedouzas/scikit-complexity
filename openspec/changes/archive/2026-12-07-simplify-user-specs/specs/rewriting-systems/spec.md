## MODIFIED Requirements

### Requirement: Turtles interpret words as geometry
The drawing keywords of `WordElement`, such as `angle` and `step`, the turtle interpretation of L-systems,
SHALL interpret a word as line
segments in two or three dimensions from declared symbol meanings: moving with or without drawing, turning by a
parameter angle, pushing and popping its state with brackets, and scaling its step per generation. A module's first
parameter SHALL override the step or the angle. A word without an `angle` SHALL not be drawn.

#### Scenario: Koch curve length
- **WHEN** the word of the Koch L-system `F → F+F--F+F` with a 60° angle and a step of `3^-n` is interpreted at
  generation `n = 4`
- **THEN** the geometry has 256 segments, its total length is `(4/3)^4` within 1e-12, and it starts at `(0, 0)` and
  ends at `(1, 0)`

#### Scenario: Branches return
- **WHEN** the word `F[+F]F` is interpreted with a 90° angle and a unit step
- **THEN** the geometry has 3 segments, and the third starts where the second segment's branch began

### Requirement: Rewriting components live in the core
`WordElement`, `PatchElement`, `ProductionLaw`, and `SubstitutionLaw` SHALL live in `skcomplex.systems.general.rewriting`.
Their specs SHALL live in the same package, and `RewritingError` in `skcomplex.core.errors`.
Field-specific components, such as `CantorInteraction`, and their system classes, such as `KochCurveSystem`, SHALL stay in `skcomplex.systems.mathematics.fractals`.

#### Scenario: A rewriting system from the core alone
- **WHEN** a user writes an L-system from a `WordElement` and a `ProductionLaw`, and runs it with `simulate` and no compiler
- **THEN** it runs without importing a field module of `skcomplex.systems`

### Requirement: Rewriting runs in the engine
The compiler and the problem of the rewriting form SHALL be private modules of `skcomplex.systems.general.rewriting`,
and `RewritingSolver` and `GeometryVisual` SHALL live in the same package.

#### Scenario: The core imports no engine
- **WHEN** the import contracts run
- **THEN** no module of `skcomplex.core.components` imports `skcomplex.core.engine`, although a spec of a word names its visual
