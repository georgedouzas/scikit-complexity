## Context

`BaseComponent` is the root of elements, interactions, spaces, and systems. `BaseElement` and `BaseInteraction` derive
from it, and `BaseSystem` derives from it with `prepare(data)` and `simulate(horizon, data)`. `System(BaseSystem)` is
the generic composite of `elements`, `interactions`, and `systems`. The kind of a value of a plain element is decided
during compiling: `Layout` makes every value a law changes a state, and marks a constant that a law changes as an
adaptive state. Laws read a namespace `s` that the census builds from the roles of an interaction, its constants, the
time, and the positions of the cell it runs over, and the census then resolves each name to a path such as `ball.x`.
Bindings are spread over `roles`, `among`, `along`, `along_params`, and `within` of `Interaction`, and the placement of
a group over `on` and `n_members` of `Element`.

## Goals / Non-Goals

**Goals:** one constructor for every component, laws that say what they act on, a kind of value that the user declares,
and one place for where a component lives and runs, its `space`. Every model that the library expresses today stays
expressible, and a new kind of model needs a new helper or a new position name, never a new mechanism.

**Non-Goals:** new solvers, or a change of the trajectory format beyond the reserved name `n_members`. Spaces, laws, and
neighbourhoods stay components, not systems.

## Decisions

### One class with three named uses

`BaseSystem` takes `label, *, states, constants, laws, components, space` and the arguments of a run, and each defaults
to `None`, read as empty. `Element`, `Interaction`, and `System` derive from it and add no argument. Each overrides
`_check` to reject components of another kind, with an error that names the component, its kind, and the named use
that holds it.
The ready-made system classes keep `_build_system`, which returns the components.

A named use rather than one class with a `kind` argument keeps the words of the user guide, the default drawings, and
`isinstance` checks, and the checks stay in one method per use.

### Laws have no restriction by named use

An element and an interaction hold laws that read and change any value in reach. A rule on laws would forbid models
that need it: a plant that grows with the light of the weather, a thermostat that reads the room, or a voter that reads
its neighbours. The named uses differ instead by what they are, below.

### Components compose by kind

An element holds elements and an interaction holds interactions, so a composite keeps its kind, as in the composite
pattern: a molecule is an element wherever an element is expected, and a force field is an interaction. A system holds
both kinds. A path reaches inside a composite through its labels, such as `water.h1.x`, and a law inside a composite
resolves a short path there first. Groups whose members are composites, such as 1000 molecules of 3 atoms each, are
left to a later change, since each member then holds a tree of values.

### An interaction belongs to its participants

The participants of an interaction are the components its laws name outside itself, read from the paths at `prepare`
and listed as `participants_`, so the binding is never declared twice. An interaction exists through its participants,
as an edge exists through its nodes. When a run removes a participant, the interactions that belong to it end in the
same step, and an instance per cell ends with a member at its ends, as an edge does today when its node is removed. An
element never ends because another component is gone. The model then forms a hypergraph whose nodes are the elements
and whose hyperedges are the interactions, which the viewer, `get_requirements()`, and the component finder read. An
interaction with no participants, such as a field with no test masses, never ends.

### Interactions hold states of their own

The strength of a synapse, the memory of a contact, or the caution of a population belong to an interaction. On a view
of cells each state has one value per cell. An element on cells stays the way to hold a value that outlives the
interactions that read it.

### Laws name values by path

`Value(path, *, order=0, lag=0, member=None, offset=0, at=None)` is the one way a law names a value. The path is
`<component>.<value>` with nested systems as more segments, `<value>` alone for the component that holds the law, or
`time`. `order` gives a derivative in time, `lag` a past step, `member` one member of a group, `offset` the member at
an offset along a chain or a lattice, and `at` a position in the cell a law runs over. The positions are those the
namespace has today: `'source'` and `'target'` for the ends of an edge, `'first'` and `'second'` for a pair,
`'created'` for the member a jump creates, and `'other'` for the partner of a pair rule. `Value(...).shape` gives the
shape of a tensor value.

A `Value` produces the same symbolic expression that `s.<role>.<value>` produces today, so `mean`, `where`,
`laplacian`, `reduction`, `draw`, `neighbors`, `edge`, `degree`, the operators, the agent rules, and the functions of
whole arrays read it unchanged. A path resolves among the components of the innermost system that holds the law, then
outwards, so a nested system reads its own components by short paths.

### Roles become constructor arguments

`roles` and `s` are removed. A class that reuses its laws takes labels as constructor arguments annotated `Role`, so
`set_params(gravity__body='stone')`, grid searches, and the component finder work on them, and `get_requirements()`
still names the values each such argument reads. A variadic role is an argument that holds a sequence of labels. A
one-off component writes its paths directly, and a plain function that returns laws reuses them without a class.

### States and constants are declared

A one-off component declares them with `states=` and `constants=`, and a subclass with annotations as today. A state
that no law changes keeps its start value through the run, so a lone element simulates. A law that changes a constant
raises `ParamError` at `prepare`, with a fix that moves the value into `states`. The adaptive flag of the layout is
removed, and the control inputs that a feedback law updates are states, as the control page already says.

### The number of members is a value

`n_members` is a reserved value name. A user gives it in `constants` for a fixed group and in `states` for a group that
laws grow or shrink. When it is absent, the length of the per-member lists gives it, and lists of different lengths
raise an error that names them. The trajectory reads it as `<label>.n_members`, which replaces `<label>.count`, since
`count` is a common name of a user value.

### Where a component lives is a view of its space

A space gains `get_cells(kind, **params)`, which returns a view that holds the space it comes from, the kind of cells,
and their params. The kinds are `'sites'`, `'edges'`, `'hyperedges'`, a layer name, `'neighborhoods'`, and
`'partition'`. A `Neighborhood` is a view of the neighbourhoods. An element whose `space` is a view holds one member per
cell, which replaces `on`. An interaction whose `space` is a view runs its laws once per cell, which replaces `along`,
`along_params`, `within`, and `among`, since the group whose members sit at the ends of a cell is the one its paths
name. The partition view draws its groups again at every step. A component with no `space` uses the space of the
system that holds it.

### Constants per member

A constant with one value per member of a group is `PerMember('target', value)` in `constants`, the marker that
subclasses write in `Annotated`, since the shape of an array cannot tell a vector constant from one per member.

### Migration

A script under `openspec/scripts` rewrites the gallery. It prepares each system with the code before the change, reads
the paths the census resolves for every law, `states_`, and `constants_`, and rewrites each law into `Value` paths,
each `Element(values=...)` into `states=` and `constants=`, each binding into a `space` view, and each composite into
`components=`. It reports every law it cannot express, and the change is done only when that report is empty.

## Risks / Trade-offs

- A one-off interaction can no longer be rebound with `set_params`, since its paths name the elements. Reuse goes
  through a class with a `Role` argument, a function that returns laws, or a nested system.
- With no rule on laws, an element and an interaction can express the same coupling. The choice says what a component
  is, and it decides its lifetime: an interaction ends with its participants, and an element does not.
- Ending with a participant matters only in runs that remove components, so for most models the two named uses behave
  alike, and the difference is in the structure the viewer and the finder show.
- The arguments of a run appear on every component. A nested component that sets its own solver runs in its own
  partition, as co-simulation does today, and otherwise the outer system decides.
- The positions of a cell come from the namespace of today. A gallery law that reads a position with another name is
  reported by the migration script and adds a name before the change is done.
- The change touches every example. The migration script and the gallery runs of CI keep the rewrite checked.

## Open Questions

None.
