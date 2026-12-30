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
`_check` to reject components of another kind, with an error that names the component, its kind, and the named use that
holds it. The ready-made system classes keep `_build_system`, which returns the components.

A named use rather than one class with a `kind` argument keeps the words of the user guide, the default drawings, and
`isinstance` checks, and the checks stay in one method per use.

The three named uses live in `skcomplex.systems`, since they are systems, and `skcomplex.components` keeps the bases
`BaseElement` and `BaseInteraction`. The engine compiles the private `GenericElement` and `GenericInteraction` that the
named uses derive from, so the engine never imports `skcomplex.systems`. The engine prepares a component on its space or
a namespace through a private method, because `prepare` of a component compiles it as a system. Until the removed
arguments of group 5 are gone, the named uses also take the arguments they replace, so the gallery and the tests move in
steps.

An element that holds laws compiles to the element and a private interaction that runs them, and a short path in its
laws names a value of the element. The names `label`, `states`, `constants`, `laws`, `components`, and `space` are
reserved on every named use, so a subclass whose constructor takes one of them for something else renames it, such as
`index_pairs` for the index pairs of an Einstein equation.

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

A composite compiles flat. Each of its components takes the label `<composite>__<component>` in the system, and a path
through the labels, such as `water.h1.x`, reads `water__h1.x`. A law of a component reads a short path of its own first,
then one of the composite, such as `cutoff` for `force_field.cutoff`. The composite itself stays an element or an
interaction of its label, so a role bound to `water` still binds an element.

### An interaction belongs to its participants

The participants of an interaction are the components its laws name outside itself, read from the paths at `prepare`
and listed as `participants_`, so the binding is never declared twice. An interaction exists through its participants,
as an edge exists through its nodes. When a run removes a participant, the interactions that belong to it end in the
same step, and an instance per cell ends with a member at its ends, as an edge does today when its node is removed. An
element never ends because another component is gone. The model then forms a hypergraph whose nodes are the elements
and whose hyperedges are the interactions, which the viewer, `get_requirements()`, and the component finder read. An
interaction with no participants, such as a field with no test masses, never ends.

An interaction whose laws read one member of a group that can lose members, such as `nodes[12]`, holds its terms by
the activity of that member, `nodes._active` at 12, so its rates and jumps stop and its updates keep their targets
still once the member is removed. The laws an element holds never end this way, since an element outlives what it
reads.

### Interactions hold states of their own

The strength of a synapse, the memory of a contact, or the caution of a population belong to an interaction. On a view
of cells each state has one value per cell. An element on cells stays the way to hold a value that outlives the
interactions that read it.

An interaction with states compiles the way an element with laws does. An element of its label holds its states and
its constants, on its space of cells if it has one, so the trajectory names them `<interaction>.<state>`, and its laws
run in an interaction labelled `<interaction>__laws`. A short path and a path through its label read that element, at
the cell the laws run on, `edge` or `hyperedge`, when the path gives no position. The laws on the cells run among the
groups they read at the ends of a cell, never among a group that lives on the cells themselves, such as the weights of
the edges.

### Laws are functions of the system view

`laws` is always a function that takes the system view and returns the laws, and the view names every value by path with
`system.get_value(path, *, order=0, lag=0, member=None, offset=0, at=None)`. The path is `<component>.<value>` with a
component of a nested system as `<system>/<component>.<value>`, as a trajectory names it, `<value>` alone for the
component that holds the law, `<component>` alone for a component that a helper such as `edge` or `transfer` takes, or
`time`. `order` gives a derivative in time, `lag` a past step, `member` one member of a group, `offset` the member at an
offset along a chain or a lattice, and `at` a position in the cell a law runs over. The positions are those the
namespace has today: `'source'` and `'target'` for the ends of an edge, `'first'` and `'second'` for a pair, `'member'`,
`'others'`, and `'members'` for a hyperedge, a neighbourhood, or a group of a partition, and `'created'` for the member
a jump creates. A path resolves among the components of the innermost system that holds the law, then outwards, so a
nested system reads its own components by short paths.

`get_value` returns the real value of the place the law runs in, the same object that `s.<role>.<value>` gives today: a
symbol, a vector of the dimension of the space, a matrix of a tensor state, or a sequence for a group. So vector
algebra, norms, loops over members, `mean`, `where`, `laplacian`, `reduction`, `draw`, `neighbors`, `edge`, `degree`,
the operators, and any Python, NumPy, or Sage function work while the laws are built, with no shape stated twice.

The function is the only form, so there is one way to write laws. A list written ahead of time could not know the shape
of what it names, and a deferred expression would limit the operations a user may call to those the library defines.
The view of the laws is built while compiling and gives symbols, and the view that agent rules receive gives numbers
while running. Both name a value with `get_value`, so a law and a rule read the system the same way.

### Paths resolve in the compiler in two steps

The compiler builds a namespace for every place a law runs, every member, edge, pair, hyperedge, and cell, and calls the
law function there. In the first step, `prepare` calls each law function once with a view that records the paths it
reads, as the probe of validation does today, and so finds the participants. The compiler builds its private bindings
from them as it builds them from `roles` today, and the view of each place resolves a path to the value of its
namespace. The simulation and its kernels do not change.

In the second step, once the gallery runs on `get_value`, the private bindings are removed one kind of model at a time,
groups, edges, pairs, hyperedges, partitions, agents, and fields, and the compiler resolves paths itself, with the
gallery and the tests checking each kind. The public API is the same after both steps, so the second step is the
change `resolve-paths-in-the-compiler`.

### Labels are plain constructor arguments

`roles`, `s`, and the annotation `Role` are removed. A class that reuses its laws takes labels as plain constructor
arguments, such as `body: str = 'ball'`, so `set_params(gravity__body='stone')`, grid searches, and the component finder
work on them. The library finds which arguments hold labels from the paths the laws read: an argument whose value, or
one item of whose sequence, is the head of a path is a label argument, so `get_requirements()` still names the values
each one reads, and a constant per member or an agent rule names the group by its label. A variadic argument holds a
sequence of labels. A one-off component writes its paths directly, and a law function that takes the labels as
arguments, wrapped in a small function of the view, reuses them without a class.

### States and constants are declared

A one-off component declares them with `states=` and `constants=`, and a subclass with annotations as today. An
argument of a subclass with no `State` or `Constant` marker takes the kind its laws give it, a state when a law changes
it and a constant otherwise, so the ready-made classes keep their signatures. A state
that no law changes keeps its start value through the run, so a lone element simulates. A law that changes a constant
raises `ParamError` at `prepare`, with a fix that moves the value into `states`. The adaptive flag of the layout is
removed, and the control inputs that a feedback law updates are states, as the control page already says.

### The number of members is a value

`n_members` is a reserved value name. A user gives it in `constants` for a fixed group and in `states` for a group that
laws grow or shrink. When it is absent, the sites of the space give it, and a value whose length is not the number of
members raises an error that names it. A list on an element with neither stays a vector value, since the length of a
list cannot tell a position in the plane from two members. The trajectory reads it as `<label>.n_members`, which replaces `<label>.count`, since
`count` is a common name of a user value.

### Where a component lives is a view of its space

A space gains `get_cells(kind, **params)`, which returns a view that holds the space it comes from, the kind of cells,
and their params. The view is a `CellSpace`, a space itself, so a component takes it where it takes a space. The kinds
are `'sites'`, `'edges'`, `'hyperedges'`, a layer name, `'neighborhoods'`, `'partition'`, and `'pairs'`, the pairs of
nodes that a jump may join. A `Neighborhood` is a view of the neighbourhoods. An element whose `space` is a view holds
one member per cell, which replaces `on`. An interaction whose `space` is a view runs its laws once per cell, which
replaces `along`, `along_params`, `within`, and `among`, since the group whose members sit at the ends of a cell is the
one its paths name. The partition view draws its groups again at every step. A component with no `space` uses the space
of the system that holds it.

### Constants per member

A constant with one value per member of a group is `PerMember('target', value)` in `constants`, the marker that
subclasses write in `Annotated`, since the shape of an array cannot tell a vector constant from one per member.

### Migration

A script under `openspec/scripts` rewrites the gallery. It prepares each system with the code before the change, reads
the paths the census resolves for every law, `states_`, and `constants_`, and rewrites each law into a function of the
view, each `Element(values=...)` into `states=` and `constants=`, each binding into a `space` view, and each composite
into `components=`. It reports every law it cannot express, and the change is done only when that report is empty.

The pass `components` of the script turns every call of `System` with `elements=`, `interactions=`, or `systems=`
into one `components=` list, elements first, then interactions, then nested systems, innermost calls first, in code,
doctests, and Markdown blocks. A `CompositeSystem` of the engine keeps its three lists, since it is the compiled form
and no user builds it. A script that read `system.elements[0]` reads `system.components[0]`, at the place the
component has in the list, and a script that walks the elements of systems of different sizes keeps the elements by
kind, such as `[node for node in system.components if isinstance(node, Element)]`. The private methods of
`BaseSystem` take names no component uses, such as `_get_run_setting` and `_learn_history`, since an element or an
interaction is now a `BaseSystem` and its own private methods would otherwise hide them.

## Risks / Trade-offs

- A one-off interaction can no longer be rebound with `set_params`, since its paths name the elements. Reuse goes
  through a class with a label argument, a function that returns laws, or a nested system.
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
