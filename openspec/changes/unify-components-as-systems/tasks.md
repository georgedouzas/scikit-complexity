# Tasks

Each group is one commit, and the breaking commits carry changelog trailers that map every removed argument to its
replacement. After each group, the tests of the packages it touched, ruff, black, mypy, and the conventions check pass.

## 1. Laws as functions of the system view

- [x] 1.1 Add `get_value(path, *, order, lag, member, offset, at)` to the system view, call every law function with a
  view that resolves its paths in the namespace of each place, in the innermost system that holds the law and then
  outwards, accept a law function in place of a list or a function of `s`, and verify the scenarios "The falling ball",
  "Vector algebra while building laws", "Time in a law", "Helpers read values", "Nested system reads its own
  components", "Path to an unknown element", and "Member past the end"

## 2. Views of a space

- [x] 2.1 Add `get_cells(kind, **params)` to the spaces for `'sites'`, `'edges'`, `'hyperedges'`, a layer name,
  `'neighborhoods'`, and `'partition'`, make the neighbourhoods views, resolve the positions of `get_value(..., at=...)`
  in each kind of cell, and verify the scenarios "Edges outside a network", "Hyperedges need a network that has them",
  "Neighbour coupling", "Pairs within a cutoff", "Laws along a layer", and "Partition drawn each step"

## 3. One class with three named uses

- [x] 3.1 Give `BaseSystem` the constructor `label, *, states, constants, laws, components, space` and the arguments of
  a run, each empty by default, with `prepare` and `simulate` for a component with no components, and verify the
  scenarios "A lone element runs" and "A lone interaction runs"
- [x] 3.2 Make `Element`, `Interaction`, and `System` named uses of `BaseSystem` in `skcomplex.systems`, with a `_check`
  that rejects components of another kind, and their default drawings, and verify the scenarios "An interaction inside
  an element", "An element inside an interaction", and "Mixed kinds"
- [x] 3.3 Replace `elements`, `interactions`, and `systems` of `System` by `components`, keep `_build_system` of the
  ready-made classes returning the components, and verify the scenario "Generic composite" and the co-simulation tests
- [x] 3.4 Let elements and interactions hold any law and interactions hold states, and verify the scenarios "Radioactive
  decay", "An element reads its surroundings", and "Synapse strength"
- [x] 3.5 Compose elements of elements and interactions of interactions, with paths through their labels and short paths
  resolved in the composite first, and verify the scenarios "A molecule" and "A force field"
- [x] 3.6 Read the participants of each interaction from its paths into `participants_`, end an interaction with a
  removed participant and an instance per cell with a member at its ends, and verify the scenarios "Participants from
  the paths", "A contact ends with a person", "An element outlives what it reads", and "A field with no participants"

## 4. Declared states and constants

- [x] 4.1 Read the kind of every value from `states` and `constants` or the annotations in the census, make a state that
  no law changes keep its start value, and verify the scenarios "Element stores its arguments" and "Velocity as a
  derivative"
- [x] 4.2 Raise `ParamError` at `prepare` for a law that changes a constant, remove the adaptive flag of the layout and
  of the declarations, and verify the scenario "A law changes a constant"
- [x] 4.3 Make `n_members` a reserved value, a constant or a state, read from the sites of the space when it is absent,
  rename the trajectory value `<label>.count` to `<label>.n_members`, and verify the scenarios "Births and deaths" and
  "Number from the sites"

## 5. Removed arguments

- [x] 5.1 Remove `roles`, laws given as a list, and the namespace `s`, give the view that agent rules receive a
  `get_value` that reads numbers by path, keep `Role` as the annotation of constructor arguments that hold labels with
  `get_requirements()` reading the values each one names, and verify the scenario "Rebinding a class"
- [x] 5.2 Replace `on` of an element by a view in `space`, and `among`, `along`, `along_params`, and `within` of an
  interaction by a view or a `Neighborhood` in `space`, and verify the scenario "State on edges"
- [x] 5.3 Replace `per_member` by `PerMember(group, value)` entries of `constants`, so the named uses add no argument, and
  verify the scenarios "Constant per member" and "One signature"

## 6. Vocabulary of the docstrings

- [x] 6.1 Reword the docstrings and messages of `systems`, `components`, and `engine` that still say "model constants",
  "settings", or "part", and verify the doctests and the conventions check on `src`

## 7. Migration

- [ ] 7.1 Write the migration script under `openspec/scripts`, which prepares each gallery system with the code before
  the change, reads the paths the census resolves for every law, `states_`, and `constants_`, rewrites the laws and the
  constructors, and reports every law it cannot express, and verify the scenario "Migration report" once the report is
  empty
- [ ] 7.2 Rewrite the gallery scripts and the shared gallery modules with the script and by hand for the reported ones,
  and verify the fast gallery session and the touched scripts, leaving the full gallery to CI
- [x] 7.3 Rewrite the README, the user guide, the glossary, CONTRIBUTING, and the tests, explaining a state as a value
  with a trajectory, a constant as a value that keeps one value through a run, and a law as naming the values it acts
  on, and verify the markdown tests and the conventions check pass
- [ ] 7.4 Write the changelog entries under "Breaking changes", reword the other specs that say "role" or `s.target` at
  sync, reword the active changes that build components, among them `name-the-missing-value-in-role-fixes`, and post
  them again to their issues

## 8. Paths resolved by the compiler

- [ ] 8.1 Remove the private bindings that the paths lower to, one kind of model at a time, groups, edges, pairs,
  hyperedges, partitions, agents, and fields, so the compiler resolves `get_value` paths itself, and verify after each
  kind the tests of `engine` and the gallery scripts of that kind
- [ ] 8.2 Remove the private namespace form and the copy of an interaction per place, and verify the full test suite,
  the markdown tests, and the fast gallery session pass, leaving the full gallery to CI
- [x] 8.3 Remove the annotation `Role` from `skcomplex.types`, find the arguments that hold labels from the paths the
  laws read, so `get_requirements()`, the component finder, a constant per member, and agent rules name labels, rewrite
  `Role` as `str` in the tests, the user guide, the README, and the gallery, and verify the scenarios "Rebinding a class"
  and "Requirements read from the paths"
