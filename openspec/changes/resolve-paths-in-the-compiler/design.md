# Design

## Context

`unify-components-as-systems` resolved paths in two steps. In the first, `prepare` probes each law function with a view
that records the paths it reads, and the compiler builds its private bindings from them, as it built them from `roles`.
It also removed the annotation `Role`, so the library finds the arguments that hold labels from the paths the laws
read. This change is the second step.

## Goals / Non-Goals

**Goals:**

- One vocabulary inside the compiler: the labels and paths the laws read.
- The same trajectories, kernels, and results for every model before and after.

**Non-Goals:**

- Removing label arguments as roles. `get_requirements()`, `PerMember`, agent rules, and messages name them.
- Changing the simulation or its kernels.

## Decisions

### Namespaces are keyed by label

Each place a law runs gets a namespace keyed by the label of the component a path names, and by the position name of
`at=`, such as `'source'` or `'j'`, for the member a law reads there. The holder of a path head is then the label
itself, so the map from a label to a private role and back is not needed. A label argument keeps its name as an alias
of the label it holds.

### One kind of model at a time

Groups, edges, pairs, hyperedges, partitions, agents, and fields each change in their own commit, with the tests of
`engine` run after each and the gallery scripts of that kind checked in CI. A kind that fails reverts alone.

## Risks / Trade-offs

- Generated kernels name symbols after roles → the names come from the labels through the same sanitizing step, so the
  kernels keep valid identifiers.
- About 140 places in 15 compiler files read roles → the change goes kind by kind and the tests of each kind run before
  the next.
