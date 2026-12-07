## Context

`stability` builds `_Dynamics` through `_Dynamics._get_dynamics_of`, whose `_expand_groups` writes the equation of
every group member out with `_Expansion` of `src/skcomplex/core/analysis/_groups.py`. For a member, the substitution
covers the entries in `own`, the states and parameters whose owner path is that of the state entry, such as
`species.x`. A parameter of an interaction bound to the group, such as `growth.b` with `members == 2`, has the owner
`growth`, so it is left out of `own`. Its generic symbol `b_growth` stays in every member's equation, and the value
table `current` of `_get_dynamics_of` gives it `values[entry.start]`, the first member's value. The reduction over the
interaction matrix `glv.a` is already written out per member, which is why the reported part of the issue is fixed.

## Goals / Non-Goals

**Goals:**
- Every per-member parameter that a member's equation reads takes that member's value.
- No change for parameters of one value, or for per-member parameters of the group's own element.

**Non-Goals:**
- Neighbour sums over a graph, the `_neighbours_<n>` placeholders, which `fix-stability-neighbour-sums` (#134)
  expands.
- Groups above `MEMBER_LIMIT`.

## Decisions

- **Select the member entries by group, not by owner path.** `own` holds every state and parameter entry whose
  `members` belong to the group of the state entry being expanded: the entries of the group's element and the
  per-member parameters of the interactions whose role binds that group. The compiled problem records which group a
  member entry belongs to through the interaction's binding, read with `binding_of` and `bound_labels` as
  `_bound_interactions` does. Matching on `entry.members == entry.rows` alone was rejected, since two groups of the
  same size would then read each other's parameters.
- **Drop the generic symbol from `current`.** A per-member parameter's generic symbol does not appear once its members
  are expanded, so `_get_dynamics_of` leaves it out of the parameter values, and the member symbols take their values
  from `_Expansion.values_`, as element parameters do. A leftover generic symbol of a per-member entry is then an
  error of the expansion, raised as `AnalysisError`, instead of a silent first-member value.

## Risks / Trade-offs

- [The symbolic fixed points name one symbol per member, `b_growth__0`, `b_growth__1`, so a printed result changes
  from `b_growth` to member symbols] → this is the correct form, and the docs and tests that print fixed points of
  groups are updated with it.
- [Sage solves slower with more parameter symbols] → groups stay under `MEMBER_LIMIT`, and `parameters` substitutes
  the values before solving.
