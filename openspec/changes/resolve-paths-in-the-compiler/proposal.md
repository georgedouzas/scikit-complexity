# Proposal

## Why

Laws name the values they act on by path, such as `s.get_value('ball.x')`, and a class takes the labels of the
components it acts on as plain string arguments, since `unify-components-as-systems`. The compiler still lowers a path
that no argument holds to a private participant role, such as `nodes_12` for `nodes[12]`, and keys the namespace of
every place a law runs by role names. The private layer is a second name for what the path already names, so the
compiler carries two vocabularies for one fact.

## What Changes

- The compiler keys the namespace of every place a law runs, every member, edge, pair, hyperedge, cell, and agent, by
  the labels the paths name, and resolves `get_value` paths itself.
- The private participant roles that paths lower to are removed, one kind of model at a time, groups, edges, pairs,
  hyperedges, partitions, agents, and fields.
- The private namespace form and the copy of an interaction per place are removed.
- Label arguments stay roles with their argument names, so `get_requirements()`, `PerMember`, agent rules, and the
  messages that name an argument keep working. The public API does not change.

## Capabilities

### New Capabilities

### Modified Capabilities

- `model-compilation`: a new requirement says messages about the place a law runs name the path the law reads and
  results do not change.

## Impact

- `src/skcomplex/engine/compile`: the scopes, the census, the lowering of laws and reductions, and the lattices.
- `src/skcomplex/components/interactions`: the participants and the holders of paths.
- Tests of `engine`. The gallery checks each kind in CI.
