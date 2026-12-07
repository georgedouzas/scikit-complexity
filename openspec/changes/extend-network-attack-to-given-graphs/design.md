## Context

See proposal.md for the motivation and for what the current code offers. `NetworkAttackSystem._build_system` returns
a `System` of one `FailingElement('nodes')` on a `NetworkSpace` of a Barabási-Albert graph and one
`AttackInteraction('removal')`. The interaction states, at every step, `UpdateLaw(target.degree, neighbors(1))` and
`UpdateLaw(None, p, request='remove-node')`, where `p` is the probability `rate` or the indicator of the largest
degree, under the flag `targeted`. The constitution puts model parameters on interactions, makes a variant a string
option of its owner with its settings in a dict named after the option, and has a user function receive plain
arguments. The law utilities give `step(t, at)` and `where`, and a parameter of an interaction may be one value per
member of its target, `PerMember('target')`.

## Goals / Non-Goals

**Goals:**
- Removal on any undirected graph the user gives, with the per-step behaviour of today unchanged by default.
- A one-shot removal by a kept probability, shared, by degree, or of the top degrees, reproducible with
  `random_state`, chosen with `removal='once'` and `removal_params`.

**Non-Goals:**
- Directed graphs and in- or out-degree attacks.
- Removal of edges (bond percolation), adaptive attacks that recompute degrees between removals of one shot, or
  attacks by other centralities (`MotterLaiOverloadSystem` covers betweenness).
- Running the epidemic on the kept graph. The user passes `trajectory.get_network(1).get_graph()` to an SIS or SIR
  system that takes a graph.

## Decisions

- **`graph` on the system, read in `_build_system`.** `graph=None` keeps `nx.barabasi_albert_graph(n_nodes, edges,
  seed=random_state)`. A NetworkX graph is copied with `graph.copy()`; a two-dimensional array is read with
  `nx.from_numpy_array` after a check that it is square and symmetric. Directed graphs raise `ValidationError`. With a
  given graph, `n_nodes` and `edges` are not read, as `NetworkDiffusionSystem` ignores its defaults for a given graph.
- **Decided (user, 2026-12-07): `removal` with `removal_params`, not a value switch `keep=`.** The way nodes are removed
  is a variant, so it is the string option `removal` of the system, named after what it chooses, with the settings of
  the chosen removal in `removal_params`, as scikit-learn pairs `metric` with `metric_params` and as
  `MatchingInteraction` pairs `rule` with `rule_params`. `REMOVALS = {'gradual': {'rate': 0.01}, 'once': {}}` beside the
  system holds the defaults of every removal. `'gradual'`, the default, is the per-step removal of today and reads
  `rate`. `'once'` removes in the first step only and reads `keep`, a float, a dict `{degree: probability}`, or a
  callable of the degree, which mirrors `class_weight` of scikit-learn; `keep` has no default, and a missing `keep`
  raises a `ValidationError` naming `removal_params` and `keep`. `_check` refuses an unknown removal, a `removal_params`
  that is no dict, and a key the removal does not take, as `MatchingInteraction` checks `rule_params`, naming the
  system, `removal_params`, and the key. `strategy` keeps its two options, `'random'` and `'targeted'`, which still
  choose what is removed. The rejected alternative was `keep=None` for the per-step removal and a given `keep` for the
  one-shot removal, a value that switches the variant, which the constitution forbids.
- **Decided (user, 2026-12-07): `rate` moves into `removal_params`, a breaking change.** `rate` is read only by the
  gradual removal, so under the constitution it is a setting of that variant, not a parameter of the system.
  `NetworkAttackSystem(rate=r)` becomes `NetworkAttackSystem(removal_params={'rate': r})`, and the release note says
  so. The default `0.01` lives in `REMOVALS['gradual']`, so the default run is unchanged. Under `strategy='targeted'`
  the gradual removal reads no `rate`, as today, and a given `rate` raises a `ValidationError` naming
  `removal_params` and `strategy`, instead of being ignored silently. The test of the random failures and the gallery
  example, the two callers that pass `rate=`, move to `removal_params`.
- **Decided (user, 2026-12-07): `graph` stays a constructor parameter of the system.** It is data the system is built
  on, not a setting of a removal, so it is not part of `removal_params`.
- **Per-node kept probabilities computed at build.** `_build_system` reads the initial degree of every node of the
  graph and computes one kept probability per node in node order: `b` for a float, `keep[k]` for a dict, `keep(k)`
  for a callable called with the plain integer degree, each checked to lie in `[0, 1]`. A dict that lacks a degree of
  the graph raises `ValidationError` naming `keep` and the missing degrees, rather than silently keeping those nodes.
  Under `strategy='targeted'` only a float is accepted; the nodes are ranked by degree with ties broken by a
  permutation from `check_random_state(random_state)`, the top `round((1 - b) * n)` get probability 0 and the rest 1.
- **`AttackInteraction(strategy=..., removal=..., rate=..., keep=...)`.** The interaction holds the model parameters,
  as the constitution requires: `rate`, shared, and `keep: Annotated[npt.ArrayLike, PerMember('target'),
  RealSet.closed(0, 1)] = 1.0`, one kept probability per node or one shared value. They are declared parameters, not a
  `removal_params` dict, because declared parameters reach the laws as symbols and `PerMember` marks a declared
  parameter; the system is the owner that takes the user's `removal_params` and passes the computed values on. The
  choices are keyword-only settings of its `__init__`: `removal='gradual' | 'once'`, and `strategy='random' |
  'targeted'` in place of the flag `targeted`, so the concept has the one name `strategy` in the system and the
  interaction and is a string option, as the constitution makes a variant. Under `'gradual'` the removal law is `rate`
  or the indicator of the largest degree, as today. Under `'once'` it is `(1 - keep)` gated to the first step, by
  `1 - step(t, dt)` of the time or by a flag state that the interaction sets to 1 after the first step, whichever the
  topology kernel of `'remove-node'` reads correctly; the test that frames 1 to 3 hold the same subgraph pins the
  gate. Under `'once'` the interaction reads neither `rate` nor `strategy`, since the system has ranked the targeted
  nodes into `keep`. The degree update is unchanged, so the degrees of the kept graph are recorded.
- **Kept subgraph.** It is the network of every frame after the first, read with `trajectory.get_network(frame)`. No new
  attribute is added: the trajectory is the result, as for the per-step removal.

## Risks / Trade-offs

- [`clone` deep-copies a large empirical graph held as a parameter] → Same cost as the other systems that take
  `graph`; the docstring notes it.
- [A callable `keep` is not picklable for parallel experiments] → Documented; a dict is the picklable form.
- [`rate` leaves the signature, which breaks calls that pass it] → The release note gives the replacement
  `removal_params={'rate': r}`, the error of an unknown keyword names the parameter, and only one test and one gallery
  example of the repository pass it.
- [Gating by time depends on `dt`] → The flag-state gate does not, and is the fallback if the time gate misbehaves
  with a non-unit `dt`.

## Migration Plan

`NetworkAttackSystem(rate=r)` becomes `NetworkAttackSystem(removal_params={'rate': r})`, and
`AttackInteraction(targeted=True)` becomes `AttackInteraction(strategy='targeted')`, `targeted=False`
`strategy='random'`. The commit carries a `BREAKING CHANGE` footer that names both.
