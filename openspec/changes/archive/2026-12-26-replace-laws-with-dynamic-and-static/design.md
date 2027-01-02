## Context

See proposal.md for the motivation. Paths below are those after `reduce-library-to-core`, which removes
the level `core` from every import path. Counts were taken on 2026-12-20.

- The seven public laws are frozen dataclasses on `BaseLaw` in `components/laws`, each with positional fields and tags
  `(kind, form, time)`. `UpdateLaw` has 18 fields, `ObjectiveLaw` 8, `NoiseLaw` 7, `JumpLaw` 7, `EventLaw` 5,
  `ConstraintLaw` 4, and `RateLaw` 3.
- The compiler already rewrites public laws into 14 private ones before it picks a form, all in
  `engine/compile/_laws.py` unless noted: `_OrderedRateLaw`, `_OrderedNoiseLaw`, `_FlowTermLaw`, `_RuleLaw` (agent
  rules), `LocalRuleLaw` (cellular automata), `_SampleLaw` (Metropolis sweeps), `_LinearProgramLaw`, `_BoundaryLaw`,
  `_AlgebraicLaw`, `_RenewalLaw`, `_BilinearLaw`, `_FluxLaw`, `_ArrayUpdateLaw`, and `_RelaxationLaw`.
- `engine/compile/_forms.py` maps sets of law classes to a `FormKind`, and `KernelsPass._get_kind_of` collapses a
  private class to the public class that decides the form. `PlanPass` rejects a class it does not know with
  `UnregisteredLawError`. Solvers declare the law forms they run in their `SolverTags`.
- Networks: a `NetworkSpace` holds nodes and edges as members of variable groups with an active mask and a capacity. An
  interaction with `along='edges'` already runs its laws once per edge and reads and changes the states of the edge. A
  full group raises `CapacityError`, and the run rolls back, recompiles with the capacity doubled, and continues
  (`engine/runtime/_simulations.py:385-445`). Topology changes come from `request` on an update or a jump, 11
  `TopologyKind`s, applied by `TopologyKernel` between steps, with 15 `request_params`.
- Optimal control: `OptimalControlSolver` (`engine/solvers/_optimal_control.py`) runs `ObjectiveLaw(value,
  controls=[...], terminal=...)` by collocation or by Pontryagin's principle, in continuous time.
- The noise settings are read by `NoisePass` (`convention`, `process`), `ConservedNoisePass` (`conserved`), and the
  fractional noise check (`hurst`). Shared Wiener processes are roles of an interaction typed `WienerProcess`, which
  laws read as `s.process.dW[k]`.
- The helper `step` of `components/laws/utils` is a signal, so a law field named `step` would clash with it.
- The calls of the seven classes: 36 in library code, 52 in library docstrings, 1069 in `tests`, 366 in the user guide,
  5 in the README, and 1323 in the systems, which `reduce-library-to-core` moves into the gallery.

## Goals / Non-Goals

**Goals:**

- Two public laws whose fields name the terms of a model, a closed set that no system extends.
- Every model of today expressible with them, including networks that change, optimal control, and games.
- The engine's forms, solvers, and private laws unchanged where they already work.

**Non-Goals:**

- New solvers. `add-control-and-equilibrium-solvers` adds the game solvers and moves optimal control onto run objectives
  in discrete time and under noise.
- Compatibility aliases for the seven classes.
- A public way for users to add law kinds. New mathematics enters as helpers in law expressions and as solvers.

## Decisions

### Two laws, written as scikit-learn estimators

Both laws are plain classes on the private `BaseLaw`, which derives from scikit-learn's `BaseEstimator` and stops being
re-exported. Each has an explicit constructor `__init__(self, *, ...)` that only stores every argument unmodified
under its own name, as the constructor of a scikit-learn estimator does, so `DynamicLaw(s.x, -s.g)` raises
`TypeError`, and `get_params`, `set_params`, `clone`, and the scikit-learn representation work on a law. A law has
no `prepare` and no `run`, and it is no component, so it holds no label of a component. Its
fields are checked in `_check` of the law, which the interaction that states the law calls when it is prepared, as
scikit-learn checks parameters in `fit` and never in the constructor.

Frozen dataclasses were rejected. Scikit-learn does not use them for what a user builds, and a user who tunes a model
expects `set_params` and `clone` on every object they write. A law no longer compares equal by its fields. The engine
keeps the value semantics it needs inside the compiler, where each law is lowered into frozen private
terms.

```python
DynamicLaw(
    *, target=None, rate=None, noise=None, noise_params=None, update=None, increment=None, update_params=None,
    jumps=None, events=None, label='',
) StaticLaw(*, constraint=None, objective=None, over=None, active=None, objective_params=None, label='')
```

| Field | Holds | Replaces |
| --- | --- | --- |
| `target` | a symbol, a derivative such as `s.x.diff(s.t, 2)`, a column of symbols, a flow mapping such as `{s.a: -1, s.b: +1}`, or a role of a group whose members run a rule | the targets of `RateLaw`, `NoiseLaw`, `UpdateLaw` |
| `rate` | the rate of change of `target`, a symbolic expression, a `Call`, or a function `f(t, values)` | `RateLaw.value` |
| `noise` | the size of a random kick added to the change of `target` | `NoiseLaw.value` |
| `noise_params` | `convention`, `process`, `conserved`, `hurst` | the same fields of `NoiseLaw` |
| `update` | the next value of `target` after one step of discrete time | `UpdateLaw.value` |
| `increment` | the change added to `target` at each step, which adds to the changes of other laws | `UpdateLaw(increment=True)` |
| `update_params` | `source`, `neighborhood`, `reads`, `rule`, `rule_params`, `arrays`, `score`, `stochastic`, `activity`, `order` | the same fields of `UpdateLaw`, and `order` of its `schedule_params` |
| `jumps` | a dict keyed by the name of each jump, each a dict of `frequency` (continuous time), `probability` (discrete time), or `waiting`, with `change` and `reset` | `JumpLaw` |
| `events` | a dict keyed by the name of each event, each a dict of `when`, `reset`, `direction`, `stop` | `EventLaw` |
| `constraint` | an expression equal to zero, or a Sage relation `lhs == rhs`, `lhs <= rhs`, `lhs >= rhs` | `ConstraintLaw` |
| `objective` | a scalar expression, or a sequence minimised in order, possibly with `integral` and `final` | `ObjectiveLaw.value`, `terminal` |
| `over` | the values a constraint decides or an objective is minimised or sampled over | `ConstraintLaw.target`, `ObjectiveLaw.targets`, `controls` |
| `active` | a condition under which a linear objective holds | `ObjectiveLaw.active` |
| `objective_params` | `infeasible`, `duals` | the same fields of `ObjectiveLaw` |

`noise_params` and `update_params` follow the Project Profile's rule that the settings of a variant go in a dict
named after it, as scikit-learn pairs `metric` with `metric_params`. `jumps` and `events` follow its rule that a group
of values is a dict keyed by name, and the name is the label a trajectory records a firing under. `update` replaces the
name `step`, which clashes with the signal helper.

The checks a law's owner runs: `rate` and `noise` need a continuous `target`, `update` and `increment` exclude each
other and exclude `rate` and `noise`, `probability` needs discrete time and `frequency` continuous time, `waiting`
excludes `frequency`, `probability`, and `change`, a `StaticLaw` holds `constraint` or `objective` and not both, and
`active` needs a linear objective. Each error names the law's label, the field, and the fix.

### The seven classes become private terms

Each law lowers itself into one internal term per field it uses through its hook `_get_terms`: `RateTerm`,
`NoiseTerm`, `UpdateTerm`, `JumpTerm`, `EventTerm`, `ConstraintTerm`, and `ObjectiveTerm`, on the base `BaseTerm`.
They live in the module `skcomplex.components.laws.terms`, which the package `laws` does not export and the API
reference does not list. Underscore names were rejected, since the engine reads the terms and must not import private
names of the components. Messages name a term by its law and field, such as `DynamicLaw rate`. The `_law_classes`
declarations of the gallery are dropped, since a script can no longer name a term, so an unprepared interaction has
unknown law tags and a prepared system learns them from its laws. A jump with a `frequency` or a `waiting` time becomes a jump term, and a jump with a `probability` becomes
increments of its `change` times one Bernoulli draw named after the jump, as a random update runs today. These are
today's seven classes, renamed and stripped of the fields that left, and they stay frozen dataclasses, since
only the library builds and reads them. The interaction lowers the laws it states before it hands them to the census,
in `_get_stated_terms`, so every reader of `laws_` sees terms. A first pass of the compiler was rejected: the
components never import the engine, and the census already rewrites the laws of an interaction into its states while
it reads them, so a pass would come too late. Every later pass, the 14 private laws, the forms
table, `_get_kind_of`, and the `law_forms` of the solvers read terms as they read classes today. A rewrite of the
compiler around fields was rejected: the private laws and the forms already encode the mathematics, and only the public
surface was wrong.

### Settings of the run move to the solvers

`schedule` and `phase` say in which order members and laws update. They become the solver parameter `schedules` of
`IterationSolver` and `LatticeSolver`, a dict keyed by the law's label, such as `schedules={'move': 'sequential'}`,
and the key `laws` of each phase in the `phases` that `IterationSolver` and `MesaSolver` already take, the labels of
the laws that run in it, such as `phases={'count': {'laws': ['payoff']}}`. `MesaSolver` orders its agents by its own
`activation`, so it takes no `schedules`. A law without a label takes the defaults, and a label a solver names but no
law has is a validation issue `law-unknown`. The compiler passes the settings by label to the interaction, which sets
them on the terms of its laws when it lowers them, so the passes read them where they read them today.

Three settings are expressions or choices of the model, not of the run, and stay on the law. `activity`, which marks
the active members of an update, and `order`, whose values order the members of a `'sequential'` schedule, are
expressions of the law's own values, which a solver built before the system cannot write. They become keys of
`update_params`. `infeasible`, what a run does when the constraints of a linear program cannot all hold, and `duals`,
whether it records their dual values, describe the program, and six solvers run linear programs. They become the keys
of `objective_params` of a `StaticLaw`, the params dict of its objective.

### Structure as state

- **Counts.** Every member of a variable group, a node or an edge, holds a count, 1 while it exists. A law reads the
  count of an edge as `edge(a, b)`, which is 0 for a pair with no edge and the multiplicity in a multigraph, and of a
  hyperedge as `hyperedge(a, b, c)`. A jump or an update that brings a count to 0 removes the member and the edges that
  end on it. A law names the count of a node as `node(a)`, and changes a count by naming it in a `change`, such as
  `{node(s.target): -1}`. `node`, `edge`, and `hyperedge` are helpers of `components/laws/utils`, beside `neighbors`,
  `where`, and `draw`, and not methods of the namespace, since an interaction along edges already reads the values of
  its edge as `s.edge` and `s.hyperedge`, and a method would have to survive every copy of the namespace. The ends of a
  pair read `degree` on a changing network as on a static one, the live count of their edges, and a total is the
  reduction `reduction(s.j.degree)`, so no name such as `total_degree` is added.
- **Pairs.** An interaction with `along='pairs'`, a new kind of `along`, runs its jumps once for every node `s.i` of the
  group `among` names. A jump that adds `m` to `edge(s.i, s.j)` joins `s.i` to `m` nodes `s.j`, drawn among the nodes
  not yet joined to it by the jump's key `weight`, an expression of `s.j` and `s.i`, so the frequency is the rate at
  which `s.i` adds edges and the weight says where they go. `s.j` holds a symbol for every value of the group and
  `s.j.degree`, which the engine evaluates for every candidate. An interaction along pairs holds only jumps that change
  the network: a law that changes values over all pairs is a `reduction`, and one over the edges runs `along='edges'`,
  so no scope of `n²` pairs is ever built.
- **Creation.** A role named `created` binds no member, so an interaction whose only role it is runs once a step, and
  its jumps create one member of the group it names at each firing. `reset` sets the start values of `s.created`,
  `{edge(s.created, s.j): m}` joins it to `m` nodes drawn by `weight`, which may read `s.created`, and
  `{node(s.created): 1}` creates it without edges. Preferential attachment is one jump: `{'probability': 1, 'change':
  {edge(s.created, s.j): 2}, 'weight': s.j.degree}`. The new member exists from the firing on and joins the next draw.
  Each of these jumps lowers onto the request of today that does the same, add-edge, add-node, contract-edge, or
  duplicate-node, so the kernel that applies them stays.
- **Bulk links.** Contraction and duplication move or copy every link of a node. Two helpers write that as a change:
  `move_links(source, to)` and `copy_links(source, to, keep)`, the second with a probability of keeping each link.
- **Draws over pairs.** No pair is ever listed. A weight is evaluated for every candidate end, as the `toward` of today,
  and `paths(s.i, s.j)` as a factor weighs each candidate by its paths of length two from `s.i`, which closes triangles.
  A jump that removes its edge along edges and adds one from an end to `s.j` rewires it. A law that creates a node by a
  weight and holds a second jump adding edges from `s.created` with the weight `paths(s.created, s.j)` adds further
  edges that close triangles with the probability of the second jump, the growth of Holme and Kim. A weight that reads
  the count of an edge would draw over all pairs and is an error. The sum trees and the sorting of a frequency per pair
  that this change first planned are not needed, since the weight says where an edge goes.
- **Growth without bound.** The variable groups keep their capacity and active mask, and a full group keeps the
  rollback, recompile, and doubling of today, so growth costs amortised constant time per member. Edges are kept as an
  edge list, never as a dense matrix. A backend that cannot change sizes, such as JAX, rejects a law that changes a
  count with `backend-unsupported`, since it runs no network at all, so no issue of its own is needed.
- **The request kinds map onto jumps.** add-edge, remove-edge, rewire, close-triangle, add-hyperedge, and
  remove-hyperedge change counts of pairs or tuples, and close-triangle joins two drawn neighbours `{edge(s.j, s.k): 1}`
  with the key `otherwise` for a node without an open pair. add-node, remove-node, and replace-node create through
  `created` or remove through a count, and `{node(s.i): -1, edge(s.created, s.j): m}` replaces `s.i`. contract-edge and
  duplicate-node use `move_links` and `copy_links`, whose `parent` joins the copy to the node, and a bare `copy_links`
  gives an exact copy with no further edge. `hyperedge(s.i, s.j, size=k)` forms a hyperedge with drawn nodes, and a
  created node in a hyperedge may add edges of its own in the same change. With `edge(s.created, s.j): 1` and no
  `draw: 'each'` the new node is glued to an existing edge and joins every member, the old default of `edges: 1`, and a
  hyperedge alone draws all its members, the old `edges: 0`. `{hyperedge(s.target): -1}` removes the hyperedge a role
  binds, the old `remove-hyperedge`. `toward` becomes `weight`, which reads the
  neighbours of the drawn end through `s.j.other`, `closing` and `further` a second jump with the weight `paths`,
  `independent` the key `draw: 'each'`, and `one` the key `fire: 'one'`. The two keys are separate because one answers
  which member fires and the other how its ends are drawn, so a duplication may fire for one node and join each other
  node on its own. Under `fire: 'one'`, `candidates` draws whole pairs, which the product rule of explosive percolation
  needs. `candidates` and `score` become jump keys of the same name. `values` and `mark`
  become the `reset` of the created member and of a bound member set to 1. `direction` is the order of the members of
  `edge`, and `layer` is what the pair interaction names. The jumps lower onto the requests, so the request passes and
  the kernel stay, and `request` and `request_params` leave the public surface with the seven classes.

### Run objectives and games

- **Optimal control.** A `StaticLaw` whose objective adds up multiples of `integral(L)` and `final(Phi)` is a run
  objective. Its `over` names controls, values of elements that no dynamic law changes, whose bounds come from their
  domains as today. It lowers onto the objective term with `controls` and `terminal`, the running cost collecting the
  `integral` terms and the terminal cost the `final` terms, so the optimal control solvers run it unchanged. `integral`
  and `final` are helpers of `components/laws/utils`, the time analogues of `laplacian`. Either helper in any other
  field of a law is a validation error, a run objective under discrete time is the issue `run-objective-time`, and a
  control a dynamic law changes is the issue `run-control-changed`.
- **Games.** Two or more `StaticLaw` objectives whose `over` sets are disjoint and whose objectives read each other's
  values form a game. The compiler marks the problem `game` and lists the players by label. Objectives that do not read
  each other's values stay separate minimisations, which is the equilibrium of a game without coupling, so today's
  systems with several objectives keep their meaning. Until the solvers of `add-control-and-equilibrium-solvers` exist,
  a game is a validation issue `game-unsolved`.

### The operator laws and the gallery's own laws

Change `reduce-library-to-core` keeps the operator form whole in the library, so the library holds two more law
classes, `GeneratorLaw` and `DissipatorLaw`, which `OperatorCompiler` compiles. They become terms of `DynamicLaw` like
the seven, with no new keyword. On a target that lies in a Hilbert space, `rate` holds the Hermitian generator `H` of
`dx/dt = -i H x`, and each Lindblad term is a jump: `jumps={'decay': {'frequency': gamma, 'change': L}}`, the collapse
operator `L` at the rate `gamma`, which is how the quantum trajectory solver already draws it. `_get_terms` lowers
that `rate` to the generator and those jumps to the dissipators, and rejects `noise`, `update`, and `events` on an
operator target with the issue `operator-term`.

The shared gallery modules define two more laws on `BaseLaw` with their own compiler, `SubstitutionLaw` and
`ProductionLaw` for rewriting. With `BaseLaw` private they are rewritten as a `DynamicLaw` whose `update` is the rewrite
function. Their gallery scripts keep their checks, so the rewrite shows no loss.

## Risks / Trade-offs

- [Tests and code that compare laws by their fields] → A law compares by identity, as a scikit-learn estimator does.
  Tests compare `get_params()` of laws, and the compiler compares the frozen terms.
- [Every user model breaks] → The changelog and the user guide carry a table from each old field to its new place, and
  the error of a positional argument names the keyword.
- [Pair frequencies outside the three forms are rejected] → The issue names the forms, and the request kinds of today
  all fall in them. A model that needs another form is recorded as blocked by a change, as the Project Profile asks.
- [A pair interaction over many members is slow to prepare] → The pairs are never listed. The compiler draws from the
  classified frequency, and preparation costs the same as the edge group of today.
- [The rewrite of 2900 calls is large] → It is mechanical for five of the seven classes, and a script rewrites the plain
  cases. Only the network requests and the control objectives need a person.
- [Lindblad and rewriting through `DynamicLaw` lose the special laws] → `OperatorCompiler` already compiles the
  generator and the dissipators, so only the terms that reach it change. Rewriting runs as an update with a function,
  which the agent and lattice paths already run. The gallery checks of both show any loss.

## Migration Plan

1. Rebase the spec deltas of this change on the main specs that `reduce-library-to-core` leaves.
2. Add the two laws and their lowering into terms, with the seven classes still public, so both run side by side.
3. Move the run settings to the solvers, then structure as state and the run objectives.
4. Rewrite the library, the tests, the guide, the gallery, and the active changes, then rename the seven classes to the
private terms, which removes them from the surface.

Rollback is a revert of the merge.
