# Design

## Context

The audit of 2026-11-28 walked every module of `skcomplex` and listed the classes of each `__all__` whose name ends in
`Spec`. Outside `core/engine` it found 62, of which 28 in the core and 34 in `systems`, and the engine re-exports seven
more that users build or receive. The rule "variants are specs, algorithms private methods" and the constitution rule
that every dataclass is a `BaseSpec` made each variant and each group of values its own class. On 2026-11-28 the user
replaced that rule with the scikit-learn convention: variants are string options, records are plain parameters,
tuples or dicts, validation lives in the owner, results are arrays or named results, and a class exists only when it
has behaviour.

## Goals / Non-Goals

**Goals:** fewer public classes, options a user can read in one signature, and errors that name the owner.

**Non-Goals:** the internal records, done in `privatize-engine-records`. The laws, which stay values. The contract of
solvers, backends and observers, which stays public. Any change of behaviour or of results.

## Decisions

- **Treatment.** Every public spec outside the engine, and every engine value users build or receive, has the
  treatment of the table below. The counts are the calls `Name(` in `src`, docstring examples included, in `tests`
  and in `docs`. The README builds none of them. A row marked **for the user** waits for the answer of task 1.3,
  and its two options are listed under "Rows for the user".

  | Spec | Treatment | Owner that takes it over | src / tests / docs |
  |---|---|---|---|
  | `BatchMatchingSpec`, `ContinuousMatchingSpec`, `IterativeMatchingSpec`, `PartnerMatchingSpec`, `PartnerSwitchSpec`, `QueueSpec`, `RandomSearchSpec`, `StableMatchingSpec` | option `rule=`, **for the user** (flagged) | `MatchingInteraction` | 49 / 36 / 13 |
  | `TableSpec`, `TotalisticSpec`, `OuterTotalisticSpec`, `LinearRuleSpec` | option of the local rule, **for the user** (flagged) | `UpdateLaw` with `neighborhood` | 17 / 69 / 11 |
  | `TopologyRequestSpec` | **for the user** (flagged) | `UpdateLaw` and the changes of `JumpLaw` | 36 / 42 / 16 |
  | `WienerProcessSpec` | **for the user** | the interaction argument that binds the processes | 6 / 14 / 2 |
  | `DifferentialEvolutionSpec`, `ParticleSwarmSpec`, `EvolutionStrategySpec`, `CovarianceAdaptationSpec` | option `algorithm=`, whose strings already exist in `ALGORITHMS` (flagged) | `OptimizationInteraction`, `EvolutionaryOptimisersSystem` | 13 / 6 / 0 |
  | `FiniteVolumeSpec` | keywords `limiter`, `riemann`, `speed` (flagged, 13) | `LatticeSpace` | 9 / 14 / 1 |
  | `ScheduleSpec`, `PhasesScheduleSpec` | removed: no public owner takes them, since `_DiscreteTime` is private and phases reach a run through `phases=` of the solvers | `_DiscreteTime` keeps its string schedules | 4 / 9 / 0 |
  | `PhaseSpec` | dict keyed by name of dicts of the settings, `{'trade': {'repeat': 3}}` | `MesaSolver`, `IterationSolver` | 69 / 51 / 7 |
  | `AxisSpec` | list of tuples `(name, size, low, high, periodic)` | `PhaseSpace(axes=)` | 20 / 61 / 9 |
  | `LayerSpec` | dict `{label: graph}`, and `over=` of the reductions takes `AdjacencyNeighborhood(layer=)` only | `NetworkSpace(layers=)` | 7 / 12 / 3 |
  | `VisualSpec` | tuple `(kind, options)` | the class attribute `visual` of elements, `RerunObserver(visuals=)` | 197 / 22 / 6 |
  | `PartnerSpec` | keywords `candidates`, `choice`, `fallback`, `capacity`, `score` | `pairs`, the `partners` argument of interactions, `MatchingInteraction(rule='partner')` | 14 / 16 / 2 |
  | `DatasetSpec` | `data` takes the mapping of values, plus keywords `weights` and `times` (flagged, 15) | `TrainingInteraction` | 5 / 10 / 4 |
  | `ScenarioSpec` | dict keyed by name of dicts with `overrides`, `schedule` and `system` | `compare_scenarios(scenarios=)` | 10 / 10 / 5 |
  | `ClampSpec` | keywords `max_angle`, `min_norm`, `max_norm` | `ZoneCouplingInteraction` | 4 / 2 / 0 |
  | `RadiusSpec` | list of tuples `(radius, function, reduce, priority)` | `ZoneCouplingInteraction(radii=)` | 9 / 9 / 0 |
  | `RowScoreSpec` | `objective` takes the function, plus keyword `proposals` | `SequenceSamplingInteraction` | 6 / 10 / 0 |
  | `RegionScoreSpec` | keywords `contact`, `volume`, `surface`, `hits` | `RegionSamplingInteraction` | 4 / 12 / 0 |
  | `AtomMapSpec`, `FragmentSpec`, `LabelMeasurementSpec` | lists of tuples in the order of the fields, `origins` and `label` become private helpers | `labelling` | 18 / 16 / 0 |
  | `TracerSpec` | dict `{metabolite: fractions}` per experiment | `labelling(tracers=)` | 7 / 6 / 0 |
  | `ReactionSpec` | tuple `(coefficients, lower, upper, rule)` in the dict of reactions | `FluxBalanceInteraction(reactions=)` | 38 / 32 / 0 |
  | `ClauseSpec`, `CardinalitySpec` | keywords `clauses`, a list of tuples of literals, and `cardinalities`, a list of `(literals, bound, sense)` | `SatisfiabilityInteraction` | 6 / 2 / 0 |
  | `AffineSpec` | dict of its keywords in every piece, `get_matrix_at` becomes a private method of its reader | `SubstitutionLaw(pieces=)` | 10 / 14 / 9 |
  | `GeometrySpec` | keywords `angle`, `step`, `contraction`, `symbols`, `dimension`, `heading` (12, at the limit) | `WordElement` | 4 / 12 / 2 |
  | `ModuleSpec` | tuple `(name, parameters)`, `parse_word` becomes a private method of the word kernel | `WordElement`, the word structure | 5 / 16 / 5 |
  | `PrototileSpec` | dict `{name: vertices}` | `PatchElement(prototiles=)` | 8 / 7 / 7 |
  | `Tensor` | parameters `generator` and `label` | `noether` | 3 / 5 / 0 |
  | `SectorSpec` | tuple `(operator, value)` | `operator_measures(sector=)` | 2 / 3 / 1 |
  | `HilbertSpec` | **for the user** | `ModeElement`, `QubitElement`, `mode_space`, the spin systems | 6 / 7 / 0 |
  | `MatchSpec` | keyword arguments of the callback, `on_match(requester, provider, quantity, value, system)` | `MatchingInteraction(on_match=)` | 4 / 2 / 0 |
  | `LammpsFixSpec` | keyword arguments of the callback, `command(name, group, value, mass, seed)` | `LammpsSolver(fixes=)` | 3 / 0 / 0 |
  | `DrawSpec`, `MoveSpec`, `ObjectiveSpec`, `SamplerSpec`, `LinearObjectiveSpec` | private: the compiler builds them from a law or from the string options of `MetropolisSolver`, and only the engine reads them | the passes and kernels that build them | 25 / 23 / 0 |
  | `HolonomyScoreSpec` | private: `WilsonSamplingInteraction` builds it from its `group` and `hits` | `WilsonSamplingInteraction` | 3 / 2 / 0 |
  | `PricingGameSpec` | private: `OligopolyEquilibriaSystem` builds and reads it | `OligopolyEquilibriaSystem` | 3 / 0 / 0 |
  | `NetworkSnapshotSpec` | `NetworkSnapshotResult` | `Trajectory.get_network` | 5 / 1 / 1 |
  | `AgentSnapshotSpec` | `AgentSnapshotResult` | `Trajectory.get_agents`, `FrameSpec.agents` | 2 / 13 / 0 |
  | `SignatureSpec` | `SignatureResult`: users read it in `SignaturesResult.signatures` | `signatures` | 9 / 0 / 0 |
  | `RequirementSpec`, `_InteractionRequirementSpec` | one `RequirementsResult` with `time`, `space`, `sites`, `roles` and `laws` | `get_requirements()` of laws and interactions | 23 / 4 / 2 |
  | `CallSpec` | kept: a law operand that stands where an expression goes, in several fields of one law and as values of the resets of `EventLaw` | the laws | 14 / 16 / 9 |
  | `RoleSpec` | kept: it has `accepts` and annotates a role as a type does | interactions | 10 / 17 / 0 |
  | `MatrixGroupSpec`, `PowerSeriesSpec`, `TensorSpec`, `SubshiftSpec` | kept: mathematical values with methods | states, elements, analyses | 39 / 47 / 4 |
  | `StructureSpec` | kept: it has `residues` and `effective_atoms`, `read_structure` returns it and the folding systems take it | `FuzzyOilDropSystem` | 5 / 4 / 0 |
  | `EntrySpec` | kept: the public field records `LayoutSpec` and `ReferenceSpec` hold it, so custom solvers read it, and it has methods | the solver contract | 32 / 26 / 0 |
  | `FrameSpec` | kept: an observer is run with it, as a solver is run with a `StepSpec`, and it has `get_value` and `get_lattice` | the observer contract | 2 / 18 / 0 |
  | `StructureStateSpec` | kept: an external solver sets it as `snapshot_`, as `RewritingSolver` does, and no user receives it | the solver contract | 4 / 0 / 0 |

  `Observable` and the rewriting structures `WordStructureSpec` and `PatchStructureSpec`, which are not re-exported,
  keep their classes. `PartnerMatchingSpec` derives from `PartnerSpec`, so both go in one step.
- **`LammpsFixSpec` settled.** The functions of `LammpsSolver(fixes=...)` take the values as keyword arguments,
  `command(name, group, value, mass, seed)`, and take `**kwargs` for those they ignore, as the functions of local
  rules do. The functions of `pairs=` already take the plain function `value`, so both callbacks read the same way,
  and no record is left for a user to learn.
- **`_InteractionRequirementSpec` settled.** `get_requirements()` of a law and of an interaction returns one public
  frozen `RequirementsResult`, whose `roles` and `laws` are empty for a law. It replaces `RequirementSpec` too. A law
  written outside the library builds it in `_get_requirements`, as a scikit-learn estimator builds its `Tags` in
  `__sklearn_tags__`. A private class returned by a public method cannot be documented or imported, and a result
  of each kind would hold the same three fields twice.
- **Options.** The option takes the name of what it chooses, such as `rule='stable'` or `algorithm='particle-swarm'`,
  with the values in a module constant beside the owner, and the parameters of every variant are plain keywords of
  the owner. A keyword that does not apply to the chosen option raises in `_check`, as `RandomWalkSystem` does for
  `absorbing` in continuous time.
- **Tuples and dicts.** When an owner takes many records, such as the axes of a phase space or the scenarios of an
  experiment, it takes a list of tuples or a dict keyed by name, in the order of the old fields, as
  `ColumnTransformer` does. A record of many optional settings, such as a phase or a scenario, is a dict keyed by name
  whose values are dicts of the settings. A single record becomes keywords of the owner.
- **Callbacks.** A function the user passes receives plain arguments, never a record, as `LammpsSolver(pairs=...)`
  and the local rules already do.
- **Results.** A value returned to users is a frozen `*Result` dataclass, like `DefectsResult`, whose docstring
  lists its fields. scipy returns results the same way, and the analyses already do.
- **Values with behaviour keep `Spec`.** They are immutable mathematical values with methods, such as a matrix group
  or a ring of power series, so they keep deriving from `BaseSpec` and keep their names. A law operand, a value that
  stands in a field of a law where a symbol or an expression goes, such as `CallSpec`, keeps its class too, because
  one law can hold several of them and a dict of changes can be keyed by one.
- **Contract stays.** What a solver, a backend or an observer written outside the library is run with or hands back,
  and the records those hold as fields, stay public specs, whether or not they have methods.
- **Constitution.** The rule on public values and the rule "variants are specs" are rewritten to the convention, and
  the version rises by a minor step.

## Rows for the user

Each of these rows is a breaking change with two reasonable answers. Task 1.3 asks the user and records the answer
here.

- **The matching specs.** `MatchingInteraction` takes ten parameters, and the eight variants add seventeen distinct
  keywords, 27 in all. (a) `rule='stable'` with every keyword of every variant on the interaction, checked in
  `_check`. (b) `rule='stable'` with the settings of the variant in one dict, `rule_params={'tolerance': 0.01}`, as
  `NearestNeighbors(metric=..., metric_params=...)` does.
- **The rule specs.** `UpdateLaw` takes fourteen parameters, and a local rule would add `rule`, `default`, `states`
  and `field`, 18 in all. (a) `UpdateLaw(x, mapping, neighborhood=MOORE, rule='outer-totalistic', default=0)`.
  (b) Keep the four specs as law operands that stand in `value`, as `CallSpec` does, adding a public property where
  one is missing, since `TableSpec` and `LinearRuleSpec` already have one and the rule codes return a `TableSpec`
  from `get_table()`.
- **`TopologyRequestSpec`.** It has sixteen fields and no public method, and it is both the target of an `UpdateLaw`
  and a key of the changes of a `JumpLaw`, such as `JumpLaw(rate, {request: 1})`. Folding it into `UpdateLaw` would
  give 29 keywords and leave `JumpLaw` without a key. (a) Keep it as a law operand, renamed or not. (b) The target
  becomes the kind as a string, `UpdateLaw('rewire', 0.1, request={'keep': 'target'})`, and `JumpLaw` takes the
  request as a pair of the kind and the dict of its settings.
- **`WienerProcessSpec`.** One value is given to several interactions, which share the processes by its label. (a) A
  tuple `(label, dimension, covariance)`, where interactions given the same label share the processes and a second
  tuple of the same label with other settings raises in `_check`. (b) Keep it as the value a role of noise binds, as
  an element is bound by a role.
- **`HilbertSpec`.** Elements hold it, `mode_space()` returns it, and constants such as `QUBIT` share it. (a) Plain
  keywords `dimension`, `operators`, `basis` and `display` of the quantum elements, with `mode_space()` returning the
  dict to unpack into them. (b) Keep it as the vector space of the quantum family, adding the property that the
  readers compute from it.
- **The other flagged owners.** `OptimizationInteraction` reaches 15 keywords, `TrainingInteraction` 15 and
  `LatticeSpace` 13. (a) The keywords of the table. (b) A dict of the settings of the variant, `algorithm_params`,
  `data` as a dict with `values`, `weights` and `times`, and `scheme` as a dict of the finite volume settings.

## Risks / Trade-offs

- This is the largest breaking change since the core API redesign. Every example and guide page that builds a
  removed spec changes. The release notes list each old spec and its replacement.
- Many keywords on one owner can make a signature long. Where an owner would take more than about a dozen
  keywords, the audit flags it, and the owner may keep a spec for that group if the user agrees.
- String options lose the static type of a spec class. `Literal` types on the keywords and the checks in `_check`
  keep the errors early and readable.
- `VisualSpec` has 197 calls in 147 modules of `src`, mostly class attributes of elements. The change is mechanical
  but wide, so it goes in one task of its own.

## Answers of the user (2026-11-28)

- **Owners with many settings.** Settings go in `*_params` dicts next to a string option, as scikit-learn pairs
  `metric=` with `metric_params=`. Examples are `MatchingInteraction(rule=..., rule_params=...)`,
  `OptimizationInteraction(algorithm=..., algorithm_params=...)`, `TrainingInteraction` with its data and fit settings
  as dicts, and `LatticeSpace(scheme=..., scheme_params=...)` for the finite volume settings. The owner checks the keys
  of each dict in `_check` and names the owner, the dict and the unknown key.
- **Lattice rules and topology requests.** The rule specs and `TopologyRequestSpec` are replaced by options of
  `UpdateLaw`, following the same `*_params` pattern so `UpdateLaw` stays short: a lattice rule is `rule=` with
  `rule_params=`, and a topology request is a kind string target with `request_params=`. `JumpLaw` changes take a pair
  `(kind, params)` where they took a `TopologyRequestSpec`.
- **Wiener processes.** `WienerProcessSpec` becomes a tuple `(label, dimension, covariance)`, matched by its label
  across interactions.
- **Hilbert spaces.** `HilbertSpec` is replaced by plain keywords on the quantum elements, and `mode_space()` returns a
  dict to unpack into them.

- **Answers of the user while applying (2026-11-29).** `TrainingInteraction` takes only its data as a dict, and its
  optimizer settings `learning_rate`, `momentum`, `beta1` and `beta2` stay keywords, since a `simulate` schedule
  changes them between epochs. The public base `SubsystemElement` in `physics/common/quantum` stays as the shared
  base of the qubit, mode, spin and site elements. (Superseded on 2026-11-29 by the accepted proposal S5: the optimizer settings are `optimizer_params`, which a schedule still reaches as `<label>.<setting>`.)

## Removal and dead code (asked by the user, 2026-11-29)

- Every spec the audit table replaces is removed with its module, export, tests and mentions, with no alias, and a
  search confirms no name is left.
- The whole of `src/skcomplex` is audited for dead code. The finder is `vulture` (2.16, released 2026-03-25, actively
  maintained), a tool of the `checks` dependency group. Each candidate is confirmed by a
  search for its callers in src, tests and docs before it is removed, since vulture misses dynamic use such as names
  read by string, `__all__` exports and methods the engine calls by convention, like `_prepare` and `_check`.
- Public API that nothing inside the library calls is kept when it is documented for users, and the kept cases are
  listed here with their reason.

### What the audit removed

`vulture` at 60 percent confidence reported 894 candidates, and none at 80 percent or more. Each was checked by a
search of src, tests, docs and the README. A scan of the base classes for methods no caller reads, of overrides that
only call their base, of function bodies repeated across modules, and of names of removed classes in prose came on
top of it.

- `systems/mathematics/networks/_growth.py`: `TriadVertexElement`, with its export. Nothing read its `triad` and
  `extra`, since Holme-Kim growth reads the `further` and `closing` options of the `'add-node'` request, and without
  them it added nothing to `VertexElement`, which Holme-Kim growth now builds.
- `core/components/interactions/_base.py`: the constant `RATE_DOMAINS`.
- `core/components/spaces/_base.py`: `BaseNeighborhood._prepare`, which only called its base.
- `systems/biology/epidemiology/_agents.py`: `RandomWalkerEpidemicsSystem._is_incubated`.
- `systems/biology/oncology/_angiogenesis.py`: the constant `TISSUE`.
- `systems/biology/ecology/_speciation.py`: the protocol `OrganismView`.
- `systems/computer_science/evolutionary_computation/_landscapes.py`: the protocol `BitStringView`.
- `systems/general/matching/_matching.py` and `systems/computer_science/evolutionary_computation/_optimisers.py`:
  the checks of `rule_params` and `algorithm_params` repeated one another, and both now call
  `BaseInteraction._check_option_params`.
- `core/engine/compile/_issue_spec.py` and `core/engine/problems/_law_kernel.py`: docstrings named the removed
  `ValidationReportSpec` and a process spec.

No test tested only the removed code.

### What the audit kept although it looks unused

- Public API in an `__all__`, such as the ready-made systems, solvers, observers, analyses, experiment functions
  and the input and output functions of the fields, which users call although nothing inside the library does.
- Public methods and fitted attributes documented for users, such as `ExperimentResult.get_series`, `get_ensemble`
  and `get_summary`, `Trajectory.get_agent_locations`, `PowerSeriesSpec.get_series_of`, and attributes such as
  `mesh_`, `schedule_`, `memberships_`, `settings_`, `source_`, `riemann_`, `capital_` and `liabilities_`.
- Protocol members and their implementations in the Mesa system view, such as `group_label`, `get_lags`,
  `get_regions`, `set_parameter` and `get_observable`, which user rules call.
- Fields of results and records, such as those of the analyses, of `SignatureResult` and of sensitivity and
  calibration results, and `trained_system` of the learning problem, a field of a frozen record.
- Sage callbacks such as `_eval_`, `_evalf_`, `_print_`, `_derivative_`, `_tderivative_` and `_conjugate_`, and the
  `__doc__` of the symbolic functions.
- Numba helpers such as `_radius_neighbours` and `_neighbor_value`, which the generated code calls by name.
- Attributes set on third party objects, such as the HiGHS model in the linear program kernel, the Rerun batcher
  setting `flush_tick`, and the `_url` of the BiGG repository of COBRApy.
- Enum members, which name options that users pass as strings, such as `DomainKind.VECTOR`.
- Extension points: `RerunObserver._log_extra` for subclasses, the spec variants that `_check_variant` and
  `_get_variant_error` let a subclass run, and `FiniteVolumeKernel.closed_form`, which tells which eigenvalue path a
  run took.
- Constructors of subclasses that repeat the arguments of their base, since they state the domains and defaults of
  their own arguments for `get_params` and their docs.
- Function bodies repeated across self-contained system modules or across the core and a field, such as the two
  `FreeFlightInteraction` classes and the private helpers of the invariants and of the early warning trends. A field
  reads only public names of the core, and merging them would move code between packages.
- The `_get_support` declarations of the NumPy and Numba backends and of some solvers, which each class declares for
  itself.

### Constructor parameters

A scan with `ast` of every `__init__` in `src/skcomplex` found 10249 parameters stored as `self.name = name`. Each
counts as read when its class, a base, or a subclass reads the attribute, or another module reads `.name` on an object
that is not `self`, or the code reads it by string. The string reads are `getattr` with a built name, such as
`getattr(target, f'{name}_{drug}')`, the declared parameters that the engine collects through `_get_specs` and
`get_params`, the keywords that a rule or a constraint takes by the names of its signature, and the values of agents,
which every trajectory of an agent based system records. 193 parameters passed none of the readers of their own module
and were read by hand.

Removed:

- `core/engine/problems/_finite_volume_kernel.py`: `FiniteVolumeKernel(expressions=...)`, the symbolic fluxes, which
  only `FieldFunctionsPass` passed and nothing read, since the kernel runs the compiled fluxes, Jacobians and speeds.

Kept although they look unused:

- The optimizer settings `learning_rate`, `momentum`, `beta1` and `beta2` of `TrainingInteraction`, which the learning
  compiler reads as declared parameters through `_get_specs`. (Superseded on 2026-11-29 by the accepted proposal S5: the optimizer settings are `optimizer_params`, which a schedule still reaches as `<label>.<setting>`.)
- Roles that only name the elements an interaction binds, such as `cows`, `banks`, `traders` and `customers`, which the
  engine reads through their role specs.
- Values of agents that no rule reads, such as `HouseholdElement.social_class`, and counters that rules write, such as
  `DinerElement.served`, `TillElement.washes`, `JobseekerElement.hired` and `RestaurantElement.sold`, since the
  trajectory records every value of every agent.
- Values read by a built name, such as the drug parameters `alpha_an` and `u50_im` of
  `AngiogenesisImmunotherapyTumourElement` and the goals and strengths of `StandoffElement`, or by the keywords of a
  rule, such as `CellAdhesionInteraction.area_strength`, `RoadElement.slowdown`, `PathCellElement.amino` and the payoffs
  of `IteratedPrisonerElement`.
- Settings that another module reads with `getattr` and a default, such as `OperatorSolver.max_dimension`,
  `PatchElement.filled` and the moves, rule, schedule, values and width of `MetropolisSolver`.
- The states of the shared elements of the fields, such as `x`, `y`, `w` and `theta`, which laws of other modules read.

Documented but ignored, for the user to decide:

- `FibonacciRabbitsSystem(previous=...)`: `_get_states` sets `'pairs[-1]'` to `0.0` in place of `self.previous`.
- `MultiplierAcceleratorSystem(previous=...)`: `_get_states` sets `'Y[-1]'` to `100.0` in place of `self.previous`.
- The dose schedule of `VaccinatedTumourElement` and `DelayedVaccinatedTumourElement`, `period`, `width`, `start` and
  `doses`, of `RadiationCompetitionElement`, `period` and `width`, and of `DrugToxicityElement`, `period`, `width` and
  `doses`. The systems pass the same values to the dosing interaction or the pulse, which read the copies of the
  system, so a schedule set on the element, or through `set_params` of its path, changes nothing. The combination
  therapies read the schedule from their element, such as `count=tumour.doses`, which looks like the intended wiring.

## Decisions taken while applying

- **Matching rule names.** `MatchingInteraction(rule=...)` takes `'random-search'`, `'partner'`, `'partner-switch'`,
  `'queue'`, `'iterative'`, `'continuous'`, `'batch'` and `'stable'`, the default `'random-search'`, or a pairing
  function as before. The module constant `RULES` maps each name to the defaults of its settings, and
  `rule_params=None` takes them all. `PartnerSpec` and `PartnerMatchingSpec` both become `rule='partner'`, whose
  `value` defaults to `'midpoint'` as both did. A function rule takes no `rule_params`.
- **Pairs.** `pairs(left, right, rng, pairing='random', *, capacity=None, candidates, choice, fallback, score,
  feasible)` takes the string option `'random'` or `'partners'`, or a function. `capacity=None` means one pair per
  member for random pairs and functions, as the old default 1 did, and no limit for partners, as the old
  `PartnerSpec` default did, so one keyword keeps both old defaults. Partner keywords given to another pairing raise.
- **Matches.** A match the matching hands to the hooks `_settle` and `_report_matches` of its subclasses is the plain
  tuple `(requester, provider, quantity, value)`, typed `Match` in `systems/general/matching/types.py`, and
  `on_match` is called with these values and `system` as keyword arguments.
- **Partner checks.** The checks of the partner settings live in `pairs`, which still checks them on every call.
  `MatchingInteraction` reuses them in `_check` through an empty call of `pairs` and names itself and `rule_params`
  in the error.

- **Rule and request targets.** `UpdateLaw` tells a topology request from a value by the type of its target: a string
  is the kind of a request, such as `UpdateLaw('rewire', 0.1, request_params={'keep': 'target'})`, since a value is a
  symbol, a vector of symbols, a tuple of them, or the group of a role, never a string. `JumpLaw` takes the pair as
  its `changes`, `JumpLaw(rate, ('rewire', {'keep': 'source'}))`, in place of a mapping, because a dict cannot be the
  key of a mapping and a jump that changes the network changes no value besides.
- **Values of the rules.** With `rule=`, the value of the law holds what the spec held first: the mapping of a table,
  the mapping or the function of a totalistic or outer totalistic rule, or the coefficients of a linear rule.
  `rule_params` takes `default` and `states` for the first three, and `field` for a linear rule. Without `rule`, the
  value is a function or a rule code whose `get_table()` returns the mapping of a table, as before, so `Wolfram(30)`
  still runs as a value and its `get_table()` returns the plain mapping. `life()` returns the mapping of the outer
  totalistic rule, given with `rule='outer-totalistic'`.
- **Private records.** The engine and the analyses read a rule and a request through private plain records,
  `_TableRule`, `_TotalisticRule`, `_OuterTotalisticRule`, `_LinearRule` and `_TopologyRequest`, which `UpdateLaw` and
  `JumpLaw` build from their options, as `privatize-engine-records` did for the engine. Every check of the removed
  specs moved to `_check` of the laws, and the checks of a request, which both laws share, are private methods of
  `BaseLaw`.
- **Optimiser names.** `OptimizationInteraction(algorithm=...)` and `EvolutionaryOptimisersSystem(algorithm=...)` take
  `'differential-evolution'`, the default, `'particle-swarm'`, `'evolution-strategy'` and `'covariance-adaptation'`,
  with the settings of each in `algorithm_params`, whose keys and defaults are the module constant `ALGORITHMS`, as
  `RULES` holds those of the matching. The system also takes `'annealing'`, which takes no `algorithm_params` and
  raises when it is given some, since its settings are the keywords `temperature`, `width` and `generations`.
- **Satisfiability order.** `SatisfiabilityInteraction` reveals its `clauses` first and its `cardinalities` after
  them, each in the order given, since two keywords hold no common order. Every cardinality constraint is the full
  tuple `(literals, bound, sense)`.
- **Symmetries.** `noether(source, generator, *, label='symmetry')` takes the generator as its second argument and
  the label as a keyword that names the symmetry in its errors. An analysis function has no `_check`, so `noether`
  checks them itself and raises `AnalysisError`.
- **Sectors.** `operator_measures(sector=(operator, value))` checks that the sector is a pair of a function and a
  number and raises `AnalysisError` that names it and the parameter.
- **Subsystems.** The quantum elements `QubitElement`, `ModeElement`, `SpinElement` and `SiteElement` take
  `dimension`, `operators`, `basis` and `display` and derive from `SubsystemElement` of the quantum package, which
  names `QuantumCompiler` and leaves the four keywords out of the values of the element. `QUBIT`, `mode_space()`, the
  space of a spin and the space of sites are the dicts of these keywords, unpacked into the element, as in
  `ModeElement('cavity', **mode_space(4))`. `HilbertSpaceProtocol` of the engine stays the contract, and an element
  that holds the four keywords now satisfies it itself, while a plain `Element` may still hold an object of the
  protocol in its values. A dimension of `None` takes no space. The checks of the space moved to the operator
  compiler, which every subsystem passes through, including one written outside the library, and its errors name the
  element and the keyword.
- **Training data.** `TrainingInteraction(data=...)` takes a dict with the keys `values`, the mapping of the
  parameter paths to arrays, `weights` and `times`, as the answer on owners with many settings asks. The settings of
  the optimizer, `learning_rate`, `momentum`, `beta1` and `beta2`, stay keywords, because they are declared parameters
  that a schedule of `simulate` changes between epochs, which a dict could not do. The interaction counts the
  sequences and steps of its data in a private method that the solver and the learning compiler read. (Superseded on 2026-11-29 by the accepted proposal S5: the optimizer settings are `optimizer_params`, which a schedule still reaches as `<label>.<setting>`.)
- **LAMMPS fixes.** The functions of `LammpsSolver(fixes=...)` are typed `FixCommand` in `skcomplex.core.engine.types`,
  beside `PairArguments`.
- **Record tuples are complete.** Every record tuple of the field records, the radii of a zone coupling, the
  reactions of a flux balance, the atom maps, fragments and measurements of labelling, gives all its fields in the
  order of the old spec with no defaults, so every reader unpacks it the same way. The reaction is typed `Reaction`
  in `systems/biology/common/metabolism/types.py`, as matching types `Match`.
- **Labelling helpers.** `AtomMapSpec.origins` is dropped rather than kept as a private helper, since only its own
  test read it and two products of one metabolite would collide as keys, and the label of a fragment is the private
  function `_fragment_label`. The checks of `TracerSpec`, `LabelMeasurementSpec` and `ReactionSpec`, which `labelling`
  and `FluxBalanceInteraction` never called, now run in them, and valid input behaves as before.
- **Rewriting values.** A module is the tuple `(name, parameters)` of a string and a tuple, typed `Module` in
  `systems/general/rewriting/types.py` with `Letters`, `Placement` and `Vertices`. A placement is a dict with the keys
  `scale`, `rotation`, `translation`, `reflect` and `matrix`, whose missing keys take `PLACEMENT_DEFAULTS`, checked by
  `SubstitutionLaw._check` and reused by `PatchElement` for its tiles. `get_matrix_at` became a private static method
  of `PatchStructureSpec`, which both its readers already import, since the kernel would close an import cycle
  through the patch. `WordElement` takes `angle=None` for a word that is not drawn, and another drawing keyword
  changed from its default without an angle raises. Prototiles are a dict, so their names are unique.
  `ProductionLaw` checks its words itself rather than parsing them, since the word kernel imports it.

- **Visuals.** The class attribute `visual` of an element and the values of `RerunObserver(visuals=...)` are the tuple
  `(kind, options)`, typed `Visual` in `skcomplex.core.types` as `tuple[str | type, Mapping[str, object]]`, where the
  kind is the name of a visual of the engine or a visual class. The options are always given, `('agents', {})` for
  none, and the default visual of an element is `('scalars', {})`, so there is one way to write a visual.
- **Axes.** An axis of `PhaseSpace(axes=...)` is the tuple `(name, size, low, high, periodic)` of five items, typed
  `Axis` in `skcomplex.core.types`, with `periodic` always given, so a tuple has one length. `PhaseSpace` checks every
  axis when it is prepared, which `AxisSpec` never did, and names `axes` of the phase space in the error.
- **Layers.** `NetworkSpace(layers=...)` takes a dict of graphs by label, `None` for none, so two layers of one label
  cannot be given and the check of repeated labels is gone. `NetworkSpace` checks the dict, its labels and graphs.
- **Requirements.** `RequirementsResult` lives in `skcomplex.core.components.laws`, where `RequirementSpec` lived, so
  laws written outside the library import it from the same package. Its fields are `time`, `space`, `sites`, `roles`
  and `laws`, and `roles` and `laws` are empty for a law.
- **Private records.** `DrawSpec` became `_Draw` in `laws/_draw.py`, whose checks of a temperature moved to the draw
  functions that build it. `MoveSpec`, `SamplerSpec` and `ObjectiveSpec` became `_Move`, `_Sampler` and
  `_SiteObjective` in `laws/_sample.py`, beside `_SampleLaw`, whose `_check` holds their checks.
  `LinearObjectiveSpec` became `_LinearObjective` beside `_LinearProgramLaw`, whose `_check` checks the sense.
  `HolonomyScoreSpec` became `_HolonomyScore`, whose group and hits `WilsonSamplingInteraction` checks, and
  `PricingGameSpec` became `_PricingGame` of `OligopolyEquilibriaSystem`.
- **Phases.** The `phases` of `MesaSolver` and `IterationSolver` are a dict of the settings of every phase by name,
  such as `{'trade': {'repeat': 3}}`, `None` for none, with the keys `activation`, `repeat`, `groups`, `visits`,
  `period` and `offset`. The engine reads them as the private record `_Phase` of `engine/compile/_phase.py`, built and
  checked by one function `_get_phases` that both solvers and the functions pass call, since the check is the same for
  every owner. With `PhasesScheduleSpec` gone, `_DiscreteTime` takes its string schedules alone, and phases reach a run
  only through the solvers.
- **Scenarios.** `compare_scenarios(scenarios=...)` takes a dict of the settings of every scenario by name, such as
  `{'baseline': {}, 'distancing': {'overrides': {'beta': 0.0001}}}`, with the keys `overrides`, `schedule` and
  `system`. The runs read the private record `_Scenario` of `experiments/_runs.py`, which the other experiments build
  for their one baseline scenario.
- **Finite volumes.** `LatticeSpace(scheme=...)` names the numerical flux, `'rusanov'` or `'godunov'`, or `None` for
  the Rusanov flux with the minmod limiter, and `scheme_params` takes `limiter` for both and `speed` for `'rusanov'`
  alone. `scheme_params` without a scheme raises, as `rule_params` without a rule does. The fields read the private
  record `_FiniteVolumeScheme` that the lattice builds.
- **Wiener processes.** A role of Wiener processes is an argument annotated `WienerProcess`, a type of
  `skcomplex.core.types` that `_get_annotated` reads as `role(noise=True)`, as it reads `Role`, or a role declared with
  `role(noise=True)`. It binds the tuple `(label, dimension, covariance)`, such as `('market', 2, None)`, and
  interactions that bind one label share the processes, as before. A tuple has no type of its own, so an argument
  without that annotation no longer binds processes by its value, and the test of an unannotated argument now
  annotates it. `binding_of` turns the tuple of a noise role into the private record `_WienerProcess` that the
  compiler reads, and `BaseInteraction._check_processes` checks the tuple, its label and its dimension, naming the
  interaction and the role.
- **Schedules.** `ScheduleSpec` and `PhasesScheduleSpec` are removed as the design says. The phases a system declared
  through the schedule of its discrete time are gone with them, since no public owner took them.

- **One validation hook (R1, B4).** The estimator base of `skcomplex.core.base` calls the private `_check()` first in
  `prepare`, before `_prepare(context)`. `_check` reads the arguments alone, never the context, and does nothing by
  default, so a class without arguments to check writes none. The constitution calls the hooks abstract, but an
  abstract `_check` would force one on every kernel, pass, and printer, which take no user arguments, so the default
  is empty, as `_release` is. `BaseComponent._check` checks the label and the declared specs, `BaseInteraction._check`
  adds the states and the roles of Wiener processes, and `_check_arguments` of the interactions is renamed `_check`
  with no alias. An interaction prepared on the space of its system runs `_check` there too, so its arguments fail
  when the system is prepared and not later in the census. Elements, spaces, neighbourhoods, and the discrete time
  move their argument checks out of `_prepare` into `_check`, and keep in `_prepare` only what reads the context,
  such as `on` against the network of the system. `CellComplexSpace` and the field `SpacetimeSpace` check through the
  base of the spaces, not through `NetworkSpace` and `ContinuousSpace`, whose graph and box they do not take from the
  user, until S2 gives them constructors of their own.
- **Systems.** `BaseSystem._check` checks the label, the specs, and that `solver` and `backend` are `'auto'` or objects
  of their kind, and calls the `_check` of a solver or backend object, so
  `System(solver=ScipyODESolver(method='bogus')).prepare()` fails at `prepare`, before anything compiles. The
  ready-made systems use the same hook, and wave 3 moves their checks into it. The ready-made systems that had a
  `_check` of their own already, and the interactions of the fields that had one beside `_check_arguments`, now chain
  with `super()._check()` and lose the explicit calls from `_prepare`.
- **Solver, backend, and observer options.** The options checked only when a run started move into `_check`: the
  method and Jacobian option of `ScipyODESolver`, the scheme, method, and nodes of `CollocationSolver`, the nodes and
  relaxation of `PontryaginSolver`, the sense of the optimal control solvers, the scheme of `CoSimulationSolver` and
  the `_check` of the solvers it is given, the precision of `GradientDescentSolver`, the step of `GradientFlowSolver`,
  the temperature and step of `MetropolisSolver`, the order of `SSPRKSolver`, the memory of the convolution solvers,
  the activation of `MesaSolver`, the inner solvers of `StrangSplittingSolver`, and the step `dt` of `RK4Solver`,
  `EulerSolver`, `EulerMaruyamaSolver` and its subclasses, `CaputoSolver` and its subclasses,
  `VelocityVerletSolver`, `Yoshida4Solver`, and `FractionalEulerMaruyamaSolver`. `NumbaBackend` checks `cache_dir` and
  `parallel`, `ConservationObserver` its tolerances, `InvariantObserver` its invariants, and `RealTimeClock` its speed.
  Checks that need the problem, such as a form a solver does not solve or a `sync_dt` that does not divide a frame,
  stay where the problem is known.
- **Checks while evaluating.** `UpdateLaw._check` checks the local rule a law with a neighbourhood runs as, so
  `UpdateLaw._get_value` no longer checks it on every call. The check of an update law in
  `BaseInteraction._get_local_rule` stays: it runs in the census, when the system is prepared, and it is the only check
  of an update law that the census never sees, since the interaction turns it into a local rule first. Moving it needs
  the census to turn the laws, which belongs to the compile path of wave 1.
- **Error classes (E2).** `ValidationError` derives from `ValueError` as well as `SkcomplexError`, and
  `NotPreparedError` from scikit-learn's `NotFittedError`, which is also a `ValueError` and an `AttributeError`. The
  handlers of `ValueError` and `AttributeError` in the core were read, and none wraps a call that raises them. An
  invalid option raises `ValidationError` in the solvers, not `SolverError`, which keeps a solver that does not fit
  its problem or fails to advance it. A label that is no string raises `LabelError`, and the training interaction
  read before it is prepared raises `NotPreparedError`. `HorizonError` moves into `skcomplex.core.errors` and leaves
  the solvers package with no alias. `Observable._check` catches the pickling errors, `pickle.PicklingError`,
  `AttributeError`, and `TypeError`, not `Exception`.
- **Errors kept.** `AlgebraicStateError` and `UnregisteredLawError` are not removed: the search found that
  `PassCompiler` raises the first and the plan pass the second, both as the error of an issue of the report, and a
  test and the troubleshooting page catch the second. The audit counted them as never raised because no `raise`
  statement names them.
- **Messages.** An error names the owner as its class and label, `LatticeSpace 'space'`, through
  `BaseComponent._get_owner`, or as its class alone for a solver, a backend, or an observer, which have no label, and
  names the parameter, as in "The boundary of LatticeSpace 'space' is 'open'. Use one of ...". A declared state,
  parameter, or role that is invalid raises with the argument and the owner before the reason. Messages of the
  laws, of the analysis, and of the experiments are left for the agent of the law vocabularies and for wave 2, and
  the messages of solvers and backends that report a failed run rather than an invalid argument keep their wording.
- **Solver copies (B2).** `Simulation` clones the solver it is given, and the solver a compiler names, before it
  prepares it, so a run never sets anything on the solver of the user. A test checks that the solver of the user keeps
  no learned attribute after a run.
- **One seed (R2).** `BaseSystem` and `System` take `random_state=None`. It seeds what a system draws when it is built,
  through `np.random.default_rng(random_state)`, and the dynamics of every run, through a stream spawned from
  `np.random.SeedSequence(random_state)` as before, so the two never repeat each other's numbers. A seed gives the same
  run every time, a generator is used as it is and so continues from run to run, and `None` gives fresh entropy. The
  outer `System` seeds the runs of its nested systems, and a nested ready-made system keeps its own seed for its build.
  `simulate` and the solvers take no seed.
- **Run handed to the solver.** `BaseSolver` keeps no `__init__` of its own and has neither `random_state` nor `until`.
  `BaseProblemSpec` gains the fields `random_state` and `until`, which `Simulation` sets on its copy of the problem for
  every run with `dataclasses.replace`, as it already copies the problem for an initial state. Solvers read
  `problem.random_state` through `_get_generator(problem)` and `problem.until` where they plan a whole run, such as
  optimal control and fractional noise. A problem prepared by hand takes them the same way, as in
  `RK4Solver().prepare(dataclasses.replace(problem, random_state=0))`, and a trajectory holds the problem of its run, so
  `PontryaginSolver().prepare(trajectory.problem)` reads its horizon.
- **Run settings (R3).** `BaseSystem` and `System` take `until`, `dt`, `observables` and `invariants`, so `set_params`
  and `clone` see them. `simulate(until=..., dt=...)` still overrides the end and the time between frames of one run,
  as `predict` takes how much to predict, so a prepared system runs to several ends without being prepared again. The
  observables are compiled at `prepare`, so a new set of observables needs `prepare` again, and invariants are checked
  at every run.
- **One way each.** Observables are given only as the parameter `observables` of the system. `prepare(context)` takes no
  observables and `simulate` takes none, and a ready-made system hands its observables to the `System` it builds
  through `set_params`. Invariants are given only as the parameter `invariants`. Initial states are given only to
  `simulate(initial_state=...)`, since they change from run to run as data does, and the class attribute
  `initial_state` is removed, which no system set. A ready-made system that derives its starting values or observables
  from its model still sets `initial_state_` and `observables_` in `_prepare`, as a learned attribute. The constitution
  says that what a run records or checks is an argument of the run, and this choice reads it as a parameter of the
  system that runs, which the constitution should say plainly.
- **Transition until wave 3.** The ready-made systems keep their class attributes `until`, `dt`, `observables` and
  `invariants`. `BaseSystem` reads them when the parameter is left at its default, through the private methods
  `_get_end`, `_get_dt`, `_get_invariants` and `_prepare`, and the eight systems that declared `invariants` a `ClassVar`
  now annotate it as the parameter it shadows. Wave 3 gives every ready-made system these parameters in its
  constructor, moves the class attributes into them or into `_prepare`, and removes this fallback. The ready-made
  systems also keep `context` in `_prepare`, now typed `None`. `LatticeGaugeFieldsSystem` no longer overrides
  `simulate` and gives the Hamiltonian end and step through `_get_end` and `_get_dt`.
- **Seeds of ready-made systems.** Every ready-made system whose call sites passed a seed to `simulate` and that runs or
  may run stochastically gained `random_state=None`. The ready-made systems whose call sites record other observables
  gained `observables=()`, and `LotkaVolterraSystem`, whose invariants the guide checks, gained `invariants=None`. Wave
  3 gives every other system these parameters and changes the defaults of 0 or 1 to `None`. Seven systems do arithmetic
  on a plain `int` seed, so they annotate `random_state` as `int` on the class until wave 3 types it. The run helpers of
  the system tests set only the settings a system takes and keep a seed it already holds, and an ensemble prepares a
  system with a seed once per run, since its seed now also seeds the build, until W3 settles the seeding of the
  experiments.
- **Private compile and run (W2).** `skcomplex.core.engine.runtime` no longer exports `compile_problem` and
  `run_problem`. They live in the private module `engine/runtime/_utils.py`, renamed from `_simulate.py`, the one place
  that compiles a system and runs it, so only the library reaches them. They keep names without an underscore because
  the conventions read a private module function that classes call as a method that has lost its class, and allow plain
  names in a `_utils` module. The private `analysis/_utils.compile_problem` became `get_general_problem`, which compiles
  through the engine helper and only checks that the problem is general. `System.prepare` compiles through the helper,
  `BaseSystem` runs through it, `analysis/_base._get_problem` compiles through it, and the direct `Simulation` runs of
  the large deviations start from a problem compiled through it. `experiments/_utils.get_problem` only reads the problem
  a prepared system compiled. The experiments seed each run through the private `BaseSystem._simulate`, which `simulate`
  calls with the seed of the system, until W3 gives them one seeding scheme.
- **Composite.** `_CompositeSystem` stays a private engine record, since the engine compiles it and may not import
  `System`. It lost the class attributes of run settings and `get_run_settings`, and keeps only `observables`, which the
  compilers attach to its copies. The experiments take only systems, so `AnySystem` is removed, `SystemSource` is
  `BaseSystem | Callable[..., BaseSystem]`, and the paths that ran a composite are gone, with `_replicate` and its
  helpers.
- **Trajectory (S3).** `Trajectory` stores every constructor argument unmodified under its own name, so
  `agents_by_frame` is `agents` and `events` is kept as given. `get_member(index, system)` takes the prepared original
  system, typed by the protocol `SimulatorProtocol` of the new module `engine/runtime/types.py`, since the engine may
  not import `BaseSystem`, and reads its layout from a run of no length. `Trajectory` is not frozen in wave 1. A frozen
  dataclass must be a spec or end in `Result` under the conventions, so freezing it means renaming it
  `TrajectoryResult` across the library or changing that convention, which is the user's choice. The simulation builds
  a new trajectory with its draws in place of setting them on the one the recorder returns.
- **One API for draws (W1).** `draw(name, distribution, *, temperature=None, hard=False, **parameters)` is the one
  way to draw a random value in a law, with the names and the parameters of `scipy.stats`, as scikit-learn takes a
  distribution by its scipy name in `ParameterSampler`. `uniform`, `normal`, `bernoulli` and `categorical` are gone:
  `normal(name, mean, deviation)` is `draw(name, 'norm', loc=mean, scale=deviation)`, `uniform(name, low, high)` is
  `draw(name, 'uniform', loc=low, scale=high - low)`, `bernoulli(name, p)` is `draw(name, 'bernoulli', p=p)`, and
  `categorical(name, weights)` is `draw(name, 'categorical', weights=weights)`, the one name outside scipy, since
  scipy has no categorical distribution of an index. `loc` and `scale` default to 0 and 1 as in scipy, and only the
  Bernoulli and categorical draws take a temperature. `DrawKind` names the distributions every backend draws itself,
  `'uniform'`, `'norm'`, `'bernoulli'` and `'categorical'`, and has no `'draw'`, since any other name is sampled by
  its `rvs` method. `SystemViewProtocol.draw` of agent rules takes the same distributions and keywords, so
  `system.draw('toss', 'uniform', loc=2, scale=3)` replaces `low` and `high`. The private record `_Draw` holds the
  distribution in place of a kind, and the recorded arguments of a run are named `loc` and `scale`.
- **One vocabulary for reductions (W1).** `reduction(expression, kind='sum', *, over=None, where=None, weights=None,
  by=None)` is the one reduction over the members of a group, with the kinds `'sum'`, `'mean'`, `'max'`, `'min'`,
  `'var'`, `'count'`, `'logsumexp'` and `'circular-mean'`, or a function of the array of the values in place of the
  old `reduction(function, expression)`, as pandas takes `agg('mean')` or a function. `total`, `mean`, `variance`,
  `log_sum_exp`, `count` and `circular_mean` are gone. `kind='count'` counts the members whose expression is not 0,
  or that meet the expression when it is a condition, so `count(over=s.target)` is
  `reduction(1, kind='count', over=s.target)`. `maximum` and `minimum` compare several expressions member by member
  only, as NumPy's `maximum`, and their reduction is `kind='max'` or `kind='min'`. The neighbourhood reductions take
  the same words: `neighbors(expression, kind='sum', neighborhood=None, weights=None)`,
  `hyperedges(expression, kind='sum', size=None, weights=None, neighborhood=None)`,
  `components(active, kind='label', neighborhood=None)` and `shortest_paths(active, kind='betweenness',
  neighborhood=None)`, so `over` always names the group of members, `neighborhood` the neighbourhood, `weights` is
  the one spelling of the weights, and `kind` replaces `reduce`, as the analysis proposal N1 names what is computed.
  The kind `'logsumexp'` keeps the name of `scipy.special.logsumexp`. `Observable(reduce=...)` became
  `Observable(kind=...)` with the same kinds. The equation text of `System.equations_` keeps the mathematical names,
  such as `mean(crowd.x)`.
- **One vocabulary for schedules (W1).** `ScheduleKind` is the one vocabulary of every owner that orders updates:
  `'synchronous'`, `'sequential'`, `'random-sequential'`, `'random-site'`, `'checkerboard'`, `'colored'`, `'auto'`,
  `'by-type'`, `'visits'` and `'member'`. Each owner takes the subset that applies to it as a module constant built
  from `ScheduleKind`: a local rule `SCHEDULES`, discrete time its two schedules, a Monte Carlo sweep `SWEEPS`, the
  phases of the agent solvers `ACTIVATIONS`, and the general agent and reaction interactions theirs. `SweepKind` and
  `ActivationKind` are gone. The spelling is `'synchronous'`, so the Mesa activation `'simultaneous'` became
  `'synchronous'` and `'random'` became `'random-sequential'`, its new default. `UpdateLaw(order=...)` became
  `UpdateLaw(schedule='sequential', schedule_params={'order': ...})`, so `schedule` is the one word for the order of
  the updates of a law, `'synchronous'` or `None` updating every member at once, and the engine reads the order
  through the private `UpdateLaw._get_sequence`.
- **One vocabulary for ties (W1).** `TieKind` takes `'first'` and `'random'`, the words of the agent interactions,
  so `ties='order'` of `entropy` and `complexity` became `ties='first'`, its default.
- **Network requests (S5).** `UpdateLaw` and `JumpLaw` take `request=` with `request_params=`, as they take `rule`
  and `rule_params`. The target of `UpdateLaw` stays a symbol, so a request law is `UpdateLaw(None, 0.1,
  request='rewire', request_params={'keep': 'target'})`, and a string target raises an error that names `request`.
  `JumpLaw(rate, request='rewire', request_params=...)` replaces the pair `('rewire', params)` of `changes`, which
  takes only the mapping of increments. This replaces the earlier decision on rule and request targets above.
- **Along (S5).** `Interaction(along=...)` takes one string option, `'edges'`, `'hyperedges'`, `'partition'` or
  `'neighborhoods'`, with its settings in `along_params`: `layer` for `'edges'`, `size` for `'hyperedges'`, and the
  required `size` for `'partition'`. `along=True` is `along='edges'`, a layer name is
  `along_params={'layer': name}`, `('hyperedges', k)` is `along_params={'size': k}`, and `RandomPartition(k)` is
  `along='partition', along_params={'size': k}`, so `RandomPartition` is gone. Subclasses that pass `along` through
  pass `along_params` too, and `DiscussionsInteraction` takes `size` in place of a partition.
- **Optimizer (S5).** `TrainingInteraction(optimizer='adam', optimizer_params=None)` replaces the keywords
  `learning_rate`, `momentum`, `beta1` and `beta2`. The module constant `OPTIMIZERS` holds the settings of every
  optimizer with their defaults, `learning_rate` for all, `momentum` for `'momentum'`, `beta2` for `'rmsprop'`, and
  `beta1` and `beta2` for `'adam'`, and a setting it does not take raises an error. Scheduling still works: the
  learning compiler reads the settings through the private `TrainingInteraction._get_hyperparameters` and makes them
  parameters of the learning problem named `<label>.<setting>`, such as `training.learning_rate`, which a schedule of
  `simulate` changes between epochs as before. The interaction annotates no private `_Parameter` any more. This
  replaces the earlier decision on training data that kept the settings as keywords.
- **Law tags (N2).** `LawTag` names the seven law kinds, with `'constraint'` in place of `'equation'` and `'event'`
  for `EventLaw`, which was tagged `'update'`. The private Monte Carlo sweep keeps the engine tag `'sampling'`,
  because solvers that run updates cannot run it, so folding it into `'update'` would let the automatic choice of a
  solver pick a map solver for a spin system.
- **Spec names (N2).** The renames of the specs that users write were undone. The agent of the core vocabularies had
  renamed `Observable`, `Tags`, `Period`, `Quantity`, `Member` and `Tensor` with the suffix `Spec`, and the user
  decided that there is no spec concept, so every class keeps its plain name across the library, the tests, and the
  guide.
- **Field of a system (N2).** The class attribute `field` is gone from every system. `BaseSystem.get_field()`, a
  class method, derives the field path from the package of the module, such as `'biology/ecology'`, and the empty
  string for a system defined elsewhere. The catalog finds a system class by its class variable `topics` and reads
  its field from the path of its module, so it still imports nothing to list.
- **Exports (N2).** `EDGE_KINDS` left the exports of the laws, and the topology kernel asks the private request record
  through `_TopologyRequest._is_edge_change`. `PowerSeriesAutomatonSystem(field=...)` became `ring=`, which no
  longer shadows the catalog attribute `field`.
- **One tag system (8.3.1, T1).** The old `Tags` lived in `core/components/_tags.py`, and it moved to the new root
  module `core/_tags.py`, which `skcomplex.core` re-exports with its parts, `get_tags`, `carry_tags`, and
  `check_compatible`. `Tags` holds a string `kind`, one of element, interaction, space, time, system, law, solver,
  backend, analysis, and experiment, and one part per kind that is `None` when it does not apply: `system_tags`
  (`SystemTags`: time, domains, space, laws, law forms, noise, orders, form, randomness, structure, reparameterized),
  `law_tags` (`LawTags`: kind, form, time, space, sites, draws), `solver_tags` (`SolverTags`: form, other forms,
  time, space, law forms, noise, orders, stepwise, implicit, renewing, reads inputs, draws), `backend_tags`
  (`BackendTags`: time, space, law forms, noise, orders, differentiable, neighbour sets, compiled), `analysis_tags`
  (`AnalysisTags`: data, the data of each kind, time, space, randomness), and `experiment_tags` (`ExperimentTags`:
  randomness, differentiable). The kind `'law'` joins the nine kinds of the proposal, since laws declare their tags
  through the hook too. The name `AnalysisTags` now names the analysis part of `Tags`, and the old class of the
  analysis package is gone.
- **Reading tags (8.3.1).** `get_tags()` sits on `_BaseEstimator`, so `BaseConfig` and `BaseComponent` share it, and
  reads the private hook `_get_tags()`. The default gives `Tags()` with no kind, and each base fills its part through
  `super()._get_tags()`. `BaseComponent.get_tags` also marks a component that draws as stochastic and keeps
  `reparameterized`, which stay class attributes for C2. A law is a value, so `BaseLaw` gives a class method
  `get_tags` over the abstract class method `_get_tags`, and the instance hook `_get_law_tags` narrows it, for an
  objective with controls and an array update with a score. The root function `get_tags(obj)` reads any of them, and
  the tags a function carries.
- **Law forms (8.3.1, C3).** Every law declares its kind, its form, its times, and its spaces as strings, so the class
  attributes `law_tag`, `space_tags`, and `time_tag` and the time and space of `get_requirements` are gone. The forms
  are `rate`, `noise`, `jump`, `map`, `lattice`, `agent`, `sampling`, `boundary`, `constraint`, `linear program`,
  `event`, `objective`, `bilinear`, `renewal`, `array`, `relaxation`, `flux`, and in the field packages `rewriting`
  and `operator`. `'sampling'` is the form of an update law, so `LawTag` has the seven kinds. The forms tell the map,
  lattice, and agent solvers apart, and the noise structures of the system, with `'fractional'`, tell fractional
  noise from ordinary noise. A space keeps its tag as the private class declaration `_space_tag`, which the base reads
  and the documentation lists without building a space, and a network turns into a hypergraph with hyperedges. A
  time overrides `_get_tags`. `PhaseSpace` is a lattice and `CellComplexSpace` a network, so a law or a runner that
  took the class `LatticeSpace` or `NetworkSpace` now lists `'phase space'` or `'cell complex'` too.
- **Runners (8.3.1).** `Support`, `get_supported_tags`, `_get_support`, `_get_form`, `_get_forms`, `_is_stepwise`,
  `_is_implicit`, `_is_renewing`, `_is_fractional`, `_reads_inputs`, and the class attribute `draws` of solvers are
  gone, and every solver and backend overrides `_get_tags`. The values were generated from the old classes, so no
  support was lost. A solver that fires renewals, and the NumPy and Numba backends, list the form `renewal`, and the
  two backends also list `linear program`, `objective`, `array`, `relaxation`, and `flux`, which they always wrote,
  since the census now checks every law of a system against the backend passed. The
  backend name checks `== 'jax'` and `== 'numba'` became the tags `differentiable`, `neighbor_sets`, and `compiled`.
  `stepwise` is true for the forms that step and for the solvers that said so. The simulation reads it for the
  default solver of every partition form, and co-simulation reads it only for forms its problems do not show as
  stepping, such as training, as before.
- **One compatibility check (8.3.1).** `check_compatible(consumer, provider)` raises one `TagError` that names both
  sides, the field, the values of the provider, and the values the consumer takes. A solver of the compile reads the
  tags the census of the laws shows through `PassCompiler._get_learned_tags`, for the solver and the backend, so the
  `TagError` before the compile, the compile issue raised as `SolverError`, and the noise support issue became one
  issue raised as `TagError`, and `Simulation` adds the solvers of the library whose tags fit, in the wording of the
  old advice. The form check of `BaseSolver._prepare` became the form field of the same check, which `Simulation`
  runs once the problem is compiled, and `BaseSolver._prepare` runs on the form alone, so a solver prepared on a
  problem by hand or as the inner solver of a splitting raises the same `TagError`. `_get_law_issues` reads the law tags and the space tags. The composite join
  raises through the same check, naming the two components.
- **Solver choice (8.3.1).** `'auto'` reads the tags of the compiled system alone: `Simulation.tags_` joins the
  declared tags, the census, and the form of the problem, and `_get_default_solver(tags)` maps the form through
  `DEFAULT_SOLVERS`, with co-simulation for partitions, `FractionalEulerMaruyamaSolver` for fractional noise,
  `MinimizeSolver` for a static objective, and `CollocationSolver` for an objective in continuous time. `PROBLEMS`,
  `_choose_solver`, `_check_support`, and the `STEPWISE_FORMS` of the runtime are gone. `compile_problem` returns the
  tags as a third value. The form tables of the compile stay, since they infer the form, which no tag can before the
  census.
- **Cheap tags (8.3.1).** A system no longer clones and compiles itself to learn its tags. Before `prepare` it gives
  what its components declare, with the laws and randomness unknown, `None`, when an interaction lists no law
  classes, and a field the provider does not know is never checked. `prepare` compiles the system once anyway, so
  the prepared system gives the tags its compile learned. The catalog filter and the documentation prepare a system
  only when a wanted field is unknown, and an experiment that needs a field prepares a copy. The forms of declared
  laws are unknown in the learned tags without a census, since an update law of an agent group compiles to a rule.
  A system that trains learns its form, not its law kinds.
- **Analyses (8.3.1, C6).** Every analysis carries its tags through the decorator `carry_tags`, which returns the
  function itself, so its doctests and signature stay, and its first statement is the shared entry check
  `_validate_source(analysis, source, kind)`, in the way of `validate_data`. It refuses a system whose tags miss the
  times, spaces, or randomness the analysis needs, which only 5 of the 52 analyses checked before. It does not refuse
  a source by its data kind: `_get_data_kinds` misses some kinds, such as the phases of rotors that `alignment` reads,
  analyses of systems also read arrays, such as `automaton`, `signatures`, and `stability`, and the readers of the
  analyses already name a missing kind. The data kind of every analysis and kind stays in its tags for
  `applicable_analyses`, the guide, and the check suite. `AnalysisTags` of the
  package, the module `TAGS`, `KIND_TAGS`, `_get_analysis_tags`, and `_check_tags` are gone. `express` carries tags
  but has no entry check, since it reads a namespace, not a source.
- **Experiments (8.3.1).** `ensemble`, `calibrate`, `basin_stability`, `orbit_diagram`, `sweep`, and `sensitivity`
  carry their tags and call `check_experiment` at entry. Only `ensemble` needs anything, a stochastic system or a
  solver that draws, and calibration reads `differentiable` from the tags of a prepared copy.
- **Common check suite (8.3.1).** The suite lives in `tests/core/test_tags.py`, which mirrors the module of the tags,
  as private test functions parametrised over every concrete solver, backend, law, analysis, and experiment, and over
  sample systems of each form, where it checks that the declared tags agree with the compiled problem and that the
  default solver fits. A public `check_*` function would add API that only the tests use, so it stays in the tests.
- **Solver methods (8.3.2).** Each family of schemes is one solver whose `method` picks the scheme, and whose
  `method_params` holds the settings of the scheme, as scikit-learn pairs `metric` with `metric_params`.
  `SDESolver(method='euler-maruyama' | 'heun' | 'milstein', dt)` replaces `EulerMaruyamaSolver`, `HeunSolver`,
  `MilsteinSolver`, and the abstract SDE base. `SplitSolver(method='imex-euler' | 'imex2' | 'crank-nicolson' |
  'etdrk4', dt)` replaces `IMEXEulerSolver`, `IMEX2Solver`, `CrankNicolsonSolver`, and `ETDRK4Solver`.
  `FractionalSolver(method='abm' | 'l1' | 'grunwald-letnikov', dt, method_params)` replaces `CaputoSolver`,
  `ConvolutionSolver`, `FractionalABMSolver`, `L1Solver`, and `GrunwaldLetnikovSolver`, with `memory` in
  `method_params` of `'l1'` and `'grunwald-letnikov'`. `RungeKuttaSolver(method='euler' | 'rk4' | 'ssprk', dt,
  method_params)` replaces `EulerSolver`, `RK4Solver`, and `SSPRKSolver`, with `order` and `cfl` in `method_params`
  of `'ssprk'`. `SymplecticSolver(order=2 | 4, dt)` replaces `VelocityVerletSolver` and `Yoshida4Solver`.
  `OptimalControlSolver(method='collocation' | 'pontryagin', objective, terminal, sense, max_iterations,
  method_params)` replaces `CollocationSolver` and `PontryaginSolver`. The settings of collocation are `nodes`,
  `scheme`, `optimizer`, and `tolerance`, and those of Pontryagin are `nodes`, `relaxation`, and `tolerance`, since
  the two methods take other defaults for the number of nodes and the tolerance. The `method` of collocation, the
  method of `scipy.optimize.minimize`, became the setting `optimizer`, because `method` now names the approach. The
  default methods are the ones `'auto'` picked before, Euler-Maruyama, ABM, RK4, and collocation, so
  `DEFAULT_SOLVERS` still maps each form to a class and the runtime picks `OptimalControlSolver()` for an objective in
  continuous time. `SplitSolver` defaults to `'imex-euler'`, `SymplecticSolver` to order 2, velocity Verlet, and a
  `RungeKuttaSolver` keeps the step `1e-3` of Euler and RK4, so a call site of `SSPRKSolver()` became
  `RungeKuttaSolver(method='ssprk', dt=0.01)` to keep its step.
- **Checks and tags of the methods (8.3.2).** A solver with methods lists them in the private class attribute
  `_methods`, from each method to the defaults of its settings, as scikit-learn lists `_parameter_constraints`.
  `BaseSolver._check` refuses an unknown method, a `method_params` that is no dict, and a key the method does not
  take, naming the solver and the parameter, and `_get_method_params` returns the defaults updated by
  `method_params`. Each solver then checks the values of its settings, such as the order of `'ssprk'`. The tags are
  those of the method, narrowed where the old classes differed: Euler-Maruyama fires jumps and renewals, Heun runs
  linear programs, Milstein runs diagonal noise only, Euler runs systems without space, RK4 fires renewals and runs
  bilinear laws, constraints, jumps, and linear programs, the strong stability preserving steps run no events, and
  collocation runs no boundary laws and no space. A `TagError` names a solver with methods with its method, such as
  `SDESolver(method='milstein')`, and the advice of the simulation, the solver page of the documentation, and the
  common check suite go through every method. The numerics are unchanged, and every check of a step that only some
  variants made, such as a positive `dt`, now holds for every method.
- **Monte Carlo (8.3.2).** `MonteCarloSolver` was `LatticeSolver` with other tags and the same stepping, so it became
  part of `LatticeSolver` with no option: `LatticeSolver` solves the forms lattice dynamics and Monte Carlo sampling
  and runs sampling laws besides its own. An option that only narrowed the tags would be a second way to say the same.
- **Fractional noise (8.3.2).** `FractionalEulerMaruyamaSolver` stays its own solver. It solves stochastic
  differential equations of integer order driven by fractional noise, not fractional derivatives, takes its own
  settings `horizon` and `max_increments`, and draws all its increments up front, so it shares neither the problem nor
  the stepping of `FractionalSolver`.
- **Intermediate bases (8.3.2).** `BaseObjectiveSolver` held one method only, so it is gone: its
  `_get_objective_function` is a private method of `Solver`, the common base of `MinimizeSolver`,
  `GradientFlowSolver`, and `MetropolisSolver`, which now derive from `Solver`. `Solver` stays, since it is not a
  middle layer: it holds what every problem of the general compiler needs besides its laws, the events, renewals,
  delays, boundary laws, warm up, and stability warning that about twenty solvers share, while `BaseSolver` also
  serves the solvers of rewriting, operators, and learning, whose problems have none of these.
- **Compile passes in the compile package (8.3.4, T6).** The modules of `compile/passes` moved into `compile`, and the
  subpackage is gone. No import contract named it. `MemberShiftPass` joined `MemberLowering` in `_members.py`, the one
  module name both held.
- **Engine laws private (8.3.4, T5).** `_BilinearLaw`, `_AlgebraicLaw`, `_ArrayUpdateLaw`, `_FluxLaw`,
  `_RelaxationLaw`, and `_RenewalLaw` live in `compile/_laws.py` beside the tuples that group them, and `BilinearLaw`
  left `engine/problems`. Their `_get_tags` hooks are unchanged, so the common check suite still finds them through
  `BaseLaw`. Their docstrings lost the examples, which named a private class, and their tests live in
  `tests/core/engine/compile/test_laws.py`.
- **One pass per step (8.3.4, T6).** `JacobianPass(form=...)` derives the Jacobian with `'rates'`, adds the terms of
  fields with `'fields'`, and drops it for encounters with `'encounters'`. `ExtendProblemPass(form=...)` adds the
  encounters, the flows, the topology, the fields, or the fractional rows to the problem, in place of five passes.
  `SetApartPass(laws=...)` sets renewal laws or the rules of agents apart. Each option keeps the reads and writes of the
  pass it replaces, and `PASSES` now holds instances at the same places, so the order and the results of the compile
  are those of before. `PassCompiler` clones them as it cloned the passes it built. `ExpandFlowsPass` and
  `LowerFlowsPass` stay two passes, since one turns flows into laws before the kernels and the other checks the
  conserved quantities and builds the network after them, on other fields. They joined `TransferLowering` in
  `_flows.py`. `SplitRequestsPass`, `MaskRequestsPass`, and `RequestJumpsPass` also stay apart, since they set update
  requests apart, silence the free rows of a growing group, and replace jumps that request changes, three operations
  on three fields, and they share the module `_requests.py`. The compile package went from 84 Python files to 66.
- **One search (8.3.4, T7).** `NeighborSearch(method=...)` in `problems/_neighbor_search.py` replaces `StaticSearch`,
  `EdgeRowSearch`, `MetricSearch`, `EdgeSearch`, and `PairSearch` with `'static'`, `'edge_rows'`, `'metric'`,
  `'edges'`, and `'pairs'`, each method running the code of its class unchanged. The settings of the methods are
  keywords of the class, not a `method_params` dict, since the backends and the printers read them as typed
  attributes, and the class is an engine record users never write. `pairs_` is always the triple of row starts,
  neighbours, and edges, with `None` edges for `'edges'` and `'pairs'`, and the law kernel reads its first two items.
  `size` also gives the number of edges of `'edges'`, which a property gave before. The type aliases `NeighborSearch`
  and `PairsSearch` are gone. `BaseSearch` stays the public base of searches.
- **Engine records (8.3.4, T8).** `KineticProblem` differed from `Problem` only by its encounters, so it is gone and
  `Problem.encounters` holds them, empty for other systems. `KineticSolver` reads the field. `_TooDenseError` joined
  `_jacobian_kernel.py`, its one reader. `BaseRecord` joined the bases in `problems/_base.py` and `LoopTerm` joined
  `TransferNetwork` in `_transfer_network.py`. Both stay public, since solvers hand records back in `events_` and a
  transfer network, a field of `Problem`, holds loop terms that the analysis of loops reads. `RunState`, `Partition`,
  `LinearTerm`, and `DiffusiveLimit` stay public in their modules, since solvers read them: every kernel and solver
  runs at a `RunState`, co-simulation reads `Problem.partitions`, the splitting solvers `Problem.linear`, and the SSPRK
  solver `Problem.diffusive_limits`. `_steps.py` stays, since it holds no record but `step_count`, which the solvers
  and the generated Numba loops share by its module path. No record became private beyond `_TooDenseError`, which
  already was. The engine went from 241 to 214 Python files.
- **Small modules (8.3.4, T9).** `Member`, `Period`, `Quantity`, and `Tensor` live in `elements/_markers.py`. `_State`,
  `_Parameter`, and `_DeclaredVariable` live in `components/_declared_variable.py`, which also holds the alias
  `_Declaration` that `_role_binding.py` held, so the merged module and `RoleBinding` import each other no more. The
  ordered rate and noise laws joined `_rate.py` and `_noise.py`, the three reductions `laws/_reduction.py`, and
  `SignatureResult` joined `_signatures.py`. The mirrored tests merged the same way.
- **Time as a string option (8.3.3, T3).** The private `_ContinuousTime`, `_DiscreteTime`, `_StaticTime`, and their
  base `_BaseTime` are gone, with no time class in their place. The composite takes `time='continuous'`,
  `'discrete'`, `'static'`, or `None` to infer it, checks it against `TimeTag` in `_check`, and gives it as its time
  tag. The classes differed only by their tag and a schedule that nothing read, and no public path builds a composite
  with a time, so a class would have been a component that holds one string. The compile passes compare strings, and
  the tag kind `'time'` goes with the classes.
- **Neighbourhoods as one class (8.3.3, T4).** The six classes become one public `Neighborhood(kind, kind_params=None,
  *, label='neighborhood')` with the kinds `'radius'`, `'nearest'`, `'delaunay'`, `'adjacency'`, `'coface'`, and
  `'lattice'`. The module constant `KINDS` maps each kind to the defaults of its settings, as `RULES` does for the
  matching, and `kind_params` holds the settings as `metric_params` does in scikit-learn. The kind has no default, so
  the repr always names it. The owners keep taking a neighbourhood object, `neighborhood=`, `over=`, and `within=`,
  since a reduction, a law, a space, and an interaction all take one and a field writes its own neighbourhood on
  `BaseNeighborhood`, such as the memory sets of the automata. A `neighborhood=` string with `neighborhood_params` on
  every owner would have doubled the arguments of each and needed a second way for those custom neighbourhoods. The
  machinery reads a setting through the private `_get_setting`, and a kind check is
  `isinstance(over, Neighborhood) and over.kind == 'radius'`. A neighbourhood still derives from `BaseComponent`, for
  `get_params`, `set_params`, `clone`, nested parameters such as `law__neighborhood__kind_params`, and the check at
  `prepare`. Its label is read only by error messages. It stays, since `BaseComponent` requires and checks a label,
  and dropping it would need a base without one, a change of the base outside this task.
- **Private configuration (8.3.3, C2, C5).** `_law_classes` on 495 classes, `_draws` on 90, `_reports` on 33,
  `_numeric_options` on 16, `_reparameterized` on 2, and the model constants `_food`, `_happiness_mark`,
  `_distress_mark`, and `_attendance` are private and read by the machinery as scikit-learn reads
  `_parameter_constraints`. An element is drawn as `_get_visual` returns, by default its `_visual` on 205 classes, and
  `RerunObserver(visuals=)` stays the override of one run. `visual` left the reserved names of the state inference,
  the import of system dynamics, and the members of a replicate. The guide reads the law kinds an interaction returns
  from `get_tags`, the one public surface, and the doctests that showed a model constant show a parameter instead.
- **TrajectoryResult (7.3.2.1, S3).** `Trajectory` becomes the frozen dataclass `TrajectoryResult` of
  `engine/runtime`, with no alias. Its fields are its constructor arguments, `problem`, `times`, `states` and
  `parameters`, then the keyword fields `agents`, `reporters`, `observables`, `events`, `structures`, `draws` and
  `log_probability`. Its reading methods stay, `get_values`, `get_member`, `get_agents`, `get_agent_locations`,
  `get_lattice`, `get_network` and `get_structure`, with the property `names`, since they compute views of the stored
  frames and removing them would change every user call. This conflicts with S3, which asks for results of plain data
  with no methods and no compiled problems or private records: the result keeps the methods, the compiled `problem`
  that they read, and the private `_DrawLog` in `draws`. The conflict is the user's to settle. The class name replaced
  `Trajectory` by word, so prose about a trajectory, the glossary entry and `mdtraj.Trajectory` are unchanged.
- **Values of the solver contract (7.3.2.1).** `Step` and `StructureState` move to `core/types.py`, and the solvers
  export no record. `AgentView` and `SystemView` stay in `engine/solvers/_mesa.py`, which conflicts with the answer
  after 8.3.8. Both views read the internals of `MesaSolver`, call its static methods, read Mesa and Shapely spaces,
  and draw through `DrawKernel` and `_Draw` of `engine/problems`, while `core/types.py` sits below the components and
  the engine in the import layers. Moving them would break the layers contract, so they stay, and `SOLVER_ROOTS` keeps
  them beside `BaseSolver` until the user decides. The rules of agents keep reading them through
  `AgentViewProtocol` and `SystemViewProtocol` of `components/types.py`.
- **Engine names read across packages (7.3.2.1).** The private engine names that analysis, experiments, `core/systems`
  and `skcomplex.systems` imported get a public name in the engine package that builds them, or the reader stops
  needing them.
  - Public in `engine/problems`: `CompositeSystem` (was `_CompositeSystem`, with the alias `_Composite` of the
    compilers removed), `DeclaredElement`, `GroupElement`, `FieldElement` and `CascadeRecord`. The analyses test them
    with `isinstance` and `core/systems` and the replication build them, so they are read as types.
  - `EventRecord` (was `_EventRecord` of `solvers/_base.py`) moves to `problems/_event_kernel.py` beside the event
    kernel and `BaseRecord`, since a public record in the solvers would break the rule that they hold only solvers.
  - Public in `engine/compile`: `LocalRuleLaw`, `LinearRule`, `TableRule`, `TotalisticRule` and
    `OuterTotalisticRule`, which the analysis of automata dispatches on by type.
  - `_Read` stays private: the expansion of groups reads the weights of a reduction through the public
    `ReductionKernel.get_weight_matrix` in place of its own copy of that logic.
  - `_Variable` stays private: the replication passes the state a companion follows as plain data.
  - `_OperatorFunction` of `components/laws/utils` stays private, as the rule of symbolic functions asks. The symbolic
    analysis defines `_CaputoFunction` and `_MittagLefflerFunction` on Sage's `BuiltinFunction` with an `__init__` of
    no argument, the Sage idiom that pickles them without the `copyreg` reduction of `_OperatorFunction`.
  - `check_no_package_imports_a_private_name_of_another` covers the whole of `skcomplex.core` and `skcomplex.systems`,
    and reports no finding. Private method calls across packages, such as `PassCompiler()._get_declared_system`, are
    attribute reads the check does not cover, and remain for wave 4.
- **Scoring (7.3.2.3, W3).** `sweep`, `ensemble` and `compare_scenarios` take `scoring`, a dict of scorers by name as
  `scoring` of `cross_validate`, in place of `analyses=`, `outputs=` and `warmup=`. A scorer is the path of a state or
  an observable, whose last value it gives, as scikit-learn names its scorers by string, or a function of a trajectory.
  `None` scores the last value of every observable, or of every state when the system declares none. `sensitivity`
  takes one scorer, as `validation_curve` does, and `virtual_population` a dict whose names its constraints and target
  read. `bind_analysis` stays in the analysis for its other readers, and an experiment that needs an analysis writes
  a scorer that calls it and returns the fields it wants, so no result stores the echoed input or a compiled problem.
- **Dict result (7.3.2.3, S3).** `ExperimentResult` and `_RunResult` are gone. The three experiments return a dict
  with one entry per run in every value, as `cross_validate` returns: `params`, the rows, `param_<name>` per name of
  the rows, `scenario`, `replicate`, `random_state`, the seed of the run, and `score_<name>` per scorer. Numbers stack
  into a vector, arrays of one shape into one row per run, and other values into an object vector. The summaries,
  ensembles on common times and frames of the old methods are written with pandas or NumPy on this dict.
- **No solver or observables (7.3.2.3, W3).** No experiment takes `solver=` or `observables=`. The system carries them,
  through `set_params(solver=...)` or its parameter `observables`, and a ready-made system that does not take
  `observables` yet records them through its prepared `system_` until wave 3 gives it the parameter.
- **One seeding scheme (7.3.2.3, W3, R2).** Every experiment spawns its seeds from `np.random.SeedSequence(random_state)`
  through the one helper `get_seeds` of `experiments/_utils.py`. A run of `sweep`, `ensemble` and `compare_scenarios`
  takes the seed of its replicate, shared by every row and scenario of the replicate, so rows differ only through their
  values as scenarios did before. The seed becomes the parameter `random_state` of a system that takes one, seeding its
  build and its run, unless the row sets `random_state` itself. A system that does not take `random_state` yet receives
  the seed through the private `BaseSystem._simulate` of `simulate_system`, until wave 3 gives every system the
  parameter. Runs of one structure, the source, the parameters and the seed, still share one prepared system, so a
  sweep of dotted paths prepares once per replicate. Calibration fixes the seeds of its replicates once per call, so
  the loss stays smooth also for `random_state=None`, and seeds Optuna, numpyro and its predictive check from the same
  spawn.
- **No global state (7.3.2.3, W3).** `calibrate` and `identifiability` no longer seed NumPy's global generator nor set
  the levels of the loggers of Optuna, pyabc and pyPESTO. The profile of `identifiability` draws its start points from
  its seed and gives them to pyPESTO as `x_guesses`, so it stays reproducible. pyabc draws its particles from NumPy's
  global generator and takes no seed, so ABC-SMC repeats only when the user seeds NumPy, and Optuna logs every trial
  until the user lowers its verbosity, both said in the docstring of `calibrate`.
- **One executor (7.3.2.3, W3).** `map_calls` of `experiments/_utils.py` is the one executor helper, with the message
  for broken process pools, and every experiment that runs many calls goes through it. `calibrate` gained `executor`,
  which runs the replicates of every evaluation and the draws of the predictive check.
- **Methods with settings (7.3.2.3, S5).** The settings that only one method of an experiment reads moved to
  `method_params`, checked by `get_method_params`, which names an unknown setting and the settings of the method.
  `calibrate`: `'local'` takes `initial`, `'global'` `n_trials`, `'abc_smc'` `n_samples`, `max_simulations` and
  `summary`, `'mcmc'` `n_samples` and `n_chains`, and `'variational'` `n_samples` and `n_steps`, so `budget`, which
  counted three different things, is gone. `identifiability`: the profile takes `level` and `n_starts`, the refits
  `noise` and `n_copies`. `sensitivity`: Morris takes `n_trajectories` and Sobol `n_samples`. `posterior_coverage` and
  `calibrate_individuals` pass `method_params` to `calibrate`.
- **Metrics of calibration (7.3.2.3, W3).** `CalibrationResult` holds `scores`, a dict, in place of `r2`, `rmse`,
  `mae` and `mape`, and `calibrate(scoring=...)` takes metrics of the observed and simulated values by name, by default
  `r2_score`, `root_mean_squared_error`, `mean_absolute_error` and `mean_absolute_percentage_error` of scikit-learn.
  The MAPE is therefore a fraction, not a percent, and counts zero data points through the epsilon of scikit-learn.
- **Tags at entry (7.3.2.3).** `compare_scenarios`, `posterior_coverage`, `identifiability`, `virtual_population` and
  `calibrate_individuals` now carry their tags and call the entry check too, as the other experiments do.
- **Left open (7.3.2.3).** `verbose` of W3 is not added: the lint rule T20 forbids `print` in the library and a logger
  at the INFO level shows nothing by default, so the user should choose between them. Splitters of scikit-learn are
  not taken yet, since no experiment splits data except the held-out share of the fitting analyses. The identification
  experiment of W4 is not built, see the report of 7.3.2.3: the design names it in one line, the three fitting
  analyses return results of different fields, which S4 forbids folding into one union result, and the analysis agent
  of 7.3.2.2 edits the same modules in parallel.
- **Identification experiment (7.3.2.3, W4).** `identify(data, *, method='sindy', method_params=None, variables=None,
  scoring=None, validation=0.2, dt=1.0, label='surrogate', random_state=None, verbose=0)` of
  `experiments/_identify.py` replaces `sparse_identification`, `mode_decomposition` and `reservoir`, whose logic moved
  there as private functions, with `_SurrogateElement` and `_ReservoirStep` as private classes. The flat keywords are
  those every method reads or that select the data, and the rest are `method_params`: `'sindy'` takes `degree`,
  `threshold` and `alpha`, `'dmd'` takes `rank`, `dictionary` and `inputs`, and `'reservoir'` takes `kind`, `delay`,
  `order`, `units`, `spectral_radius`, `leak`, `input_scaling`, `ridge`, `standardize` and `warmup`. Every method gives
  an honest `System` of one element and one interaction with the fitted laws, rate laws for SINDy and DMD and an update
  law that calls the reservoir map for the reservoir, so no model needed faking.
  - The result is a dict, as `cross_validate` returns: `system`, `labels`, `states`, `score_<name>`, and the fitted
    values of the method as plain entries, `features` and `coefficients` for SINDy, `eigenvalues`, `modes`,
    `amplitudes`, `generator`, `input_generator`, `operator`, `input_matrix`, `dictionary` and `inputs` for DMD, and the
    fitted ReservoirPy `node` and `readout` with `mean` and `scale` for the reservoir. The keys differ by method, as the
    keys of `cross_validate` differ by its options, since S4 forbids one union result. The systems
    `koopman_model_predictive_control` and `next_generation_reservoir` read these entries.
  - Scoring follows `calibrate`: `scoring` is a dict of metrics of the observed and predicted values by name, checked by
    the shared `get_metrics` of `experiments/_utils.py`, which `calibrate` now uses too. The scores are those of the
    one-step predictions on the samples `validation` holds out at the end of every run, the rates for SINDy and the
    changes over one sample for DMD and the reservoir, NaN when no sample is held out. The defaults are `r2`, `rmse` and
    `mae`, without the `mape` of `calibrate`, since rates and changes cross zero.
  - Gone with the old results: `horizon` and `forecast` (a forecast is a run of `system`, from `initial_state` for SINDy
    and DMD, which start at the first sample, and from its start for the reservoir, which starts at the last),
    `training_error` and `validation_error` (the scores replace them), and the echoes `samples`, `last_state`, `dt` and
    `step`. Errors are `ValidationError`, as for the other experiments, in place of `AnalysisError`. The seed of the
    echo state network comes from `get_seeds(random_state, 1)` and defaults to fresh entropy, not 0.
  - The experiment reads its data itself, since the readers of the analyses are private to that package: a trajectory,
    an array, or a list of them or a 3-D array. Without `variables`, a trajectory gives its scalar states, as
    `calibrate` reads a trajectory, not its observables and reporters first as the analysis reader did. An array whose
    columns differ in number from `variables` raises an error. The experiment carries its tags and checks the system
    behind every trajectory with `check_compatible`, as the analyses checked their source.
  - `Run`, `Runs`, `Metric` and `ReservoirNodeProtocol` moved to `experiments/types.py`, beside their one consumer, and
    `_Samples`, `_read_samples`, `_runs_of` and `RUNS_DIMENSIONS` left `analysis/_base.py`.
  - `NextGenerationReservoirSystem` loses `result=`, which took a `ReservoirResult`: it fits through `identify` with
    its own settings, reads the lags from its `delay` and its own series, and its tests compare its forecast with a run
    of the system `identify` returns. The private `_PredictiveProblem` of the Koopman system takes the operator, the
    input matrix and the dictionary in place of the whole result.
- **No bind_analysis (7.3.2.3, W3).** Scorers replace it, so it is gone. `applicable_analyses` binds the kinds with
  `functools.partial`, as do the examples of `surrogate_test`, the guide, and `tca_labelling_analysis`.
- **verbose (7.3.2.3, W3).** Every experiment takes `verbose=0` and runs inside `set_verbosity` of
  `experiments/_utils.py`, which sets the level of the `skcomplex` logger for the call, WARNING for 0, INFO for 1 and
  DEBUG for 2 or more, adds a handler to standard error only when the logger has none, and restores the level and
  removes its handler afterwards. `map_calls` logs `k of n calls done.` as every call finishes, at INFO by default. The
  runs of every evaluation of `calibrate` log at DEBUG, since an optimiser makes hundreds of them, and `calibrate` logs
  one INFO line of what it fits. `identify` logs what it fits and every score. The experiments that call others,
  `posterior_coverage`, `identifiability`, `calibrate_individuals` and `virtual_population`, pass `verbose` on, so a
  nested call on threads keeps the level of the outer one.
- **MCMC demo (7.3.2.3).** The demo of the calibration guide runs two chains of 200 draws, about 27 s on one thread,
  where one chain of 100 did not converge. Every split R-hat lies within 0.01 of 1 and `success` is true. One chain of
  300 or 500 draws left some R-hat above 1.03, so the second chain is what converges.
- **Orbit diagram prose (7.3.2.3).** `periods` holds the period of every orbit, not the count of distinct values, so
  the guide now says that the lynx at the capacity 2000 do not repeat within the 20 kept years, a period of 0, and the
  docstring of `OrbitDiagramResult` says so too.
- **Specs of identification (7.3.2.3).** The base-interfaces delta renames "Surrogates are analysis functions" to
  "Surrogates are identified by an experiment", the data-driven-dynamics delta states every requirement through
  `identify` and adds the held-out scores, the model-library delta renames the requirement of the next-generation
  reservoir to read the identified readout, keeping the name of its scenario, which `openspec validate` requires, and a
  new declared-state-elements delta names `identify` in place of `sparse_identification`.
- **Kind settings (7.3.2.2, S5).** Every analysis with kinds takes `kind=..., kind_params=None`, and its module constant
  `KINDS` maps every kind to the defaults of the settings it reads, as `Neighborhood` does. The private
  `_get_kind_params` of `analysis/_base.py` checks the kind and the keys and merges the given settings over the
  defaults, and `_check_settings` with `_is_changed` is gone. A keyword stays flat when every kind reads it, when it
  selects the data (`variables`, `group`, the attribute read), or when it is `random_state`. Everything else, `dt`
  included, goes in `kind_params`. Analyses without kinds keep flat keywords, as scikit-learn functions do.
  `cell_complex` and `elementary_modes` take a `kind_params` with empty defaults for one shape, and `rolling`, whose
  kinds read no setting of their own, takes none.
- **Selectors (7.3.2.2, N1).** `fit_law(law=)` becomes `kind`, and the backbone of `correlation_network` becomes its
  `kind` (`'significance'`, `'spanning-tree'`, `'disparity'`), since both choose what is computed. The redundancy of
  `partial_information` and the rule of `coarse_grain` become `method`, since the output keeps its shape. The
  estimators of `information`, `local_information` and `emergence` become `method`, and the search of `emergence`'s
  causal kind too. The centrality of `network_measures` is `kind_params['centrality']`, and the Katz attenuation
  `kind_params['attenuation']`, since `alpha` means significance. The symbols of `information` are a variant with
  settings, so they follow S5 as `symbols` with `symbols_params`, defaults in `SYMBOLS`. The ordinal patterns of the
  permutation entropy keep `kind_params['measure']`, a setting of that kind.
- **Names (7.3.2.2, N1).** Counts: `n_resamples` (bootstrap and resamples), `n_candidates`, `n_simulations`,
  `n_clones` (the cloning population), `n_samples`, `n_surrogates`, `n_tries`, `n_steps`, `n_sweeps`, `n_neighbors`
  (the `k` of neighbour estimators), `n_tail`, `n_transient` (the periods of a stroboscopic transient, split from the
  Poincaré `transient`, a time), and `n_bins` where only a count is meant. `bins` stays where numpy takes a count or
  the edges, and replaces the edge settings `ratios` of `data_collapse` and `edges` of the Ulam kind of `ergodicity`.
  Significance is `alpha`, confidence `confidence_level`. `random_state` defaults to `None` everywhere, and the docs
  and tests that leaned on the seed 0 pass it. The control values of `data_collapse` and `scaling` are
  `control_values`, and `parameters` keeps meaning system values that override a system's own. `frames` as a bool is
  `per_frame`, `scaling(points=)` is `as_points`, `SignatureResult.points` is `scatter`, `elementary_modes(normalize=)`
  naming a variable is `scale_to`, `loops(at=)` holding a state vector is `kind_params['state']`, and the level of
  `passage` is `threshold` in every kind. Options use hyphens only, such as `'williams-beer'`, `'girvan-newman'`,
  `'truncated-power-law'`, also as the keys of `FitLawResult.comparisons`.
- **Plain results (7.3.2.2, S3).** Results drop the echoed inputs (`values` read back in about 25 results, the
  positions, graphs, frames, snapshots and samples read), the compiled problems, the input systems, and the private
  records, `SignaturesResult` its `_Snapshots`, `_JumpPath` and `_Series` included. The methods of `StabilityResult`
  are gone. Their helpers became static methods of the private record `_Dynamics`, since the conventions flag a
  module function that a class of another module reads. `InvariantsResult` keeps `namespace`, the Sage symbols that
  `express`, `poisson_brackets` and `noether` take, and gains `derivatives` and `parameters` in place of `dynamics`.
  `AlignmentResult.vectors` stays although it echoes the velocities, since `kinetic_temperature` reads the velocities
  of agents only through it and no public reader of them exists. `EventsResult` gains `activity`, which `values`
  carried. The systems results built from the echo, `CracklingNoiseResult`, `SusceptibilityResult` and
  `EarlyWarningResult`, drop it too.
- **Trimmed unions (7.3.2.2, S4).** Union results lose their echoes and the fields that are trivial functions of
  others: `spectral_radius`, `algebraic_connectivity` and `mean_degree` of `NetworkMeasuresResult`, `wavenumber` of
  `DomainsResult`, `distances`, `lengths` and `basins` of `AutomatonResult`, and `largest_exponent`, merged into
  `exponents`, of `LyapunovResult`. `micro_information` of `EmergenceResult` merges into `information`. Fields that
  hold distinct quantities stay rather than merge into a generic `statistic`, and no result is split. `nodes` and
  `edges` of the network measures are `n_nodes` and `n_edges`.
- **Left out of 7.3.2.2.** `sparse_identification`, `mode_decomposition` and `reservoir` are left to the identification
  experiment of W4 in 7.3.2.3. `section(solver=)` stays, since W3 drops `solver=` from the experiments only.
  `NetworkSnapshotResult.get_graph` of the engine, `noether(samples=)` and
  `NetworkStructureAnalysisSystem(null_samples=)` of the systems, and the private `_check_settings` of the quantum
  measures are left to their waves.

### Duplicates across packages (decided by the user, 2026-11-29)

The user's rules: follow the scikit-learn way, and put a part in the core when it is useful for other current or
future cases.

- `FreeFlightInteraction` had two identical copies, in `nonlinear_oscillators` and `mechanics`. It becomes one class in
  `systems/physics/common/particles`, the shared package of the field, and the old exports are dropped.
- The mechanics module copied the private core helpers that find a state by its path and turn an observable into a
  formula of the states, since a field may not import private core names. Reading an observable as a formula of a
  system's states serves every field that analyses a symbolic system, so it becomes one public core function in
  `core/analysis`, named by its operation. Results stay plain data with no helper methods, as in scikit-learn.
- `early_warning` copied the private core trend of a rolling statistic for its spectral reddening, the only one of its
  four indicators that `rolling` did not compute. Reddening is an early-warning indicator of critical transitions
  in climate, ecology, finance and medicine (Dakos et al. 2012), so `rolling` gains the kind `'reddening'`, and
  `early_warning` reads all four trends from `rolling`.
- **Free flight.** `FreeFlightInteraction` lives in `systems/physics/common/particles/_free_flight.py` and keeps the
  docstring of the mechanics copy, which says why the particle moves along straight lines. `BilliardsSystem` and
  `CircularBilliardSystem` import it from `skcomplex.systems.physics.common.particles`, and neither
  `nonlinear_oscillators` nor `mechanics` exports it any more.
- **Expressions.** `express(namespace, expression)` of `skcomplex.core.analysis` replaces the private `_resolve` and
  `_evaluate` of the core and their copy in the mechanics family. An `Observable` gives its formula and a dotted or
  slashed path gives what it names, the symbol of a state, the vector of a vector state, or the namespace of an
  element, since the mechanics family reads the elements its roles name. It takes the namespace that `invariants`
  already builds, the `namespace` of `InvariantsResult`, so it compiles nothing again and the result gains no method.
  Its module declares the tags of a system, as the other symbolic analyses do, but it is not listed for discovery,
  since it reads a namespace and not a source. It serves the total population of an epidemic, the biomass of a food
  web, the money of an exchange economy, and the charge of a circuit, besides the brackets and charges of mechanics.
- **Reddening.** `rolling(kind='reddening')` computes the reddening that `early_warning` computed before, the ratio
  of the mean power of the lowest eighth of the frequencies of a window to that of the highest half, with the same
  numbers. `early_warning` reads its four indicators from `rolling`, so its copies of the trend and of the rolling
  windows are gone and `EarlyWarningResult` is unchanged. A window whose high frequencies carry no power gives `nan`
  as before, and the trend leaves it out as it leaves out the windows before the first full one.

- **No spec (task 7.3.5).** `BaseSpec` is gone, and every class that derived from it is a plain frozen dataclass with
  no base, or derives only from a base of values of its kind, `BaseLaw`, `BaseProblem`, `BaseRecord`, or
  `BaseStructure`, each itself a frozen dataclass with no base. No class or type alias of the library ends in `Spec`.
  The suffix renames of N2 are undone. The renames: `RoleSpec` to `RoleBinding`, `MatrixGroupSpec` to `MatrixGroup`,
  `PowerSeriesSpec` to `PowerSeries`, `TensorSpec` to `TensorEntries`, `SubshiftSpec` to `Subshift`, `EntrySpec` to
  `Entry`, `CallSpec` to `Call`, `FrameSpec` to `Frame`, `StepSpec` to `Step`, `StructureStateSpec` to
  `StructureState`, `SupportSpec` to `Support`, `IssueSpec` to `Issue`, `BaseProblemSpec` to `BaseProblem`,
  `ProblemSpec` to `Problem`, `OperatorProblemSpec` to `OperatorProblem`, `KineticProblemSpec` to `KineticProblem`,
  `LearningProblemSpec` to `LearningProblem`, `RewritingProblemSpec` to `RewritingProblem`, `BaseRecordSpec` to
  `BaseRecord`, `LoweredKernelsSpec` to `LoweredKernels`, `KernelSpec` to `KernelScope`, `RunStateSpec` to
  `RunState`, `CompiledElementSpec` to `CompiledElement`, `DiffusiveLimitSpec` to `DiffusiveLimit`, `LayoutSpec` to
  `Layout`, `LinearTermSpec` to `LinearTerm`, `LoopTermSpec` to `LoopTerm`, `PartitionSpec` to `Partition`,
  `ReferenceSpec` to `Reference`, `TransferNetworkSpec` to `TransferNetwork`, `StructureSpec` to `Structure`,
  `BaseStructureSpec`, `WordStructureSpec` and `PatchStructureSpec` to `BaseStructure`, `WordStructure` and
  `PatchStructure`, and the private `_CascadeRecordSpec`, `_RenewalRecordSpec` and `_EventRecordSpec` to
  `_CascadeRecord`, `_RenewalRecord` and `_EventRecord`. The pass `SpecsPass`, which builds the kernel scopes,
  becomes `ScopesPass`, and the private type alias `_Spec` of the declarations becomes `_Declaration`. Each module
  is renamed to match inside its package, such as `_role_spec.py` to `_role_binding.py`, and so is its test.
- **Names that differ from the plain one.** `RoleSpec` becomes `RoleBinding`, not `Role`, since `Role` is already the
  type alias of `skcomplex.core.types` that users annotate a role with, `target: Role`, and `components/base.py`
  maps that alias to `Annotated[str, RoleBinding()]`, so both names live in one module. `KernelSpec` becomes
  `KernelScope`, not `Kernel`, since the kernels are the classes that derive from `BaseKernel`, such as
  `EventKernel`, and this value is not one: it holds what the laws of one component read while they compile, the
  namespace, the references, the rows, and the bindings of the roles. `TensorSpec` becomes `TensorEntries`, since
  `Tensor` is the marker of a tensor value, and the class maps the free entries of a matrix of one symmetry to the
  full matrix and back. `PowerSeries` clashes with the class of Sage that its method `get_series_of` returns, so
  that module imports the Sage module `power_series_ring_element` and names the Sage class through it.
- **Call stays a class.** `CallSpec` becomes `Call` and not a plain callable, since it carries the arguments the
  function reads and the switches `relative`, `random`, and `vectorized`, which a bare function cannot hold, so one
  way stays one way.
- **Validation of former specs.** Every former spec with a `_check` keeps it as a private method, and its owner calls
  it from its own validation, as before: the compiler checks every law, the declarations check a `RoleBinding`, the
  state inference checks `Quantity`, `Period`, `Tensor`, and `Member`, the layout and field elements check a
  `TensorEntries`, the kernels pass checks a `Call`, the automata analysis checks a `Subshift`, the Wilson sampling
  checks its `MatrixGroup`, and the reading of a molecule checks its `Structure`. `BaseLaw` gains a `_check` of its
  own, which the laws chain with `super()._check()` as they chained to `BaseSpec`: it checks every `Call` the law
  holds as a field, so a relative call with arguments fails when the compiler checks the law, with the message the
  kernels pass gave.
- **Branches that named `BaseSpec`.** Each became a plain test of what it meant. The translation of the fields of a law
  into states, the choice of the arguments of an element that are its values, and the variants that a subclass
  handles test for a dataclass instance with `dataclasses.is_dataclass`, which every spec was. `_check_variant` takes
  the keyword `custom=True` in place of the kinds `(BaseSpec,)`, for the selection and replacement of
  `EvolutionInteraction`, the rules of `ChoiceInteraction` and `ImitationInteraction`, and the neighbours and mode of
  `TopplingInteraction`, and its message ends with "or a frozen dataclass that a subclass handles". The allowed
  values of an `Annotated` argument no longer exclude specs, since no spec ever defined `__contains__`.
- **Every package holds only its concept (8.3.7).** The laws package holds `BaseLaw` and the seven laws, with
  `utils`. The interactions package holds `BaseInteraction` and `Interaction`, the elements package `BaseElement` and
  `Element`, the spaces package the spaces, `Neighborhood` and their bases, and the components root `__init__.py`,
  `base.py`, `types.py` and the subpackages.
  - The values users write moved to `skcomplex.core.types`: `Member`, `Period`, `Quantity`, `Tensor`, `MatrixGroup`,
    `PowerSeries`, `Subshift`, `Call` and `Observable`, with `TENSOR_DIMENSIONS`. Their classes read `SymmetryKind` and
    `ValidationError`, so the bottom layer of the import contract split in two: `skcomplex.core.types` now sits above
    `skcomplex.core.enums | skcomplex.core.errors`, which import no module of the project. Sage and SciPy are third
    party, so `PowerSeries` and `MatrixGroup` fit the layer.
  - The private law forms went to the engine. `_LinearProgramLaw`, `_LinearObjective`, `_SampleLaw`, `_SiteObjective`,
    `_RuleLaw`, `_LocalRuleLaw` with its four rule records, `_OrderedRateLaw`, `_OrderedNoiseLaw` and `FlowTermLaw`,
    renamed `_FlowTermLaw` as a private engine record, live in `engine/compile/_laws.py`. `_BoundaryLaw` lives in
    `engine/problems/_lowered_kernels.py`, since the backends key their kernels by it and sit below the compile.
    `_Move` and `_Sampler` live in `engine/problems/_monte_carlo_kernel.py`, `_Draw` in
    `engine/problems/_draw_recorder.py`, `_TopologyRequest` in `engine/problems/_topology_kernel.py`, and the reduction
    records in `engine/compile/_compilation.py`, the lowest compile module every reader imports without a cycle.
  - The engine builds them from public fields. `BaseInteraction._get_laws_of` returns the public laws it states, a
    rule as the `UpdateLaw` itself, and `BasePass._get_laws_of(interaction, inputs)` turns them into the engine forms:
    rules through `_RuleLaw._get_rule_of`, flows through `_FlowTermLaw._get_terms`, orders through
    `_OrderedRateLaw._get_normalized`, and local rules through `_LocalRuleLaw._get_lowered`. The census, the operator
    compiler and the stability analysis call it. `UpdateLaw` no longer builds a local rule, so its `_get_value` runs
    no rule and `_check` leaves the rule to the engine. The function `draw` keeps a plain record of each draw in
    `DRAWS`, `draws_in` returns those records with their arguments and call, and the engine wraps them with
    `_Draw._get_all_in`. The finders of reductions, neighbourhoods and hyperedges return plain records the same way,
    wrapped by `_get_all_in` of the engine records. The defaults of a topology request live once in `REQUEST_PARAMS`
    of `laws/_base.py`, and `_TopologyRequest._get_request_of(law)` builds the request.
  - `_RealFunction`, the real function of time an interaction turns a real state into, moved to
    `laws/utils/_history.py` beside the derivatives and lags of states.
  - `Entry` and `TensorEntries` moved to `engine/problems`, which re-exports them for the systems, the analyses and the
    tests. The kind of a domain is needed by the components for their tags and by `Entry` for storing values, so it
    is one public function `get_domain_kind(domain, period=None)` in `core/_tags.py`, re-exported by `skcomplex.core`,
    since domain kinds are what `SystemTags.domains` hold.
  - `_FiniteVolumeScheme` moved to `engine/problems/_field_element.py`. `LatticeSpace` no longer builds it, and
    `_FieldElement` builds it from the plain `scheme` and `scheme_params` of the lattice. `_WienerProcess` moved to
    `engine/_utils.py`, beside `binding_of`, which builds it from the `WienerProcess` tuple.
  - The declaration records `_State`, `_Parameter` and `_RoleBinding`, renamed from `RoleBinding`, are private in
    `components/base.py`, and `_DeclaredVariable` became the plain tuple `(value, declaration)`. The engine, the
    analyses and the experiments read them through two public methods of `BaseComponent` that return plain data:
    the class method `get_declarations()` maps every annotated argument to a `Declaration`, a `TypedDict` of
    `core/types.py` with the `kind`, the `domain_tag` and the fields of the record, and `get_declared()` maps every
    variable declared from data to `(value, Declaration)`. The engine declares inferred states and parameters with
    the same plain tuples, and `base.py` alone builds records from them. `get_states()` returns declarations too.
    The `TypedDict` keeps the engine typed without casts, and it is a plain dict at run time.
  - `RequirementsResult` stays, as the result of the public method `get_requirements` of interactions. The tags hold
    law kinds and forms, not the roles of an interaction with the states it reads for its own values, nor the law
    classes the catalog checks with `isinstance`, so they do not cover it. It moved to `components/types.py`, the
    module of component types beside its builder, and its roles are `Declaration` dicts.
  - The convention check `check_concept_packages_hold_only_their_concept` reads the modules of `laws`, `interactions`,
    `elements` and `spaces` and fails on any class, private ones included, that is not the base of its package or a
    subclass of it through classes the package defines. `laws/utils` is excepted. At the components root it fails on
    any class that is not a `Base` class, except the declaration records of `base.py`, which the plan places there,
    and `types.py`, which holds the component types and protocols. The self-check plants a record in a laws module
    and a value class at the root and expects both named, and a rule law and a utils class not named.
  - The other packages were checked. Each engine package holds its concept with the records its classes read or hand
    back, defined beside them: the solvers with `Step`, `StructureState` and the views of the agent solver, which
    solvers hand back, and private helpers of one solver (`History`, `EventLocator`, `RenewalClock`), the backends,
    observers, clocks, translators and visuals, and the problems and compile packages with their records. The analyses
    hold functions with their results and private records, the experiments functions with their results, and
    `core/systems` holds `BaseSystem` and `System`. No fix inside a package or along the layers was needed.
  - For the user, not done since it needs a new package: the helpers `History`, `EventLocator` and `RenewalClock` are
    no solvers, and a package of solver helpers below `solvers`, or private names in their modules, would leave
    `solvers` with solvers and the records they hand back alone.
  - `TrainingInteraction` became the settings of `GradientDescentSolver`: the keyword arguments `system`, `trained`,
    `loss`, `data`, `optimizer`, `optimizer_params`, `batch_size`, `truncation` and `metrics`, stored unmodified and
    checked in `_check` with every check the interaction had, and a check that `system` names the nested system. A
    system trains when its `solver` has the learning form, so a system with `solver='auto'` never trains. The pass
    compiler asks the learning compiler whether the solver learns, and the learning compiler reads the settings once
    from `solver.get_params(deep=False)` into the private record `_Training` of its module. `LearningProblem` lost its
    `training` and `interaction` fields and gained `shape`. The optimizer settings are parameters of the learning
    problem named `solver.<setting>`, so a schedule `{'solver.learning_rate': f}` changes the learning rate between
    epochs as `<interaction label>.learning_rate` did, and the reporters are `solver/loss` and `solver/<metric>`. The
    class, its module and its test module are gone, and the Elman network, the guide pages and the gallery train
    through the solver with the same numbers.
- **The engine action is `apply` (8.3.6).** `BaseConfig.run` and every `run` of an engine class became `apply`, and
  the hook `_run` became `_apply`, with the same signature `apply(inputs, final=False)`. A scripted, word bound rename
  changed the definitions, the calls, the inspected signatures and the backticked mentions in src, tests, docs, the
  README and the constitution. The calls left as `run` belong to other libraries: the reservoirpy nodes in
  `analysis/_reservoirs.py`, the pyABC, NumPyro MCMC and SVI runs in `experiments/_calibration.py`, the HiGHS solver in
  `_linear_program_kernel.py`, PySD in a translator test, and the local function `run(x0, p, key)` that the JAX
  backend builds. `ReservoirNodeProtocol.run` stays, since it types a reservoirpy node. Local functions and test
  helpers named `run` or `_run`, the gallery command `run`, the helper `_run_stepper` of `Simulation`, and the word run
  in prose stay too. Two names would have shadowed the new verbs: the field operator kernel took its operator as
  `apply`, now `operator`, and the topology kernel had a helper `_apply`, now `_apply_fired`.
- **One public `get_declarations()` (8.3.8).** `get_declarations` became a method of an instance, which returns the
  declarations of the class followed by those the component makes from data, each a `Declaration` dict, and
  `get_declared()` is gone. The class part is the private classmethod `_get_class_declarations`, read once per class,
  which the engine reads when it holds only a class, such as `node.component_type`. The values come from
  `get_params`: the engine function `declared_value` reads a role from the binding, an engine declared element from
  `get_value`, and an interaction parameter from `get_params(deep=False)` as matrix entries. `own_declarations`
  tells the declarations made from data from those of the class.
- **`get_domain_kind` is private (8.3.8).** It became the private static method `SystemTags._get_domain_kind` in
  `core/_tags.py`, the tag class whose domains it names, and left the exports of `skcomplex.core`. Its two callers,
  the declaration records of the components and `Entry` of the engine, import only the public `SystemTags` and call
  the hook on it, as the engine already calls the private hooks of public classes. The test reads the kind through
  the public `domain_tag` of `get_declarations`.
- **Solver helpers are private (8.3.8).** `History` and `EventLocator` became `_History` and `_EventLocator` in
  `solvers/_base.py`, which `BaseSolver` and several solvers share, with `_EventRecord`, `RESTART` and `SEPARATION`,
  and `RenewalClock` became `_RenewalClock` in `solvers/_solver.py`, its one user. Their modules are gone, and their
  tests moved into `test_base.py` and `test_solver.py`. The concept check now covers `engine/solvers`: a public class
  there derives from `BaseSolver`, or is one of the values a solver reads, `Step`, `StructureState`, `AgentView` and
  `SystemView`, which stay until the user decides whether they move, and private helpers are aside.
- **No private imports across the core packages (8.3.8).** The Mesa solver imported `_DrawFunction` to call its
  `_get_arguments`, which nothing of the class used. That helper became the public function `get_draw_arguments` of
  `laws/utils/_draws.py`, which `draw` and the Mesa solver call, beside `draws_in` that the engine already reads. The
  census pass imported `_OperatorFunction`, and now calls the public `is_library_operator` of `_operators.py`. The new
  check `check_no_package_imports_a_private_name_of_another`, with its self check, fails when a module of the
  components or the engine imports a private name from another subpackage of `skcomplex.core`. It missed the Mesa
  import before because no check looked at it: import-linter only forbids `skcomplex.systems` from the private
  modules of the core, and the constitution counts a package and its subpackages as one, so all of `skcomplex.core`
  was one package. Analysis, experiments and the core systems still import private names of the engine, such as
  `_CompositeSystem`, `_DeclaredElement` and `_EventRecord`, so the check covers the components and the engine only
  until those are given public names.
- **Observables of three kinetic systems.** `BoltzmannEquationSystem`, `EnskogSystem` and `BertinDrozGregoireSystem`
  take `observables=()` as earlier waves gave it to other systems, so their gallery examples set it with `set_params`.
- **References and topics (7.3.3, C4).** Every ready-made system lists its references in a References section of its
  docstring, after the arguments and before the examples, one item `- Author Year` per line, and has no attribute
  `references`. Its topics are the private class attribute `_topics`, which marks a system class for `all_systems`
  and for the conventions. The catalog pages and the gallery read the references through `system_references` of
  `docs/gallery_tools`, which parses the section, and the topics from `_topics`. A script moved them, and the module
  constants that held only references went.
- **Shared hooks (7.3.3, S6).** The core declares no hook of an interaction, so the core did not change. The hooks
  of the general and common interactions that other modules override or call, `act` of `PolicyRuleInteraction`,
  `react` of `ReactionInteraction`, `choose` of `ChoiceInteraction`, `match` of `MatchingInteraction`, and `trade`,
  `transfer` and `report_trades` of `ExchangeInteraction`, became private with every override, by script. A subclass
  customises an interaction by overriding the private hook. A rule given as a parameter stays only on a class meant to
  be used without a subclass, as `PolicyRuleInteraction(rule=...)`.
- **Shared renames (7.3.3, N1).** `relax(max_iterations=)`, its record and the cascade kernel, and
  `OptimalControlSolver(max_iterations=)` take `max_iter`, as scikit-learn does. `pulse_train(count=)` takes
  `n_pulses` and `periodic_guard(count=)` takes `n_crossings`, which systems of biology, engineering and physics call.
- **Run settings check (7.3.3, C1 and R3).** `BaseSystem` takes `random_state`, `until`, `dt`, `observables` and
  `invariants`, and `simulate` reads them, so a ready-made system passes them to `super().__init__` with its tuned
  values as defaults, as the test system `SettingsMeadowSystem` shows. The check
  `check_systems_take_run_settings_as_parameters` reports every class attribute `until`, `dt`, `observables` or
  `invariants` of a class named `...System` under `skcomplex.systems`. It reports 730 systems in 1452 places when
  wave 3 starts, and fails until the field agents clear it. The fallback of `BaseSystem` to these class attributes,
  `_get_end`, `_get_dt`, `_get_invariants` and the class defaults, goes last, after the check passes.
- **Wave 3 plan.** Four field agents work in parallel, each on its own fields: biology, physics, economics with
  chemistry, and social, engineering, computer science, mathematics and general. Each applies to the systems of its
  fields, with their tests, gallery examples and inventory entries:
  - R1, a `_check` for every string option and model parameter, with the checks of `_prepare` moved into it.
  - R2 and R3 with C1, every system taking `random_state=None`, `until`, `dt`, `observables` and `invariants` as
    keyword parameters passed to `super().__init__`, its class values as their defaults, and no such class attribute
    left. A system that hard codes a seed or a tuned solver in `_prepare`, or builds a graph of a hidden size, takes
    them as parameters. The order is the model parameters, then `label`, `random_state`, `until`, `dt`,
    `observables`, `invariants`, `solver` and `backend`.
  - S1, keyword only constructors, S7, the model parameters on interactions rather than elements, and S6, the
    other public methods of its interactions made private, about 80 names, none shared across fields.
  - B3, subclasses of the general systems and of `PolicyRuleInteraction` with only their own public parameters, such
    as the unused `rule` of the policy subclasses of economics.
  - S5, `stochastic` folded into the option of the reactions, in five biology modules and one chemistry module.
  - N1 in its fields, such as `n_*` for counts, `graph` for networks, `temperature`, and the `count` of
    `PulseInteraction` and `DosingInteraction`, which now pass `n_pulses` and `n_crossings` to the core.
  - W6, no subfield package re-exporting names of its `common` package, and W5, the pairs below.
  - B1 where its fields hold the bugs: the four tumour elements, `therapy` of `StemCellDifferentiationSystem` and
    `previous` of `FibonacciRabbitsSystem` for biology, and `previous` of `MultiplierAcceleratorSystem` for economics.
- **Pairs of the same model (W5).** Each pair lies in one field group, so no two agents share one.
  - Biology: `BoidsSystem` and `Boids3dSystem` in `collective_behaviour`, and `FitzhughNagumoSystem` of `physiology`
    with `FitzhughNagumoODESystem` of `neuroscience`, which crosses two subfields of biology. The merged class lives in
    one of the two existing modules, so no package moves.
  - Physics: `IsingSystem` and `GraphIsingSystem` in `statistical_mechanics`, `KuramotoSystem` and
    `KuramotoOnNetworksSystem` in `synchronization`, and `VanDerPolSystem` and `ForcedVanDerPolSystem` in
    `nonlinear_oscillators`.
  - Social: `VoterSystem` and `VoterVariantsSystem` in `opinion_dynamics`.
  - Candidates outside the accepted list, left for the user: `BrusselatorSystem` of `chemistry/pattern_formation`
    with `BrusselatorODESystem` of `chemistry/kinetics`, `KuramotoSystem` with `DelayedKuramotoSystem`, `SIRSystem`
    with `NetworkSIRSystem`, `RandomWalkSystem` of `mathematics/stochastic_processes` with `NetworkRandomWalkSystem` of
    `mathematics/networks`, and `SchellingSystem` with `StochasticSchellingSystem`, each within one group, and two that
    cross groups, `FractionalVanDerPolSystem` of mathematics with `VanDerPolSystem` of physics, and
    `CoupledRosslerSystem` of physics with `RosslerSystem` of mathematics.
- **Shared files in wave 3.** The field agents edit no file of `src/skcomplex/core`,
  `src/skcomplex/systems/_catalog.py`, `src/skcomplex/systems/__init__.py`, `src/skcomplex/systems/_extras.py`,
  `tests/conftest.py`, `tests/systems/conftest.py`, `tests/core`, `openspec/scripts`, `docs/gallery_tools`, the doc
  generators and hooks under `docs`, the README, or the pages of the user guide, whose words on `until` and `dt` as
  class attributes change with the fallback. Only the fourth agent edits `src/skcomplex/systems/general`, and each agent edits only the tables
  of its fields in `docs/overview/inventory.toml`. A change one of these files needs is reported, not made.
- **Number of members (7.3.3, second shared step).** `Element(size=)` became `n_members`, with its attribute, the
  reserved names of `Element`, of the state inference and of `identify`, and the convention check of reserved names. A
  script renamed the keyword in every call of an element class and in `super().__init__` of element classes, the
  argument of every element class that takes it, its use in their `__init__`, `self.size` in their methods, and the
  `size:` entry of their docstrings, in Python files, doctests and the code blocks of the guide and the specs. The
  engine group `GroupElement` and `FieldElement` take `n_members` and set `n_members_`, the record of compiled agents
  holds `n_members`, and the stock-and-flow translator writes `n_members`. The `size` of a system, such as the side of
  the lattice of `IsingSystem` or of the box of `VicsekSystem`, the `size` of hyperedges and of interactions, the
  `size_` of spaces and array sizes keep their name, and the private test helpers that pass a number of members keep
  their argument `size`.
- **Random state (7.3.3, second shared step).** `check_random_state` of `core/types.py`, the lowest module every layer
  reads, normalises every random state as scikit-learn does: a generator is returned as it is, and a seed or `None`
  starts `np.random.default_rng`. It replaced every `np.random.default_rng` of a `random_state` in the library, by
  script, so the numbers of a seed did not change. `get_seeds` of the experiments and the run generator of the solvers
  spawn their children from it, which gives the same seeds as the `np.random.SeedSequence` they used. Every public
  `random_state` takes `int | np.random.Generator | None`, and its docstring says a seed or a generator. NetworkX,
  SciPy, SALib and XGI take a generator too, so the library passes a random state to them as it is. The private
  functions that take the integer seeds `get_seeds` gives, for Optuna, JAX and ReservoirPy, keep `int`. The systems that
  seeded a second stream with `random_state + 1`, or read the seed as a number, now draw their structure and their
  states from two generators spawned from one, and the strong coupling of the test of `KuramotoOnNetworksSystem` rose
  from 3 to 5, since the synchrony at 3 hung on the seed. The generator that rules read is `system.random_state` on
  `SystemView` and `SystemViewProtocol`, the function of a `Call(random=True)` receives the keyword `random_state`,
  `RunState` holds `random_state`, solvers set `random_state_`, and `pairs` takes `random_state`. Positional arguments
  of user functions, such as the generator a waiting-time sampler or a matching rule receives, are named `random_state`
  in the docs, and local variables named `rng` stay. The model seeds of fitness landscapes, such as `seed` of the NK
  climbers, are parameters of the model and keep `np.random.default_rng`.

### Physics (wave 3)

- **Run settings and seeds (R2, R3, C1, S1).** Every physics system takes its model parameters by keyword, then
  `label`, `random_state=None`, `until`, `dt`, `observables`, `invariants`, `solver` and `backend`, with its old class
  values as the defaults. Seeds that defaulted to 0 or 1 default to `None`, so the tests and gallery scripts that need
  one number seed the system themselves. `DynamicalSystem` does not take the run settings yet, so its four physics
  subclasses set them after `super().__init__` until the shared step gives it the parameters.
- **Tuned solvers as defaults.** A solver that `_prepare` built from constants alone became the default of `solver`,
  held in a public module constant, since ruff refuses a call in a default (B008). A constant shared by several systems
  of one module is named for the solver, such as `SDE_SOLVER`, and one of a single system for the system, such as
  `KURAMOTO_SIVASHINSKY_SOLVER`. `simulate` copies the solver of every run, so the shared instance is never changed.
  A solver that depends on a model parameter stays in `_prepare`, such as the step of `ActiveGelsSystem`, which
  follows `order`, the Metropolis solvers of the Potts, XY and lattice gauge systems, which read `width` or
  `dynamics`, the split solver of `SchrodingerSystem`, which only its field formulation takes, and the
  noise-dependent solvers of the Lennard-Jones gas and of phase ordering. Passing `solver=` still replaces any of them.
- **Checks (R1).** Every system that raised inside `_prepare` checks in `_check`, with errors that name the system and
  the parameter: the geodesic systems, `FriedmannExpansionSystem`, `FLRWCosmologySystem`,
  `OppenheimerSnyderCollapseSystem`, `SandpileSystem`, `ForestFireSystem`, `ActiveGelsSystem`, `VicsekSystem`,
  `ActivePassiveFlockingSystem`, `VlasovEquationSystem`, `BilliardsSystem`, `ImpulsiveOscillatorSystem`,
  `AnisotropicBrownianParticlesSystem`, `QuantumHeisenbergSystem`, `TopologicalKuramotoSystem`, `SchrodingerSystem`,
  `LatticeYangMillsSystem`, `LatticeGaugeFieldsSystem`, `NBodySystem`, `SuteraFraedrichTippingSystem`,
  `LeadingFollowingCascadeSystem`, `OscillatorDeathSystem` and `CurieWeissSystem`, besides the checks of the spins,
  `KuramotoSystem` and `CoupledMapLatticesOnNetworksSystem`. A check that needs a derived number computes it in a
  private method shared with `_prepare`, such as the squared expansion rate of the two Friedmann systems and the cell
  complex of `LatticeYangMillsSystem`. String options that a component already checks when the system is prepared,
  such as the noise `convention` of a `NoiseLaw` and the `tensor` and `root` of the Stokesian mobility, are left to the
  component. The internal checks of the Einstein field equations and of the observables of
  `ActivePassiveFlockingSystem` stay where they are, since they guard what the code builds, not a parameter.
- **Names (N1).** `n` became `n_cells` in `BurgersSystem`, `ShallowWaterSystem`, `WaveBreakingSystem` and
  `DiscreteVelocityBoltzmannSystem`, `modes` became `n_modes` in `KuramotoSivashinskySystem`, the `mode` of
  `StandingWavesSystem` became `harmonic`, the `mode` of `TopplingInteraction` and `AvalancheInteraction` became
  `relaxation`, with the constant `RELAXATIONS`, `T` became `temperature` in `TrapSystem`, `LandauRelaxationSystem` and
  `LandauRelaxationInteraction`, the `N` of `EhrenfestMoveInteraction` became `n_balls`, as in its system, and the
  `tolerance` of `StokesianMobilityInteraction` became `tol`. The `shape` of `BilliardsSystem`, which names a table and
  not a lattice, became `table`, with the constant `TABLES`. Kept: the `modes` of `DecayingTurbulenceSystem`, a largest
  wavenumber and not a count, the `n` of `LatticeGaugeFieldsSystem`, the order of the group `Z_n`, the `size` of the
  active matter systems, the side of a continuous box, `kT`, the thermal energy, and `T` where it is the temperature
  state of an element.
- **Model parameters on interactions (S7).** The spins moved `J`, `h` and `temperature` onto the sampling interactions,
  which derive from `ThermalSamplingInteraction`, and `SpinSamplingInteraction` went. The gravity `g` moved from the
  pendulum and ball elements of mechanics, and from the values of the generic pendulum elements, onto the interactions
  that read it, `PendulumSwingInteraction` of `common` included. `Tv` and `a` of the forests moved to
  `ForestGrowthInteraction`, `r` and `epsilon` of `LogisticNodeElement` to `LogisticCouplingInteraction`, `rate` and
  `tau` of the contact process to `ContactInfectionInteraction`, `growth` and `lightning` to `FireInteraction`, `alpha`
  and `temperature` of the learning agents to `SKReinforcementInteraction`, `speed`, `tumble_rate` and `width` of the
  tumblers to `RunAndTumbleInteraction`, `e` of the Sitnikov body, `alpha` of the dipole charges, the temperature of
  the Brownian particles to `ThermalNoiseInteraction`, `mu`, `beta` and `kappa` to `StuartLandauInteraction` of
  `common`, `temperature` and `tau0` of the traps to `TrapEscapeInteraction`, and the diffusivities and the constants of
  the fluid, heat and gyre laws to the interactions that use them. A one-off `Interaction(laws=...)` takes no
  parameter, so the systems that build one capture the number in the law, which compiles it as a constant. Rules of
  agents read the interaction parameters from the interaction, fixed during a run. Per-member properties stay on
  elements: masses, lengths, radii, natural frequencies, frictions, time scales, the escapement of the clocks, and the
  constants that the observables, invariants or visuals of a system read from the element, such as `G` and `mu` of the
  orbits, the constants of the active gels and nematics, the shape of the dumbbell, `Rd` of the gyres and the energy
  sectors of the net energy system.
- **Private hooks (S6).** `fly` of `BinaryCollisionsInteraction` and `walk` of `StickingWalkInteraction` became
  `_fly` and `_walk`.
- **Merges (W5).** `IsingSystem` takes `graph=None`, with `GraphIsingSystem` folded in, `KuramotoSystem` takes `graph`
  and `tau`, with `KuramotoOnNetworksSystem` and `DelayedKuramotoSystem` folded in, and `VanDerPolSystem` takes the
  force amplitude `A`, with `ForcedVanDerPolSystem` folded in. Their gallery scripts and inventory entries merged too.
- **Duplicate name.** `nonlinear_oscillators` defines a `StuartLandauInteraction` beside the one of
  `common/oscillators`, a candidate for the W5 step that follows the field agents.
### Social, engineering, computer science, mathematics and general (7.3.3)

- **Run settings by script (C1, R2, R3, S1).** A script moved the class attributes `until`, `dt`, `observables` and
  `invariants` of every system of these fields into the defaults of constructor parameters, made every constructor
  keyword only in the order of the plan, passed the settings to `super().__init__`, and gave every docstring the
  entries of the settings. Every `random_state` defaults to `None`, and the calls in the tests, the gallery and the
  doctests that relied on a default seed pass it, so their numbers did not change. The general systems take every
  argument by keyword too, which the subclasses of the other fields already did.
- **Subclasses of the general systems (B3).** A subclass passes to `super().__init__` only the run settings and the
  values of the general parameters its model fixes, such as `element='circuit'` or `time='discrete'`, in place of
  overriding `_get_element_label` or `_get_time` with a constant, so its inherited attributes tell the truth, and it
  keeps overriding the hooks that read its own parameters. The hook `_get_solver` of the general systems stays, since
  the other fields override it.
- **Tuned solvers.** A system whose `_prepare` or `_get_solver` built a solver of constants, such as
  `RungeKuttaSolver(dt=0.01)`, takes it as the default of `solver` through a module constant `<MODEL>_SOLVER`, since
  a call in a default argument trips the lint rule B008. A solver built from the model parameters, such as the phases
  of `ObesitySystem` and `TraffickingSystem`, or one that only an option needs, such as the visits of the block rule of
  `SchellingSystem`, stays in `_prepare`, where `solver` replaces it.
- **Private hooks (S6).** The public methods of the interactions and elements of these fields, such as `act_on`,
  `move`, `drive` and `update`, became private with their callers. `RandomPairsInteraction._act_on` is the hook its
  subclasses override.
- **Names (N1).** The grids of `AxelrodSystem`, `InfluentialsSystem`, `SocialImpactSystem`,
  `BonabeauHierarchiesSystem`, `TraffickingSystem` and `RidesharingSystem` take `shape` in place of `width` and
  `height`, and `ThresholdAdoptionSystem` and `AdoptionInteraction` take `rule` in place of `mode`. The physical
  symbols, such as the inductance `L`, the time headway `T` and the inverse temperature `beta`, keep their names, and
  `mode` of `ReactionNetworkSystem` stays for the stochastic fold of S5, which the other fields read.
- **Voter (W5).** `VoterSystem` takes `network='fixed'` or `'coevolving'`. On a fixed network `threshold`,
  `contrarians` and `update` choose the classic voter, the threshold voters and the contrarians, which one
  `VotingInteraction` with `threshold` and `update` runs. On a coevolving network `rewiring` and `activity`, `None` for
  0.3 and 0.5, choose the copying and the rewiring of discordant edges. A setting of the other network raises in
  `_check`. `graph=None` builds an Erdős-Rényi graph of `n_voters` and `mean_degree` for both, in place of the hidden
  ring of 50 nodes and the graph of `CoevolvingVoterSystem`. `JoinAClubSystem` moved with the coevolving parts into
  `_voters.py`, since a system module may not import another, and `_coevolution.py` went.
- **Schelling (W5).** `SchellingSystem(rule=..., rule_params=...)` takes `'threshold'`, `'big-sort'` with `choices`
  and `moving`, and `'blocks'` with `side`, `beta`, `altruism`, `slope` and `intercept`, and `shape` in place of
  `width` and `height`. The block parameters moved from `DwellerElement` to `BlockMovesInteraction` (S7), whose
  `get_block` and `set_block` became private (S6). `_blocks.py` went.
- **Random walk (W5).** `RandomWalkSystem(walk=...)` of `mathematics/stochastic_processes` takes `'line'`,
  `'network'` and `'master'`, with `graph` for the two walks on a network. `NodeRankElement` and
  `PagerankInteraction`, which the master equation and `PagerankSystem` share, moved to the family
  `mathematics/common/networks` as the module `_rank.py`, since subfields are independent. The network walkers moved
  into `_walks.py`.
- **One import path (W6).** `mathematics/networks` no longer re-exports `NetworkNodeElement`, `RegulatedNodeElement`
  and `VertexElement`, nor `mathematics/dynamical_systems` `RosslerInteraction`. They are imported from
  `mathematics/common/networks` and `mathematics/common/flows`.
- **One example per system.** The gallery keeps one example per system, so the examples of the merged systems became
  sections of `plot_voter.py`, `plot_schelling.py` and `plot_random_walk.py`, without their own recordings.
- **Elman network.** Its three couplings did not list `_law_classes`, so the tags of the system named no law kinds
  even after `prepare`. They list `UpdateLaw` now, and the cause lay in the field, not the core.
### Wave 3: economics and chemistry (7.3.3)

- **Run settings.** A script moved the class `until`, `dt`, `observables` and `invariants` of every economics and
  chemistry system into keyword-only constructor parameters with the class values as defaults, in the order of the
  plan, and gave every system `random_state=None`, seeds that defaulted to 0 or 1 included. Tuned observables and
  invariants, which call `Observable` or `dict.fromkeys`, became module constants such as `OBSERVABLES`, since a call
  in a default trips bugbear. The subclasses of the general systems (`DynamicalSystem`, `StockFlowSystem`,
  `ReactionNetworkSystem`, `ReactionDiffusionSystem`) still call their base constructor with what it takes today and
  set the run settings themselves, so they work before and after the general systems take the settings. Tests,
  doctests and gallery scripts that leaned on a default seed now pass `random_state` explicitly.
- **Tuned solvers.** A solver tuned for the numbers, a step of `RungeKuttaSolver` or `SDESolver`, the tolerances of
  `ScipyODESolver`, or the nodes of `OptimalControlSolver`, became the default of `solver`, a module constant
  `SOLVER`, and the `_get_solver` hooks of the subclasses went. The engine clones a solver before a run, so a shared
  default stays unchanged. A `MesaSolver` with phases stays in `_prepare`, since its phases are the schedule of the
  model, not a tuning, and a system with `solver='auto'` would lose them.
- **Validation.** Every string option of a system (`kinetics`, `strategy`, `topology`, `protocol`, `dynamics`,
  `fitness`, `demand`, `selling`, `credit`, `economy`) and every check that sat in `_prepare` moved into `_check`,
  with messages that name the system and the parameter. Numeric model parameters that an inner component checks
  through its declared domain are not checked again by the system.
- **Brusselator (W5).** `BrusselatorSystem` of `chemistry/pattern_formation` took in `BrusselatorODESystem`: `shape=None`
  runs one well-mixed reactor `reactor`, a shape a periodic lattice `cells` with diffusion, and `u` and `v` default to
  the steady state, with small noise on `u`. `BrusselatorReactionElement` of `chemistry/common` folded into
  `BrusselatorElement`, since only the merged system used it, and the two gallery examples and inventory rows became
  one.
- **Michaelis-Menten (S5).** `stochastic` became `kinetics='rate'|'jump'`, which `_get_mode` hands to the reaction
  network. `'langevin'` stays with `ChemicalLangevinNetworkSystem`, whose noise needs its own solver.
- **Bug of `previous` (B1).** `MultiplierAcceleratorSystem` starts `Y[-1]` at `previous` instead of 100.
- **Policy rules (B3).** The subclasses of `PolicyRuleInteraction` no longer take the unused `rule`. They inherit the
  attribute `rule = None` from the base, which says truly that they have no rule.
- **Hooks (S6).** The public methods of the economics interactions, such as `update`, `quote` and `score`, became
  private. Public methods of elements that observables read, such as `CustomerElement.get_preference`, stay, and
  so do the functions a user passes to a matching, `score` of `GrazingInteraction`, `FoodMarketInteraction` and
  `LabourMarketInteraction` and `hire` of the last, which the docs show and the private name check forbids there.
- **Constants.** The tuned observables, invariants and solvers sit with the module constants, under the imports, or
  right after the last function they read, as the constant check asks.
- **Names (N1).** `width` and `height` became `shape` in six lattice systems, `size` became `shape` in
  `GaugeArbitrageMarketSystem` and `VonThunenSystem`, counts became `n_classes`, `n_customers`, `n_banks`, `n_firms`,
  `n_rounds`, `n_goods`, `n_cows` and `n_farmers`, `T` of the perishable duopoly became `temperature`, the levels of the
  cyclic automaton `n_levels`, and `mode` of `MetaphoriaSystem` became `economy`. Literature names that are counts,
  such as `diversification`, `parents`, `goods` of the catalysis and `sample`, stay. The level `n` of the hodgepodge
  machine is a level, not a count, and stays.
- **Re-exports (W6).** `finance` no longer re-exports `AssetElement`, `GeometricBrownianMotionInteraction` and
  `BalanceSheetElement`, and `markets` no longer re-exports the exchange names of `common`.
- **Not done (S7).** The model parameters held by elements stay where they are in these fields. Most of them are read
  by `ReactionInteraction` as modifiers, by the coefficient functions of reactions, or by the array functions of
  `UpdateLaw`, which receive the parameters of the element only, so moving them needs the core or the general
  reactions to pass interaction parameters first.
### Biology (wave 3)

- **SIR as one system.** `SIRSystem(mode='rate'|'jump'|'langevin'|'agents', mode_params=None)` replaces
  `NetworkSIRSystem` and the `stochastic` flag, confirmed by the user on 2026-12-02. The mode `'agents'` runs the
  travellers on a network of cities that `NetworkSIRSystem` ran, with its settings in `mode_params`, and its gallery
  section moved into the page of `SIRSystem`.
- **Merged pairs (W5).** `BoidsSystem(n_dim=2|3)` replaces `Boids3dSystem`. `FitzhughNagumoSystem(shape=None|(rows,
  columns))` in `neuroscience/_conductances.py` replaces `FitzhughNagumoODESystem` and the medium of physiology, and
  the states of the medium are `medium.v` and `medium.w`. Their inventory rows merge into one row each.
- **Stochastic option (S5).** The five modules with `stochastic` take `mode='rate'|'jump'`, the vocabulary of
  `ReactionInteraction`, so a reaction and the system that builds it name the variant the same way.
- **Seeds (R2).** Seeds that defaulted to 0 or 1 default to `None`, and the tests, doctests and gallery pass the old
  seed, so their numbers do not change. `MetapopulationSystem` takes `n_nodes`, 30 by default, and draws its
  Barabási-Albert graph from `random_state` once per prepare, so a given graph is used as it is and no seed is hidden.
- **Names (N1).** The grid systems take `shape` in place of `width` and `height`. Where the lattice is a
  `LatticeSpace`, `shape` is the shape of the space, `(width, height)`, so the sites keep their order. The rhombus of
  `CellCycleInvasionSystem` is not a `LatticeSpace` and takes `shape=(rows, columns)`. `GoodwinOscillatorSystem`
  takes `n_stages` for `variables`, and `ManyBodyAlignmentSwarmSystem` takes `n_dim` for `dimension`. The initial
  counts of populations, such as `prey`, `cows` and `walkers`, keep their names, since they are initial values of
  the model rather than counts of members of a fixed group.
- **Checks (R1).** The checks that `_prepare` still ran moved into `_check`, which computes what it reads from the
  arguments: the sizes of `GeneralizedLotkaVolterraSystem` and `ConsumerResourceSystem`, with the options `kind`
  and `supply` of the latter, the cell shape of `CellularPottsSystem`, the links of `EnzymeAdaptationCircuitSystem`,
  the stages of `GoodwinOscillatorSystem`, the form of `BiochemicalSystemsTheorySystem` and `n_dim` of
  `ManyBodyAlignmentSwarmSystem`. Messages begin with the system and its label, `<System> 'label': ...`.
- **Parameters on interactions (S7), where an interaction class reads them.** The model parameters of an element
  that one dedicated interaction class reads move onto that class: the de Pillis-Radunskaya rates of
  `TumourImmuneChemotherapyInteraction`, the linear-quadratic coefficients and the schedule of
  `LinearQuadraticSurvivalInteraction`, the rates of `CellCycleInvasionInteraction`, the weights of
  `PiecewiseLinearAndrogenInteraction`, and the kinetics of `AlievPanfilovInteraction` and
  `HyperbolicChemotaxisInteraction`. The interactions declare them as parameters, so they reach the laws as symbols
  and nested names become `<interaction>__<name>`. Inputs a control or a schedule changes, such as the infusion `u`
  of the de Pillis-Radunskaya patient, stay on the element, since an `ObjectiveLaw` controls values of elements.
- **What S7 left on elements.** Three kinds of values stay on elements. Values per member, such as the natural
  frequency of a cell oscillator, the genome of a climber, the home of a commuter, or the rates of a neural population
  that several interaction classes read, are properties of the members. The values of agent-based elements, read by
  rules through the agent view, stay as they are. The model parameters that one-off `Interaction(roles=..., laws=...)`
  read, which is most of oncology and many ODE systems of physiology and systems biology, stay because a one-off
  interaction holds no parameters, so moving them needs either a parameter argument of `Interaction`, a core change,
  or one interaction class per model. This is left to the user.
- **FitzHugh-Nagumo kinetics.** After the merge only `neuroscience/_conductances.py` reads
  `FitzHughNagumoInteraction`, so it moves there from `common/excitable`, and its test joins the test of that module.
- **Functions of default observables.** The functions that default observables reduce with, such as `_get_richness` of
  `NeutralBiodiversitySystem`, stay module functions although only one class reads them. As static methods of the
  class they cannot be pickled, and the system check rejects an observable whose reduction cannot be pickled, so the
  convention check reports them until it exempts the functions of default observables.
- **General bases.** The subclasses of `ReactionNetworkSystem`, `DynamicalSystem`, `ReactionDiffusionSystem` and
  `NetworkDynamicalSystem` set `until`, `dt`, `observables`, `invariants` and `random_state` after
  `super().__init__()`, since those bases do not take them yet and `systems/general` belongs to another agent.

### Integration of wave 3

- **General bases.** `DynamicalSystem`, `ReactionNetworkSystem`, `ReactionDiffusionSystem`, `NetworkDynamicalSystem`
  and `StockFlowSystem` already took the run settings from the fourth agent. A script moved the run settings that the
  subclasses of biology, chemistry, economics and physics set after `super().__init__` into that call, in the order of
  the plan, and replaced their hooks `_get_element_label` and `_get_time` that returned a constant by the keywords
  `element=` and `time=` of the call, as the fourth agent did for its fields, so their inherited attributes tell the
  truth.
- **No class fallback.** `BaseSystem` holds no class `until`, `dt`, `observables` or `invariants`, and `_get_end`,
  `_get_dt` and `_get_invariants` went. `simulate`, `_prepare` and the replicate builder of the experiments read the
  parameters of the instance. The guide, the share page, the specs and the contribution guide describe the run
  settings as parameters with tuned defaults, and their custom systems pass `until` and `dt` to `super().__init__`.
- **Lattice gauge fields.** `LatticeGaugeFieldsSystem` overrode `_get_end` and `_get_dt` to run Hamiltonian dynamics to
  50 at a step of 0.5 when `until` and `dt` were `None`. Its defaults are those of Monte Carlo dynamics, so the
  override never fired, and a parameter that changes with another is not the scikit-learn way. The override went, its
  docstring gives the Hamiltonian settings, and its test passes them.
- **Translated modules.** The stock-and-flow translator writes `random_state`, `until=UNTIL`, `dt=SAVE_EVERY`,
  `observables=OBSERVABLES` and `invariants` as parameters of the system class, with a module constant `OBSERVABLES`,
  in place of class attributes, and the stock-flow subclass passes `element=` in place of `_get_element_label`.
- **Convention check.** The defaults of the arguments of a method read their module functions as a value, as a class
  attribute did, so a function that a default observable reduces with is no longer reported as owned by its system. A
  self-check plants such a default.
- **Spins (answer of the user, 2026-12-02).** `IsingSpinElement` and `IsingSamplingInteraction` moved from
  `physics/common/spins` into `physics/statistical_mechanics/_spins.py`, the only module that uses them, and are
  imported from `statistical_mechanics`. `common/spins` keeps `ThermalSamplingInteraction`, which two modules share.
- **Van der Pol (W5, answer of the user).** `VanDerPolSystem` of `physics/nonlinear_oscillators` takes `order`, 1 by
  default. Below 1 it runs the fractional oscillator `D^alpha x = y`, `D^alpha y = mu (1 - x²) y - x + A cos(omega t)`
  with the states `x` and `y`, the force included, and `v` starts `y`. `FractionalVanDerPolInteraction` moved with it
  into `_oscillators.py`, since a system module may not import another, and `FractionalVanDerPolSystem` went. The
  fractional runs pass `until=40` and `dt=0.1`, the tuned settings of the old class. The gallery example became a
  section of `plot_van_der_pol.py` without its own recording, and the inventory rows merged into `van_der_pol`.
- **Rössler (W5, answer of the user).** `RosslerSystem` of `mathematics/dynamical_systems` takes `n_oscillators`, 1 by
  default, `k` and `mismatch`. Above 1 it runs copies of the flow on a ring, coupled through `y`, with the states
  `rossler_<i>.x`, `.y` and `.z`, which start at `x` and `y` drawn in `[-1, 1]` and at `z`. `RosslerInteraction` of
  `mathematics/common/flows` takes the frequency `omega`, 1 by default, and `DiffusiveCouplingInteraction` moved from
  `physics/synchronization/_chaos.py` into `_flows.py`, with `state='y'` by default, since a system module may not
  import another. `CoupledRosslerSystem` went, and `RosslerOscillatorElement` and `RosslerFlowInteraction` stay for
  `RosslerDrivenLorenzSystem`. The gallery example became a section of `plot_rossler.py`, and the inventory rows merged
  into `rossler`.
- **Shared files.** The tests of `tests/core`, the doctests of the core, the catalog test, the guide, the specs and the
  gallery tools call the systems by keyword with their new names, `mode='jump'` for `stochastic=True`, and the merged
  systems for the removed ones. Tests that relied on a default seed pass `random_state=0`. The redundant
  `set_params(random_state=0)` after a seed in the constructor went. The doctests of the heat fields show the
  diffusivity as the constant the physics agent captured in the law.
- **Integer sides.** `IsingSystem` accepts a side of any integer type, since a sweep over sides from a NumPy array
  passes `np.int64`, which the check of the physics agent refused.
- **Catalog test.** The conformance test reads `until` and `dt` from the built system and seeds every system, since
  every system takes `random_state`.
- **Interaction parameters (answer of the user, 2026-12-02).** One-off `Interaction` takes a `params` argument for S7 in
  wave 4, as `FunctionTransformer` takes `kw_args`, read by its laws and by `get_params`, so the model parameters of
  the systems that use one-off interactions can move from their elements onto them. Task 7.3.4.1 holds it.

### Wave 4: parameters of one-off interactions (7.3.4.1)

- **`Interaction(params=...)`.** The one-off `Interaction` takes `params`, a dict of model parameters by name, after
  `laws`. Its laws read an entry as `s.<name>`, a symbol like the argument of a subclass, so the compiled equation of
  `params={'r': 0.5}` reads `fish.n*growth.r`. `get_params(deep=True)` lists every entry under its own name, as
  `Element` lists the entries of `values`, so a system lists it as `<interaction label>__<name>`, the nested name of the
  argument of a subclass, and `set_params(growth__r=1.0)` writes it into a new dict, so the dict the user gave never
  changes. `get_params(deep=False)` keeps only the constructor arguments, so `clone` works as for any estimator.
- **Checks.** `_check` refuses `params` that is no mapping, a name that is no Python identifier, a name that is an
  argument of the class, a role, or the time `t`, and a value that is no number, vector, matrix, or array with one axis
  per role. Each message names the interaction and the parameter. A role named `params` is refused like the other
  argument names.
- **One path for the engine.** The engine read the parameters of an interaction from `get_params(deep=False)`. It reads
  them now from the private `BaseInteraction._get_law_params()`, the constructor arguments in their order, to which
  `Interaction` adds the entries of `params`. `_get_declared`, `declared_value` of `engine/_utils.py`, and the
  member-shaped matrices and plain values of `engine/compile/_layout.py` read this method, three small edits in the
  engine. Nothing else changed in the engine: once an entry is declared, the functions of whole arrays of an
  `UpdateLaw` receive it by keyword like any parameter the component reads, and a rule of agents reads it with
  `system.get_parameter(name)`.
- **General reactions.** `ReactionInteraction` takes `params` after `modifiers` and passes it to `Interaction`, so its
  coefficient functions and its `propensity` read `s.<name>`, and a propensity of agents reads
  `system.get_parameter(name)`. A modifier that only multiplied the propensity by a parameter of the element is a rate
  constant: the reaction takes it as `k`, which is already its parameter, such as `k=self.F` in place of
  `modifiers={'F': 1}`. A propensity that reads several parameters takes them in `params`.
- **Demonstrations.** `HahnfeldtSystem` of `biology/oncology` moved `lambda1`, `lambda2`, `xi_s`, `xi_i`, `a` and `du`
  from `AngiogenicTumourElement` onto its interactions: `params` of the one-off growth and stimulation, `params` of the
  inhibition reaction, and `k` of the vessel loss, pruning (with `modifiers={'U': 1}`), and clearance. The element keeps
  the states and the infusion schedule `dose`, `period`, `width` and `start`, which the dosing reads.
  `GrayScottSystem` of `chemistry/pattern_formation` gives `F` and `k` to its reactions as `k`, and its element keeps
  the diffusivities `Du` and `Dv`. Both trajectories are bit for bit the same as before.
- **The pattern for phase 2.** For a system that builds a one-off `Interaction` whose laws read `s.target.<p>` (or
  another role) where `p` is a model parameter of the system: drop `p` from the element, give the interaction
  `params={'p': self.p}`, and read `s.p` in the law. For a `ReactionInteraction` whose `modifiers` name an element
  parameter, or whose `propensity` multiplies one, use `k=self.p` when it is the one rate, else `params` and `s.p`. Per
  member values, values that a control or a schedule changes, and values that observables, invariants or visuals read
  from the element stay on it, as in wave 3. A parameter several interactions read is given to each of them, as `F` of
  Gray-Scott, and the system keeps one constructor parameter for it.
- **Still to convert.** Modules whose one-off interactions or reactions read model parameters from elements, found by
  `grep -l 'laws='` and `grep -l 'modifiers=\|propensity='` outside `systems/general`, minus the two above:
  - biology: `collective_behaviour/_foraging`, `_leadership`, `_trails`, `common/kinetics/_michaelis_menten`,
    `_repression`, `common/metabolism/_community`, `ecology/_agent_predation`, `_comets`, `_forest_size_structure`,
    `_sequential`, `_stigmergy`, `_wolf_sheep`, `epidemiology/_adaptive`, `_agents`, `_concurrency`, `_factories`,
    `_networks`, `_outbreaks`, `_recurrent`, `_vaccination`, `evolution/_networks`, `_prebiotic`,
    `neuroscience/_conductances`, `_excitable`, `_networks`, `_neural_fields`, `_populations`, `oncology/_angiogenesis`,
    `_cell_kinetics`, `_chemotherapy`, `_combination_therapy`, `_gene_viral_therapy`, `_hormone_therapy`,
    `_immuno_oncology_qsp`, `_immunotherapy`, `_optimal_therapy`, `_radiotherapy`, `_stem_cells`,
    `physiology/_adaptivity`, `_cardiac`, `_exchange`, `_regulation`, `_toxicity`, `systems_biology/_cascades`,
    `_clocks`, `_genes`, `_min_proteins`, `_networks`.
  - chemistry: `kinetics/_oscillators` (modifiers `x` and `k` of the decay), `_reactions`, `_reactors`, and the
    `BrusselatorSystem` and `SchnakenbergSystem` of `pattern_formation/_reaction_diffusion` (modifiers `a` and `b`).
  - economics: `econophysics/_exchange`, `finance/_gauge_arbitrage`, `_wealth`, `innovation/_catalysis`,
    `macroeconomics/_metaphoria`, `_monetary`, `_optimal_growth`, `_stochastic_growth`, `_trade`,
    `markets/_barter_networks`, `_commodities`, `_inventory`, `_perishables`, `_shops`, `_sugarscape`,
    `_supply_chains`, `resources/_commons`, `_extraction`, `_fisheries`, `_food`, `_food_balance`,
    `_optimal_harvesting`, `_plantations`.
  - other fields: `computer_science/automata/_shift_spaces`, `neural_networks/_echo_state`, `_next_generation`,
    `engineering/traffic/_continuum`, `_ridesharing`, `mathematics/fractals/_substitution`,
    `networks/_davidsen_ebel_bornholdt`, `_duplication_deletion`, `_ensembles`, `_explosive`, `_growth`, `_hypergraphs`, `_node_merging`,
    `physics/active_matter/_active_passive`, `_gels`, `climate/_net_energy`, `fluids/_flows`, `_kinetics`,
    `pattern_formation/_ordering`, `social/cooperation/_multilevel_selection`, `opinion_dynamics/_diffusion`,
    `_standardization`, `_undecided`, `_voters`, `organizations/_obesity`, `_sabotage`, `_supply_chains`,
    `_trafficking`, `_traps`, `_urban_interactions`, `segregation/_schelling`.
  Many of them, physics above all, already captured the number in the law in wave 3, which compiles a constant. They
  move to `params` only where the number is a model parameter a sweep should reach. Agent rules that read element
  values through the agent view are a separate case and stay unless the value is a model parameter.
- **Left for the user.** The general recipes `DynamicalSystem`, `ReactionDiffusionSystem` and the other subclasses that
  return `_get_parameters()` put those parameters on the element by design, so the many systems built on them, such as
  `VascularCorePeripherySystem`, keep their parameters on elements. Moving them means the recipes give them to the
  interaction they build, `EquationInteraction(params=...)`, which changes the nested names of every such system, so
  it is a decision for the user. The other general interactions that take functions of the namespace,
  `EquationInteraction`, `FlowInteraction`, `EncounterInteraction`, `EulerLagrangeInteraction` and
  `GradientInteraction`, could take `params` the same way as `ReactionInteraction` when a field needs it.

### Wave 4: private attributes across packages and learned attributes (E1, S2)

- **Hooks and private names (E1).** The private names of the classes users extend are the hooks through which the
  library drives them, as the engine already called the hooks of the components (8.3.8). They are the private names
  of the components and the systems of the core, of every class derived from them wherever it lives, such as
  `LocalRuleLaw` and `GroupElement` of the engine, and of the bases of the root modules, such as `SystemTags`. Every
  package may read them, as `_check`, `_prepare` and `_get_composite`. Every other private name of the engine, the
  analysis, the experiments or the systems is read only inside its package.
- **Convention check.** `check_no_package_reads_a_private_attribute_of_another`, with a self-check, reads every
  `obj._name` outside `self`, `cls`, `super()` and `type(self)`. A receiver that names an imported class belongs to
  that class, and any other receiver to the classes that define the name. It reports a read only when no class that
  defines the name is a hook class or a class of the reader's package, so it reports no name it cannot place. A
  protocol describes objects of other libraries, such as the nodes of a reservoir, so its names belong to none.
- **Names made public, as real contracts.** `Layout.get_display_name` and `Layout.get_internal_name`, the names users
  read and the engine stores, which the analyses, the systems of the core, the viz and the solvers read.
  `Problem.get_real_components_of`, which the readable equations of `System` read. `OperatorProblem.get_generator_at`,
  which the quantum measures read. `BasePass.get_laws_of`, the laws the engine runs for an interaction, which the
  dispersion relation reads as passes do. `FlattenPass.flatten_system`, the components of a tree with their paths,
  which a compiler of a system package reads, as the rewriting compiler does.
- **Moved behind a public owner.** The namespace of the symbols that observables read is `BaseProblem.get_namespace`,
  in place of `ObservableEvaluator._get_namespace_of`, with the tree builder a private static method of the problem.
  The automata and stability analyses read the declared system as `PassCompiler().prepare(source).system_`. The
  symbolic analysis compiles through `compile_problem`, which picks the compiler an element names, in place of
  `Simulation._get_named_compiler`. The rewriting compiler checks a parameter through `Entry.contains`, the word
  kernel checks the printed function itself, and `GeometryVisual` calls the helpers of its base through `self`.
- **Class defaults (S2).** `RandomStream` holds its generator in a private attribute set in its constructor, and
  `NeighborhoodKernel` sets `paths_` in `_prepare`. `check_no_class_gives_a_learned_attribute_a_default`, with a
  self-check, reports a class value for a name ending in `_`, while an annotation alone stays allowed.
- **Setters, not getters (S2).** The compiler hook `_get_declared_system`, which `PassCompiler` used to set `nodes_` and
  `probed_` as a getter, is `_set_declared_system`, which sets `system_` with them during `prepare`.
- **No part prepared in place (S2).** `PhaseSpace` prepares a clone of its position as `position_`, `CellComplexSpace` a
  clone of its space as `space_`, `None` for a mesh, and `Element` a clone of the network it checks `on` against.
  `Neighborhood` checks itself and computes its offsets without preparing itself. The parts users pass thus stay as
  given, and the field lowering, the cell visual and the Yang-Mills measures read `position_` and `space_` where they
  read the prepared part. `GeodesicInteraction` sets `space_` in `_prepare`, not in `_check`, and `KuramotoSystem`
  sets `observables_` in `_prepare`, not in a builder.
- **Meaning of S2 for the engine.** The action of an engine class may update what it computes, as `values_` of a kernel
  or `state_` of a solver, as `partial_fit` updates learned attributes, since the user gave each engine class `prepare`
  and one action. Records such as `Compilation`, a blackboard that the passes fill field by field, and the private
  helpers of one module, such as `_History` and `_Rows`, are no estimators and keep their shape.
- **Left for the user or for phase 2.**
  - `PhaseSpace` passes the fields of its position to the constructor of `LatticeSpace`, so it holds public attributes,
    such as `shape` and `boundary`, that are not its parameters. Reading them through properties fails mypy, since a
    property may not override a writable attribute. Composition in place of inheritance, or a lattice hook that the
    base reads, would fix it, and touches the engine readers of lattices.
  - `CellComplexSpace` passes its base an empty graph and sets `graph` and `hyperedges`, parameters of `NetworkSpace`,
    in `_prepare`. The engine and the viz read `space.graph` of a prepared complex, about 20 places, so the derived
    graph needs a learned attribute, such as `graphs_[None]`, read everywhere in place of `graph`.
  - `BaseSystem.prepare` sets the learned attributes of the compiled system after `_prepare`, since every system builds
    `system_` after `super()._prepare`. A build hook that `_prepare` calls last would move it into `_prepare`.
  - `BaseInteraction._prepare_on` sets state outside `_prepare`. It was left alone while the `params` argument of
    `Interaction` changes.
  - `WordKernel` and `PatchKernel` set public attributes without the trailing `_`, such as `counted` and `codes`, in
    `_compile`, which the rewriting compiler calls before `prepare`. Phase 2 makes them learned attributes set in
    `_prepare` and gives the compiler what it reads another way.
  - `GeodesicInteraction` prepares the user's `SpacetimeSpace` in place, which caches its EinsteinPy derivation across
    runs. A clone would derive it again on every prepare.
  - The Mesa, LAMMPS, split and SciPy solvers, `GradientDescentSolver` and `Simulation` create run objects lazily in
    their action, such as the Mesa model at the first step. They follow the engine meaning above, but their first
    values are not set in `_prepare`.

### Wave 4: docs (D1) and the leftovers of the docs (7.3.4)

- **One shape of a system class.** Every system class of the guide and the share page takes its arguments by keyword
  only, the model parameters first and then `label`, `random_state`, `until`, `dt`, `observables`, `invariants`,
  `solver` and `backend`, all passed to `super().__init__`, as the classes of the catalog do. So `get_params`,
  `set_params(solver=...)` and `clone` see every setting. A tuned solver is the default of `solver` through a module
  constant, as `PENDULUM_SOLVER`, in place of a solver built in `_prepare`. A setting tied to another parameter, as the
  season whose end time was its length, became a tuned default of the subclass.
- **Run settings in the constructor.** The README, the guide, and the doctests give `until` and `dt` to the system,
  `System(..., until=..., dt=...)` or a ready-made system, and call `simulate()` without them. A script moved them where
  every call on a system used the same settings, and the outputs of every page and doctest were compared before and
  after. A system run with several end times, or one that a function returns, such as a fitted system, takes
  `set_params(until=...)`. The docstring of `simulate` and the run settings section of the systems page keep one
  per-run `until`, since `simulate` still takes it. The run of `RandomEnergySystem` on the page of static systems had
  no seed, so its entropy changed from run to run, and it takes `random_state=0`, which gives the 0.6309 of the text.
- **One-off interaction sections.** The blocks of `build_a_custom_system/` and `extend_the_library.md` that hold a one-off
  `Interaction` kept their `simulate(until=...)`, since the agent of 7.3.4.1 rewrites them for `params`.
- **Positional end times.** The gallery passes the end time of `simulate` by keyword. The per-run `until` of the gallery
  stays, since the scripts run one system with several end times.
- **Black and the solver examples.** `_runs.py` was already formatted. The examples of the solvers give the solver a line
  of its own, so a call fits one line and the example keeps six lines.
- **No prepared parts in the doctests.** The doctests of the systems that read the size of a space by preparing the space
  of a built system read the number of members of a state from a run, or a parameter of the space. A space or an element
  that prepares itself in its own example keeps it.
- **Spec words.** The docstrings and comments of the engine name a kernel scope (`KernelScope`), a declaration
  (`_Declaration`) of a component, or a record of a kernel where they said spec, and the two error messages that said
  kernel spec say kernel scope. The tests rename their variables and names the same way. Code names such as `_get_specs`,
  `compilation.specs` and the arguments `spec` stay for the agent of the code, and the specs of OpenSpec keep their word.
- **Left open.** Gallery scripts and guide pages that draw the geometry of a system, such as the positions, edges or
  words of its space, still prepare the space of the built system, since no public result gives that geometry. The page
  of networks reads rates through `problem.drift`, the compiled problem, since no analysis returns the vector field.
  `MatrixGroup.get_near_identity_of` and `get_uniform_of` take a public argument named `rng`.
- **README analogy.** `solver` and `backend` take only `'auto'` or an instance, and no `solver_params` or
  `backend_params` exist, so the analogy with `LogisticRegression(solver=...)` is not yet true. It needs the names and
  the parameters in the core, which this part did not add.

### Wave 4, phase 2: core leftovers (7.3.4)

- **Solvers and backends by name (D1, accepted by the user on 2026-11-29).** `BaseSystem` and `System` take `solver`
  as `'auto'`, a name, or a solver, and `backend` as `'auto'`, a name, or a backend, with `solver_params` right after
  `solver` and `backend_params` right after `backend`, as `LogisticRegression(solver=...)` and `metric_params` in
  scikit-learn. The names are the snake case of the class without its suffix, held in the module constants `SOLVERS`
  and `BACKENDS` of `core/systems/_base.py`, such as `'runge_kutta'`, `'scipy_ode'`, `'gillespie'`, `'metropolis'`,
  `'numpy'`, `'numba'` and `'jax'`. The abstract bases `BaseSolver`, `Solver` and `ExternalSolver` have no name.
  `_check` refuses a name no class has, listing the names, `*_params` that is no mapping or that comes without a name,
  and arguments the named class does not take, each message naming the system and the parameter, and it checks the
  options of the built solver or backend as for an object. A solver or a backend given by name is built from its
  arguments where the system needs it, by the private hooks `_get_chosen_solver` and `_get_chosen_backend`, which the
  composite, the compile, the replicate builder of the experiments and the tag check read. `System._get_backend_of`
  reads `BACKENDS`. A ready-made system passes the name and its arguments to the `System` it builds, as it passed the
  object, so a named solver replaces the tuned one of the recipe. The general recipes `DynamicalSystem`,
  `ReactionNetworkSystem`, `ReactionDiffusionSystem`, `NetworkDynamicalSystem` and `StockFlowSystem`, the custom
  systems of the guide and the share page built on `BaseSystem`, the README and the analogy table of the guide take
  and pass them. `VaccinatedSIRSystem` of the page of system classes subclasses `SIRSystem`, so it passes them once
  biology adds them.
- **What each field system must add (for the field agents).** Every system class of a field package, ready-made or
  built on a general recipe, adds two keyword arguments to its constructor and forwards them:
  - `solver_params: Mapping[str, object] | None = None` right after `solver`, and
    `backend_params: Mapping[str, object] | None = None` right after `backend`, so the order stays
    `..., solver, solver_params, backend, backend_params`.
  - `solver_params=solver_params` and `backend_params=backend_params` in its call of `super().__init__`, right after
    `solver=solver` and `backend=backend`.
  - In the docstring, after the entry of `solver`, `solver_params: The arguments of the solver a name gives, or None
    for its defaults.`, and after the entry of `backend`, `backend_params: The arguments of the backend a name gives,
    or None for its defaults.` The entries of `solver` and `backend` say that they take `'auto'`, a name, or an object.
  - `Mapping` comes from `collections.abc`. Until a field adds them, its systems take a solver by name without
    arguments, and `get_params`, `set_params` and `clone` do not see the two parameters, since scikit-learn reads the
    signature of the subclass. A convention check that every `BaseSystem` subclass takes both can follow once the
    fields have them.
- **Learned attributes of `BaseSystem.prepare` (S2), left for the user.** `prepare` copies the learned attributes of
  the built `System` onto the ready-made system after `_prepare`, since every subclass sets `system_` after
  `super()._prepare`. A build hook that `_prepare` calls last cannot run after the code of the subclass without
  renaming the `_prepare` of every system class of every field to the hook, so it is not simple and stays.
- **`BaseInteraction._prepare_on` (S2).** Checking an interaction on the space of its system no longer sets
  `_prepared`, which nothing read for a component. Only a namespace of a binding prepares an interaction.
- **Word and patch kernels (S2).** `WordKernel` and `PatchKernel` set their compiled tables, such as `names_`,
  `counted_`, `codes_` and `table_`, as learned attributes in `_prepare`, which compiles and checks the structure. The
  context of their `prepare` is the vector of initial parameter values, not the problem, so the rewriting compiler
  prepares each kernel before the problem exists and reads `counted_` and the counts of `values_`, and the solver
  prepares them with `problem.initial_parameters`. `WordKernel` no longer takes `values`, since its `prepare` gets them.
- **`GeodesicInteraction` (S2), left for the physics agent.** It lives in `physics/common/relativity/_spacetime.py`,
  outside the core, so this part did not touch it. The fix: `_prepare` sets `space_` to a prepared clone of the
  space, `clone(self.space).prepare()`, and the EinsteinPy cache moves from the instance to a module cache, a dict keyed
  by the metric, the coordinates and the curvature flag that `_is_derived` compares, so a clone derives once per
  metric.
- **Spec words in code.** The private names and variables of the core that said spec say what they hold, with their
  docstrings. In the engine a `KernelScope` is a scope: `spec` and `specs` became `scope` and `scopes`,
  `compilation.specs` became `compilation.scopes` with the field name `'scopes'` that passes require, `_replace_specs`
  became `_replace_scopes`, and the builders `_get_*_spec(s)` of the scope pass became `_get_*_scope(s)`. A string path
  that was named `scope` beside a kernel scope became `holder`, the path of the system that holds it, in the census, the
  collect pass and the extension of the problem. In the components a `_Declaration` is a declaration: `_get_specs`
  became `_get_annotated_declarations`, `_get_declared_specs` `_get_data_declarations`, `_get_component_specs`
  `_get_own_declarations`, `_get_spec_of` `_get_declaration_of`, `_check_specs` `_check_declarations`, and
  `_get_member_specs` of the group element `_get_member_declarations`. In the state inference `_get_spec` became
  `_get_declared_value` and `_get_rule_derivative_specs` `_get_rule_derivative_declarations`. A compiled group of
  agents is `compiled` in the Mesa solver, the pass compiler and the analyses, whose lookup `_get_spec_of` became
  `_get_compiled_of`, the settings of a choice of partners are `settings`, and the observable lines the translator
  writes are `written`. No field package read these names.
- **Random state of matrix groups.** `MatrixGroup.get_near_identity_of` and `get_uniform_of` take `random_state`, a
  seed, a generator or `None`, normalised by `check_random_state`, in place of `rng`. The callers of the fields pass it
  by position, so they need no change.
- **Run settings of the one-off interaction pages.** The blocks of `build_a_custom_system/` and `extend_the_library.md`
  give `until` and `dt` to the system they build, and a script moved them where every run of a system in a block used
  the same settings. A system that a function returns, such as a cellular automaton or a composition, takes
  `set_params(until=..., dt=...)`. A system whose settings an earlier block set runs with `simulate()` and its other
  arguments, such as `schedule` or `observers`. The run settings section of the systems page keeps its per-run `until`,
  which shows that a call wins over the parameter.
### Wave 4 phase 2: computer science, engineering, mathematics, physics and social (7.3.4)

- **Parameters of one-off interactions (7.3.4.1).** The pattern of phase 1 moved the model parameters that the laws of
  one-off interactions read from elements, or captured as constants, into `params`:
  - computer science: `leak`, `amplitude` and `frequency` of `EchoStateNetworkSystem` on the reservoir map, off
    `ReservoirUnitElement`.
  - engineering: the speeds, jam densities, relaxation times, sound speed and viscosity of the four continuum traffic
    systems, off their road elements. The relaxation time is the number `time` of the speed adaptation, and
    `SpeedAdaptationInteraction` of `engineering/common/traffic` takes `params` for its goal, time and noise, as
    `ReactionInteraction` does, since the goals of Payne and Kerner-Konhäuser read the speed and the jam density. The
    variance prefactor of the GKT road, which the system does not take, stays on `GasKineticTrafficElement`.
  - mathematics: the linking `rate` of the Erdős-Rényi ensemble, off `EnsembleNodeElement`, `kill` of the
    duplication-deletion network and `turnover` of the Davidsen-Ebel-Bornholdt network. A rate of a request of an
    `UpdateLaw` reads a parameter as any law does. The `toward` functions of the growth requests close over model
    parameters, such as `alpha` of the graphlet arrival, and stay, since a request function reads a node, not the
    namespace.
  - physics: `epsilon` and `exponent` of the repulsion of `ActivePassiveFlockingSystem`, `reinvestment` and
    `birth_rate` of `EnergyReturnSystem`, `g` of the shallow water and the wave action, `c` and `kappa` of the
    Carleman gas on both movers, `Ra` and `Pr` of the buoyancy of Rayleigh-Bénard, and `temperature` of the noise of
    phase ordering. The constants of the active gels stay on the element, which their observable reads.
  - social: `group_strength` of the three multilevel selection systems, `activity` and `rewiring` of the coevolving
    voters and `beta` and `appeal` of the club, `internal` and `meeting` of the urban interactions, and the rates and
    times of the five traps of Meadows that their observables do not read. `SeparationInteraction` takes `activity` and
    `rewiring`, which every separation holds. The agent rule of `ThreeStateOpinionSystem` reads `sensitivity` with
    `system.get_parameter`, and `DietInteraction` takes `activity`, which its rule reads from the interaction.
- **Diffusivity by name.** `DiffusivityInteraction` reads a number `coefficient` as its parameter in place of a
  constant, so the compiled equations name it, such as `coefficient_conduction*laplacian(u_plate)` of
  `HeatDiffusionSystem`, where the doctests of the core showed `1.0`.
- **Left on elements.** Values that an agent rule reads by the name of the element, such as `reach` of the eaters, which
  `pairs(candidates='reach')` reads, values a general interaction reads from the agent, such as `turnover` of the
  insider sabotage, which `BirthDeathInteraction` drives, and per-member or observed values, as in phase 1.
- **Checks (R1).** The victory probability of the three multilevel selection systems, the groups of
  `GalamMajoritySystem`, the thresholds of `ThresholdAdoptionSystem`, the exponent and temperature of
  `UrbanScalingInteractionsSystem`, the populations of `KauaiPopulationSystem` and the flux of
  `GaugeNetworkAgentsSystem` are checked in `_check`, with messages that name the system. A check that needs the
  prepared complex or the default layers builds them in a private method shared with `_prepare`.
- **Names (N1).** The one-dimensional automata take `n_cells` in place of `size`, `AddingMachineSystem` and
  `CarryInteraction` `n_digits` in place of `digits`, the continuum traffic systems and `TrafficDensityEquationSystem`
  `n_cells` in place of `n`, the multilevel selection systems `n_cells` in place of `cells`,
  `StandardizedAgentsSystem` `n_agents` in place of `agents`, `SupplyChainDiffusionSystem` `n_buyers`, `n_factories`
  and `n_seeds`, and `EmploymentTakeoverSystem` and `InsiderSabotageSystem` `shape` in place of the side `size`.
  `ElementaryAutomatonSystem` keeps `size`, since the doctests of the core analysis and solvers call it.
- **Run settings in examples.** No doctest of these fields passes `until` to `simulate`. The gallery keeps its per-run
  end times, as the docs part of wave 4 decided.

### Wave 4: parameters of one-off interactions in economics and chemistry (7.3.4)

- **Which parameters move.** The pattern moves a model parameter of the system, a constructor argument of the system
  class, that only laws read. A constant of an element that the system never sets, such as the durations of the hilsa
  stages or the research time of the rice sector, stays on the element. So do the values the observables read, such as
  the demand of the commodity market or the price of the cocoa, and the values of agents that rules read through the
  agent view, which are per member values.
- **Chemistry.** The rate constants went to `k` of the reactions: the decay of cubic autocatalysis, the feed and the
  conversion of the Brusselator, the productions of Schnakenberg, the four channels of Schlögl's reaction, and the
  surface reaction of the catalyst pellet. The other parameters went to `params`: the scales `epsilon` and `delta`,
  `q` and `f` of the Oregonator on every reaction that reads them, `A` and `B` of Schlögl, `K` of the pellet, and the
  diffusivities of the Brusselator on its one-off diffusions. `MassExchangeInteraction` takes `params` like
  `Interaction`, so the feed and outflow of cubic autocatalysis hold `F` and the transfer of the pellet holds `h`. The
  elements `OregonatorElement`, `CubicAutocatalysisElement`, `SchloglElement`, `CatalystPelletElement`, and
  `BrusselatorElement` keep only their states. `SchnakenbergSystem` keeps `Du` and `Dv` on its element, since its
  general recipe holds them. Every trajectory is bit for bit the same as before.
- **Economics.** `BouchaudMezardWealthSystem` gives `sigma` to the returns and `J` with the mean degree to the exchange.
  `ExchangeRatesSystem` gives the rise of prices, the floating flag, and the volumes, prices, and elasticities of the
  balanced start to the four adjustments, and the economy keeps the world price, the import share, the demand, and the
  government spending, which the observables read. `CircuitInteraction` takes the shares and rates of
  `StockFlowConsistentEconomySystem` as its arguments, and the one-off updates of loans and sales take the ones they
  read, so the three sectors keep only their stocks. `CommodityCycleSystem` gives the elasticities and the construction delay to its flows, `CarDealerSystem` the
  delivery delay, `FisheryCapitalSystem` the cost, the growth goal, and the lifetime, `RiceFoodBalanceSystem` the land
  and population rates, and `CocoaSystem` the growth of the insects and the subsidy. `FoodSecuritySystem` gives the
  funding of research to the sector and the three targets to its partial adjustments as their `goal`.
  `HilsaFisherySystem` gives every stage the shares of its losses and catch, from the table `STAGES` or the system, and
  the egg deposition the eggs per nest. Every trajectory is bit for bit the same as before.
- **Left as they are.** The systems built on the general recipes (`OptimalConsumptionSystem`,
  `OptimalHarvestingSystem`, `OilEconomySystem`) and the agent models (`MetaphoriaSystem`, `ShopsSystem`,
  `SugarscapeSystem`, `PerishableGoodsDuopolySystem`, `TragedyOfTheCommonsSystem`), whose rules read per member values
  of agents. `BrockMirmanGrowthSystem` and the other systems whose observables read every parameter. The modules that
  only captured numbers in their laws, such as `TapCatalysisSystem`, or that already held their parameters on their
  interactions, such as `GaugeArbitrageMarketSystem`, `BoltzmannWealthSystem`, and `WilhiteTradeNetworksSystem`.
  `BeerGameSystem` keeps `theta` and the three delays on each echelon, since every echelon holds its own and four
  interaction classes and the one-off rates read them. Moving them would give those classes new arguments and leave
  `FactoryElement` with nothing of its own, a choice for the user.
- **Core finding.** The dispersion relation of `stability` reads the parameters of an interaction with `getattr`, so it
  fails on the entries of `params` of a one-off `Interaction`. It should read `_get_law_params()`. Its test builds a
  field element of its own with `a`, `b`, `Du`, and `Dv`, since `BrusselatorElement` no longer holds them.
- **Run settings of the gallery.** The gallery scripts of economics and chemistry give `until` and `dt` to the system,
  `System(..., until=...)` or `set_params(until=...)`, where every call on that system ran with the same settings, so
  no script passes `until` to `simulate` any more.

### Parameters on interactions everywhere (answer of the user, 2026-12-02)

- The user called reading the parameters of an interaction with `getattr` an antipattern, and answered the exceptions
  that phase 2 of wave 4 left on elements with "do the consistent thing the scikit learn way as discussed".
- Every model parameter lives on an interaction, in every system. Elements hold only states and values per member, as
  scikit-learn keeps `X` apart from the parameters of an estimator. No exception remains for the systems built on the
  general recipes, for model-level parameters of agent models, for parameters that observables read, for values that
  other general interactions read by element name, or for `BeerGameSystem`. The bounds a moved parameter had on its
  element become checks of the interaction that holds it.
- The library reads the parameters of a component through one route, `get_params` or its private engine counterpart,
  never `getattr` by a computed name, and a convention check reports such reads. Probes of optional attributes of our
  own components become declared attributes or `isinstance` checks. `getattr` stays only on objects of other libraries.
- Tasks 7.3.4.2 to 7.3.4.4 hold the work: the core first, then the fields.

### Wave 4, phase 2: biology (7.3.4.1)

- **Every parameter on the system.** A parameter that an element held as a default and its system did not take moved
  onto the system as a constructor parameter, with the default, the constraint and the description it had on the
  element, and the system gives it to the interactions that read it. So `set_params` and sweeps of the system reach
  every model parameter, and a parameter several interactions read stays one parameter, as `F` of Gray-Scott. The
  systems with many parameters, such as `DelayedDCVaccineSystem`, take them all, as the element did.
- **The forms of the move.** A propensity `p X` of a reaction whose one reactant is `X` became `k=p`, and one with no
  reactant `modifiers={'X': 1}` with `k=p`. A Michaelis-Menten rate or constant that only read a parameter, a dose
  that only read one, and the goal or time of a leaky integration became the number itself, a parameter of that
  interaction. Every other law reads `s.<name>` from `params`. `MichaelisMentenInteraction`, `DosingInteraction` and
  `LeakyIntegrationInteraction` take `params`, as `ReactionInteraction` does, for the functions of their namespace.
- **Helpers of the namespace.** A helper method that took the namespace of the target, such as `_get_room(target)`,
  takes the namespace of the interaction, reads the parameters as `s.<name>` and the states as `s.target.<name>`, and
  its calls pass `s`.
- **Indexed parameters.** The rates of `MultidrugResistanceSystem` per drug, `m1` to `eta3`, and of
  `DelayedMetastasisSystem` per site, `r1` to `g4`, which the interactions read with `getattr` on the element by a
  computed name, are parameters of the systems. The system collects them by drug or by site in plain mappings and
  tuples, and gives each interaction its own under one name, such as `params={'m': ...}`, or as its `k`, `vmax` or
  dose, so no parameter is read by a computed name. The elimination rate `alpha beta / k21` of each drug of
  `AngiogenesisImmunotherapySystem` is the `k` of its elimination, and the half-effect amount `u50` of each drug a
  parameter of the interaction its effect enters.
- **Inputs and schedules (answer of the user, 2026-12-02).** Model parameters live on interactions in every system,
  so the therapy inputs, such as `u`, `u1`, `u_ap`, `ud`, `uv` and `dose`, the schedules (`start`, `period`, `width`,
  `doses`, the hormone pulse, the meal, the exercise and the injury) and the applied current `I` of the Hodgkin-Huxley
  neuron moved too. A value that the builder of a system read from its element in Python, such as `tumour.period`
  for the schedule of a `DosingInteraction`, is read from the system, and one read inside a law is a parameter of its
  interaction. The weights `w`, `w1` and `w2` of the costs are parameters of the cost interactions.
- **Two variants of one system.** `CellCycleChemotherapySystem` builds one of two elements whose tables give the
  exits from the second and third compartments different values. The rates of the cycle without a dormant phase
  keep their names `l1` to `l3`, and those of the dormant variant are `l0`, `l1_dormant` and `l2_dormant`, with `b0`
  and `b1`, so each default stays the one of its table.
- **What stays on elements.** States, and values per member, such as `age`, the degrees `k` and shares `P` of degree
  classes, genomes, positions and homes. The controls that an `ObjectiveLaw` optimises, `u` of
  `OptimalChemotherapySystem` and `TumourImmuneChemotherapyElement`, and `u1` and `u2` of
  `OptimalImmunotherapySystem`, stay, since the law controls values of elements.
- **Waiting for the core.** The parameters that observables read, `tox_an` and `tox_im` of
  `AngiogenesisImmunotherapySystem` and the PSA weights `x1` to `x3` of the prostate systems, and the systems built
  on the general recipes, such as `MinProteinSkeletonSystem`, `BarkleySystem`, `QuenchedMeanFieldSISSystem`,
  `MetapopulationSystem`, `SIRVaccinationSystem`, `SteerableFeedbackLoopSystem` and the `DynamicalSystem` subclasses
  of combination therapy, wait for the core agent.
- **Not yet converted.** Elements whose parameters a dedicated interaction class or an agent rule reads still hold
  them, since moving them changes those classes and rules: the agent models of collective behaviour (flocks,
  foraging, herding, leadership, trails, colony optimisation), of ecology (agent predation, meadow, stigmergy, wolf
  sheep, sequential ecosystems) and of epidemiology (agents, adaptive networks, records, recurrent centres,
  differentiable COVID), the angiogenesis, cell-cycle invasion and off-lattice tumours of oncology, the neural
  populations, networks, fields, masses, plastic networks, excitable media and associative memory of neuroscience,
  the consumer-resource, microbial and speciation models of ecology, the assembly, drift, finite population,
  substitution and network models of evolution, the circulation, disease, distribution, exchange and transport
  models of physiology, the fates and Boolean majority nodes of systems biology, and the degree classes of
  epidemiology, whose `beta` and `lam` the mean fields read through pair namespaces. Each needs its interaction
  class or rule to take the parameter, read by an agent rule with `system.get_parameter(name)`.
- **Doctests.** A doctest that read a moved parameter from the first element reads it from the built system by its
  nested name, such as `get_params()['kill__km']`.

### Parameters on interactions everywhere: the core (7.3.4.2)

- **One route.** `BaseComponent._get_law_params()` is the one way the library reads the parameters of a component,
  as scikit-learn consumers call `get_params`. It gives the arguments of the constructor in their order, and the
  arguments of the constructors of the bases that a subclass passes on through keywords, which `get_params` misses
  since it reads the constructor of the class alone. `Interaction` adds the entries of `params`. The hooks of
  `BaseInteraction` (`_get_argument`, `_get_binding`, `_get_parameter_value`, `_get_parameter_symbol`,
  `_get_state_names`), the dispersion relation of `stability`, the replicate builder of the experiments, the binding
  helper and the plain values of the engine layout, the numbers of the pass compiler, the bound roles of
  `ReactionInteraction`, the rewriting compiler and the evolution of agents read through it. The checks of the
  solvers and of the general interactions that looped over literal names read their attributes explicitly, and
  `BaseSystem` reads its solver, backend and their arguments as attributes and copies the learned attributes of the
  built system one by one.
- **Dispersion relation.** It reads the parameters of every interaction through `_get_law_params`, so a one-off
  `Interaction(params=...)` has a dispersion relation, which a test of Fisher's equation shows.
- **Convention check.** `check_no_component_parameter_is_read_by_a_computed_name`, with a self-check, reports
  `getattr` with a computed name on `self` in a class derived from a component, a law, or an engine class (named by
  its suffix), or on a variable named `interaction`, `element`, `component` or `system`, in the core and the general
  systems. A view of the agents of a run, such as `AgentView.get_value`, is no component and keeps its dynamic reads,
  and laws, which are dataclasses, keep theirs. The fields hold 18 such reads today (biology 6, physics 7, and one or
  two in chemistry, economics, engineering and social), so the check covers them once the field agents fix them, by
  adding `Path('systems')` to `COMPUTED_READ_FOLDERS`.
- **General recipes.** `EquationInteraction`, `FlowInteraction`, `EncounterInteraction`, `EulerLagrangeInteraction`
  and `GradientInteraction` take `params` last, passed to `Interaction`, as `ReactionInteraction` does.
  `DynamicalSystem`, `ReactionDiffusionSystem`, `NetworkDynamicalSystem` and `StockFlowSystem` give
  `self._get_parameters()` to every interaction they build, through `_get_interaction_params` of `DynamicalSystem`
  for the first three, and the element holds only the states or the stocks. Every equation reads a parameter as
  `s.<name>`, and a coupling of `NetworkDynamicalSystem` as `s.<name>` beside `s.member` and `s.other`. A parameter
  is thus a parameter of every interaction of the system, such as `x_rate__rho`, `y_rate__rho` and `z_rate__rho` of a
  Lorenz system, and the system keeps one constructor parameter for it. Its compiled problem holds one parameter per
  interaction, so `parameters_` lists `x_rate.rho` and the others.
- **Observables.** The namespace of observables already holds the parameters of every interaction under its label, as
  it holds the states under their element, so an observable reads `s.fishing.q`, and `Observable(..., element=label)`
  reads the namespace of an interaction. A test shows an observable that reads the parameter of a one-off interaction
  and follows `set_params`.
- **Agent rules.** An agent rule reads a parameter of an interaction with `system.get_parameter(name)`, the route of
  `_get_parameter_value`, and its constant arguments through `_get_law_params`. No other route remains in the core.
- **Left in the core.** The probes of optional attributes with literal names, such as `getattr(problem, 'states',
  None)` or `getattr(operator, 'name', ...)` on Sage operators, about 200 in the core and the general systems, are
  untouched. Those on objects of other libraries stay, and those on our own components need declared attributes or
  `isinstance` checks, a step of its own.
- **What each field must change.**
  - A system built on `DynamicalSystem`, `ReactionDiffusionSystem`, `NetworkDynamicalSystem` or `StockFlowSystem`
    reads every parameter its `_get_parameters` returns as `s.<name>` in its equations, noises, diffusivities, flows
    and couplings, in place of `s.target.<name>` or `s.member.<name>`. States stay `s.target.<state>`. Its tests and
    doctests that read `system_.elements[0].values['<name>']` read `system_.get_params()['<state>_rate__<name>']`, and
    nested names change from `<element>__values` entries to `<interaction>__<name>`.
  - A system whose element holds a model parameter that an interaction reads moves it onto that interaction, with
    `params` of a one-off `Interaction` or of the general interactions above, or as an argument of its subclass, and
    reads it as `s.<name>`, as phase 1 did. A parameter that an observable reads moves too, and the observable reads
    `s.<interaction>.<name>`. An agent rule reads it with `system.get_parameter(name)`.
  - The 18 reads by a computed name listed by `_computed_reads` read through `_get_law_params()` or `get_params`, or
    through explicit attributes when the names are literal, and the check then covers `systems`.
  - A subclass that stores a parameter under another name than its constructor argument stores it under the argument,
    so `_get_law_params` finds it.
- **Ring of the elementary automaton.** `ElementaryAutomatonSystem` takes `n_cells` in place of `size`, as the other
  one-dimensional automata of the other-fields agent do, with the doctests of the automata analysis and the lattice
  solver, their tests, the gallery and the trajectory analysis spec.

### Parameters on interactions everywhere: physics and mathematics (7.3.4.2 to 7.3.4.4)

- **Recipe systems.** `DuffingSystem`, `DaisyworldSystem`, `SoilTemperatureSystem`, `PopulationPollutionSystem`,
  `CircleMapSystem`, `TentMapSystem`, `CDNMapSystem` and `NetworkDiffusionSystem` read every parameter as `s.<name>`
  and the states as `s.target.<name>`. Their doctests read `system_.get_params()['<state>_rate__<name>']`, or
  `<state>_map__<name>` for a map, and the gallery of the tent and CDN maps gives `x_map.mu` and `x_map.beta` to the
  analyses. The allowed values the pollution recipe gave its parameters became checks in `_check`.
- **Observables of parameters.** An element observable reads only the namespace of its element, so an observable that
  reads a parameter became an observable of the system labelled `<element>.<label>`, such as
  `Observable('region.food_per_capita', ...)`, which keeps the recorded name. Its helpers take the namespace of the
  element and the namespace of the interaction that holds the parameters, such as `_get_food(region, params, t)`.
  This covers the pollution, Daisyworld, net energy, Kepler, Keplerian dumbbell and nuclear quadrupole observables.
- **Interactions that took the parameters.** `LorenzInteraction` takes `sigma`, `rho` and `beta`,
  `RotationInteraction` `m`, `r`, `beta` and `H`, `GyroscopeInteraction` the six moments of inertia,
  `RotatingSwingInteraction` `J`, `m`, `n_chairs`, `a` and `l`, `HangingSwingInteraction` `rest` and `length`,
  `ClockPendulumInteraction` `m`, `l`, `M`, `rho`, `lam` and `theta_c`, `SupportSpringInteraction` `m`, `l` and `M`
  of both clocks, `ParametricPendulumInteraction` and `BlockSwingInteraction` `l`, `BulletImpactInteraction` `m`, `M`
  and `l`, `DumbbellMotionInteraction` `delta`, `epsilon` and `mu`, `QuadrupoleMotionInteraction` `B`, and
  `ShakenFrictionInteraction` `m`. The bounds of the element became `Annotated` bounds of the interaction arguments.
  `HamiltonianInteraction` takes `params` like `Interaction`, so the Kepler Hamiltonian reads `s.G` and `s.mass`.
  `EnergyReturnSystem` gives every rate of the sector to its flows and takes `decline`, `lifetime` and `death_rate`,
  which were defaults of `EnergySectorElement`, with checks in `_check`. `ImpulsiveOscillatorElement` drops `H`, which
  no law read. A schedule of a moved parameter names the interaction, such as `right_turn.r`.
- **Left on elements, values per member.** The mass of a body that a reusable force reads from each body, such as the
  springs, the wells, the accelerators and `MassPointElement`, the friction `gamma` of every Brownian particle, the
  noise `eta` of every flocker, the control `c` of every tipping element, the depth `E` of every trap, the curl of the
  wind at every site, and the weights `D` of the hypergraph nodes are values of a body or a member, as `X` holds one
  row per sample.
- **Left on elements, waiting for the core.** Three readers of the core read only element values:
  - A visual reads the parameters and states of its element, so the lengths of `CartPendulumElement` and
    `DoublePendulumElement`, the mass ratio `mu` of `RotatingFrameBodyElement` (the marks of the primaries), the
    geometry of the billiards, the disc radius and the percolation disks stay.
  - The member namespace of a group observable holds the values of one member and no interaction, so the constants of
    `ContractileGelSiteElement`, `PolarGelSiteElement` and `NematicGelSiteElement`, which the velocity observables
    read, and `Rd` of `QuasiGeostrophicSiteElement`, which the streamfunction observable reads, stay.
  - The `toward` weight of a growth request is lowered in the scope of the nodes, which does not declare the parameters
    of the interaction that holds the request. A weight that reads `s.alpha` fails with "A law of nodes uses the symbols
    alpha_graphlet, which are not declared", so the closures of `mathematics/networks/_growth.py` keep capturing the
    numbers, which a rebuild after `set_params` follows.
- **Reads by a computed name.** The seven of physics read named attributes: the coordinates and momenta of
  `HamiltonianInteraction`, the functions of the Stokesian mobility, the growth and lightning of the forest fire, and
  the goal, time and noise of the kinetic relaxation, whose `_evaluate` takes the value and the name of its symbol.
  The invariants analysis reads a role through the hook `_get_binding`. `COMPUTED_READ_FOLDERS` can cover `systems`
  once the other fields have fixed theirs.
- **Spacetimes.** `GeodesicInteraction` and the field equations of the metric cosmologies set `space_` to a prepared
  clone of their space, so the space the user gave is never prepared in place. `SpacetimeSpace` keeps its tensors in
  the module cache `DERIVED`, keyed by the text of the metric, of the coordinates and of the curvature flag, so a clone
  derives nothing that an equal space derived before. `derived_from_` and `_is_derived` are gone, and `_derive`
  returns the tensors.
- **Solvers and backends.** Every system class of physics and mathematics takes `solver_params` and `backend_params`,
  passes them on, and documents them, and the entries of `solver` and `backend` name the three forms.
  `incompressible_flow` takes `solver_params` and passes it to the `System` it returns.

### Parameters on interactions everywhere: biology (7.3.4.3, 7.3.4.4)

- **Recipe systems.** The biology systems built on `DynamicalSystem`, `ReactionDiffusionSystem` and
  `NetworkDynamicalSystem` read every parameter that `_get_parameters` returns as `s.<name>`, and the reactions that
  `MinProteinSkeletonSystem` builds in place of the equations take `params=self._get_interaction_params()`. A helper
  that took the namespace of the target, such as `_get_room(tumour)` of `DrugResistanceSwitchingSystem` or
  `_get_infections(cities)` of `MetapopulationSystem`, takes the namespace of the interaction. Doctests read a
  parameter by its nested name, such as `get_params()['u_rate__gamma']` of `BarkleySystem`.
- **Controls stay states.** The vaccination rate `u` of `SIRVaccinationSystem`, which its `ObjectiveLaw` steers, is a
  state of the element with its bounds, and the weights `a` and `b` of the cost are parameters of the `burden`
  interaction. The bounds of `beta`, `gamma`, `a` and `b`, which the element held as allowed values, are checks of
  `_check` of the system, since the equations are general interactions without checks of their own.
- **Constructors.** Every biology system takes `solver_params` after `solver` and `backend_params` after `backend`
  and passes them on, with the docstring entries of the core.
- **Reads by a computed name.** The six reads of biology, in the checks of `MichaelisMentenInteraction`,
  `LeakyIntegrationInteraction` and `StemCellDifferentiationSystem` and the shape check of the S-systems, read their
  arguments explicitly, and `_evaluate` of the leaky integration takes the value it evaluates. The convention check can
  cover `systems/biology`.
- **Interaction classes take the parameters.** A parameter that a dedicated interaction read from its target is an
  argument of that interaction, with the bound it had on the element as `Annotated`, which a system checks at
  `prepare`: the steering of boids and fish (`FlockingInteraction`, `HeadingInteraction`, `SchoolingInteraction`), the
  flights and swims, `EvaporationInteraction` (its rate is a number, no longer the name of a value of the target),
  `TermanWangInteraction`, the global inhibitor of LEGION, `NeuralMassInteraction` and `ThetaForcingInteraction`,
  `RotationInteraction`, `SpikeTraceInteraction`, `DelayAdaptationInteraction` (`tau0`), `ReservoirInteraction`,
  `SaturatingGrowthInteraction`, `MutualInhibitionInteraction` (`tau`), `ResistiveFlowInteraction` (the unstressed
  volumes and elastances of both chambers and the heartbeat), `VesselSizingInteraction`, `MetabolismInteraction`,
  `ContourUptakeInteraction`, `EllipticUmbilicInteraction`, `LateralInhibitionInteraction` and
  `NoisyMajorityInteraction`. A parameter that several interactions read is given to each, as the width and height of
  the torus of the boids, `phi`, `theta_x` and `kappa` of LEGION, and `beta` of the degree classes of SIR.
- **Agent rules.** Rules of interactions that hold the parameter read it with `system.get_parameter(name)`, such as the
  radii and weights of the boids, the turn and the swim of the Couzin shoal, the angular noise of its `deviation`,
  the deposit of the `marking` of the ants and the footprint of the walkers. `ZoneCouplingInteraction` reads a radius
  or a bound given by name from its own parameters, and takes `params` for a one-off use.
- **Rules of general agent interactions.** `MovementInteraction` and `BirthDeathInteraction` of the general systems do
  not take `params`, so the steps and conditions of the ants and the walkers, which are methods of their systems, read
  the parameters of the ready-made system, such as `self.attraction`, `self.outward` and `self.food_radius`, and the
  nest and the food follow from `shape`. The elements no longer hold them. Moving them onto those interactions needs
  `params` on the general agent interactions.
- **Observables.** `toxicity` of `AngiogenesisImmunotherapySystem` reads `s.elimination_an.tox_an` and
  `s.elimination_im.tox_im`, parameters of the two eliminations, and the system takes `tox_an` and `tox_im`. The PSA
  weights `x1` to `x3` of the intermittent androgen systems are parameters of both therapy switches, which take
  `params`, and the systems take them.
- **Degree classes.** `lam` of the SIS degree classes and `beta` of the SIR degree classes are parameters of the
  infection (and the contagion), and the pair namespace of the mean field carries them beside `member` and `other`.
- **Values per member stay.** Values that differ between members and are data of the run stay on elements, as the
  design of phase 2 says: the input `I`, mark `m` and link weights `W` of the Terman-Wang lattice, the excitabilities
  `eta` of theta neurons, the frequencies `omega` and adjacency `a` of the sepsis cells and links, the quotas `c` and
  powers `p` of the contour cells, and the informed weights `omega` of the shoal.
- **Glycolysis.** `GlycolysisInteraction` takes its rate constants as `params`, and its doctest builds it with
  `params=CONSTANTS`, while the extract holds only the concentrations.
- **Still on elements.** The agent models of ecology (agent predation, meadow, stigmergy animals, wolf sheep,
  sequential ecosystems) and of epidemiology (agents, adaptive and activity-driven networks, records, recurrent
  centres, differentiable COVID), the angiogenesis, cell-cycle invasion and off-lattice tumours of oncology, the
  consumer-resource, microbial and speciation models of ecology, and the assembly, drift, finite population,
  substitution and network models of evolution still hold model parameters on elements. Most of their rules run in
  `MovementInteraction`, `BirthDeathInteraction` or other general agent interactions without `params`, and several
  hold per-species vectors that the laws read member by member, so they wait for `params` on the general agent
  interactions and for a decision on per-member vectors of parameters.

### Parameters on interactions everywhere: economics, chemistry, computer science, engineering and social (7.3.4.4)

- **Recipe systems.** The systems built on `DynamicalSystem` and `StockFlowSystem` read every parameter of
  `_get_parameters` as `s.<name>`, and their doctests read a parameter by its nested name, such as
  `get_params()['T_rate__leak']`. The bounds the parameters had in `_get_allowed` are checks of the `_check` of the
  system, which holds the constructor parameter, since the interactions are the general `EquationInteraction` and
  `FlowInteraction`. `GrayScottSystem` and `SchnakenbergSystem` read `Du` and `Dv` from their diffusions.
- **Controls of optimal-control systems.** The effort of `OptimalHarvestingSystem` and the consumption of
  `OptimalConsumptionSystem` are values of the element, `_get_states`, since the `ObjectiveLaw` fits them, and the
  objective interaction takes the parameters as `params`, such as `welfare__rho`.
- **Observables.** An observable that read a parameter from an element reads it from an interaction through the
  namespace of the system, such as `s.saving.alpha`, so it is no observable of one element any more. It keeps its name
  as its label, `economy.output` or `race.desired_a`, where the name had the element. The observables of the crop and
  livestock household and of Kirman's market, which only the element namespace held, are `sale`, `purchase`,
  `fundamentalists` and the other names without the element. An observable of the process systems of engineering is a
  partial of `_observe`, which joins the stocks of the holder with the parameters of its flows, and the beer game reads
  the orders and shipments of an echelon with `partial(_get_orders_of, label)`.
- **Beer game.** `EchelonElement` holds only the stocks. `EchelonInteraction` takes `theta` and `dispatch_time`,
  `BreweryInteraction` `alpha`, `beta`, `desired` and `production_delay`, `RetailDemandInteraction` `dispatch_time`,
  and `SupplyLinkInteraction` `dispatch_time` and `shipping_delay`. The one-off rates take what they read, with the
  desired stock of the echelon whose orders they compute, `BeerGameSystem._get_desired`. `FactoryElement` and
  `RetailerElement` held only parameters on top of the echelon, so they are gone. A parameter several interactions
  read is one constructor parameter of the system and one entry of each interaction, as `F` of Gray-Scott.
- **Agent models.** Rules read model-level parameters with `system.get_parameter(name)`, and helper methods take the
  system view to do so. `LivingInteraction`, `ProductionInteraction` and `CommonsInteraction` of Metaphoria take the
  needs, ages, labour, credit terms and pricing steps of the people and firms, and `FoodMarketInteraction` and
  `LabourMarketInteraction` take the arguments of `MatchingInteraction` and their own, `need` and `steps` (the reserve
  of food, which the market reads as the highest price a person pays) and `maturity`, read in `_read`, which has no
  system view. `RegrowthInteraction` takes the regrowth as the number `growth` in place of the name of an agent value.
  The shops read the capacity, costs and step of the opening, the settlement and the price adjustment, and the system
  takes `unit_cost` and `adjustment`, which only the element held. The perishable products age at `tau_a` of the
  purchase. Per member values, such as the propensities of the settlers, the vision and metabolism of the foragers, the
  capacities of the patches, the quotas of the herders and the habits of the eaters, stay on the elements.
- **Sabotage and obesity.** The turnover of the insider sabotage is the daily death probability of its
  `BirthDeathInteraction`, `death=turnover / 365`, a number that interaction already takes, and the feelings, stress
  and skill parameters, which only the element held, are parameters of the system and of the one-off `workday`. The
  reach of the eaters is a parameter of the meals, which pass it as the distance `candidates` of `pairs`. Neither
  needed a change of the core or the general systems.
- **Traps.** The bounds that the traps lost in phase 2 are checks of their systems: the budget, lifetime, fix rate,
  times and delays, the margin, the strengths, and `bias < 1`. The margin and perception delay of the escalation, the
  desired state of the burden, and the goals and strengths of the policy resistance are parameters of their one-off
  interactions, read by the observables `race.desired_a`, `burden.symptom` and `standoff.compromise`.
- **Engineering components.** The mechanical interactions take masses as numbers: `SpringDamperInteraction` takes
  `m1`, `m2` and `params`, which the vibration harvester uses for the constants of its piezoelectric bar, and
  `TireInteraction`, `RoadInteraction`, `WheelLoadInteraction` and `BallastInteraction` take `mass` as a number in place
  of the name of an element value. `GktTrafficSystem` takes the variance prefactor `A0`, `dA`, `rho_c` and `d_rho`.
- **Computed names.** The five `getattr` reads by a computed name of these fields loop over literal pairs of names and
  attributes, and the policy resistance reads its actors explicitly.
- **Solvers and backends.** Every system constructor of these fields takes `solver_params` after `solver` and
  `backend_params` after `backend`, passed to `super().__init__`, with the docstring entries of the core.
- **Other conversions.** `DilutedHopfieldSystem` gives the inverse temperature to its logit choice as `intensity`, and
  the hierarchies of Bonabeau, the cognitive consistency, the undecided flows, the Simon text, the exposure and
  simplicial contagions, the Schelling relocation and the commons regrass give their rates to their interactions.
- **Left, for the user.** A group observable reads one member and no interaction, so the temperature of the customers
  of `PerishableGoodsDuopolySystem`, which the observable `m` reads per customer, stays on the element until the core
  lets such an observable read an interaction. `BirthDeathInteraction` takes numbers or functions but no `params`, so
  the upkeep and newborn energy of the herders of the tragedy of the commons, which its functions read, stay. The
  elements of the other models of these fields that still hold values that may be model parameters, such as the
  growth processes, the order books, the credit, firm and herding models, the trading economy, the commodity market,
  the car dealer, the labour market, the oligopolies, the fisheries, the rice sector and the plantations of economics,
  and the games, the bounded confidence, the diffusion, the persuasion, the Kauai residents and the watchmakers of
  social, are not converted, each needing a look at whether its values are per member.

### Parameters on interactions everywhere: one place per parameter, probes, and the core (7.3.4.2, wave 4 phase 3)

- **One parameter, one place.** A recipe built one interaction per state, flow, diffusion or coupling and gave each
  of them every model parameter, so a Lorenz system compiled `x_rate.rho`, `y_rate.rho` and `z_rate.rho` for one
  constant, and a calibration or an identification over `parameters_` saw three. The plainest fix is the one a
  scikit-learn estimator shows: one object holds the parameters of its model and everything that reads them.
  `EquationInteraction` gives the states of an element their equations, `equations` and `noises` by state, with
  `params`, and `FlowInteraction` moves amounts between the stocks of an element, `flows` by name as `(leaves, enters,
  amount)`, with `params`. `DynamicalSystem`, `ReactionDiffusionSystem` and `NetworkDynamicalSystem` build one
  `EquationInteraction` labelled `equations`, and `StockFlowSystem` one `FlowInteraction` labelled `flows`, so a model
  parameter is listed once, as `equations__rho` or `flows__k`, and compiled once, as `equations.rho` or `flows.k`.
  Equations still read a parameter as `s.<name>` and a state as `s.target.<state>`.
- **Diffusion and couplings are terms of the rate.** `_get_rates` of `DynamicalSystem` returns the equations, and
  `ReactionDiffusionSystem` and `NetworkDynamicalSystem` add `D laplacian(u)` and the sum of the couplings over the
  neighbours to the rate of their state. A split solver finds the Laplacian as the linear part of the rate, as it does
  for any rate, so the diffusion needs no interaction of its own. A coupling reads the namespace of the rate with the
  node as `s.member` and a neighbour as `s.other`, so it reads the parameters by name as before.
- **Kinetics written as reactions.** `_get_equation_interactions` now returns the interactions a subclass writes in
  place of equations, none by default, and the recipe always adds its interaction of the equations, which holds the
  parameters and the diffusion or couplings. A subclass whose kinetics are reactions returns them, each with the rates
  it reads, as the reactions of `SchnakenbergSystem` take `k=self.a`, and its `_get_parameters` returns only what the
  recipe's own terms read, such as the diffusivities. `_get_interaction_params` is gone.
- **Names that change.** A nested name of a recipe is `equations__<name>` or `flows__<name>`, in place of
  `<state>_rate__<name>`. The labels `<state>_rate`, `<state>_map`, `<field>_diffusion` and `<state>_coupling` are
  gone, and the trajectory names of flows stay `<element>.<flow>`, since every flow is a rate law labelled with its
  name. `loops` reads the flows as before.
- **What the analyses and experiments see.** Calibration, `identifiability`, `sensitivity`, sweeps and ensembles set
  parameters through `set_params`, so a recipe subclass is calibrated by its own constructor names, such as `rho`, and
  a built `System` by `equations__rho`. Both now move one compiled parameter. A test calibrates the rate of a decay on
  `DynamicalSystem` and checks that its system compiles `equations.k` alone, and the Lorenz test checks the three
  parameters and that `set_params(rho=...)` moves `equations__rho`.
- **System dynamics files.** The translator writes one `FlowInteraction` labelled `flows` for every module, the
  custom system and the subclass of `StockFlowSystem`. In the subclass of `StockFlowSystem` the interaction of the
  flows holds the constants, so an amount reads the namespace of the flow with the stocks of `s.target` merged in, and
  an auxiliary is an `Observable` of the system that reads the stocks under the label of the element and the constants
  under `flows`. The trajectory then records an auxiliary under its name alone, such as `prevalence`, and a stock or a
  flow under its element, such as `sir.infection`. The custom system of a module with rates beside flows still holds
  its constants on its element, a step of its own.
- **For the field agents.** The contract stays: recipe parameters are read as `s.<name>` and states as
  `s.target.<state>`. Three things follow from this part.
  - `EquationInteraction` takes `equations={'v': f}` in place of `state='v', equation=f`, and `noises` in place of
    `noise`, so `_conductances.py` of neuroscience writes
    `EquationInteraction('v_diffusion', target='medium', equations={'v': self._get_diffusion})`.
  - Tests and doctests of systems on the recipes read `system_.get_params()['equations__<name>']`, or
    `['flows__<name>']` on `StockFlowSystem`, and a check of the labels of the interactions finds `equations` or
    `flows`.
  - A subclass that overrides `_get_equation_interactions` with reactions gives each reaction the rates it reads, as
    arguments or `params`, and its `_get_parameters` returns only what the diffusivities or couplings read, as
    `MinProteinsSystem` must for its rates.
- **Probes of optional attributes (S2).** The literal probes of our own components became declared attributes or
  `isinstance` checks.
  - `_BaseEstimator._prepared`, `BaseComponent._declared_fields` and `_reports`, `DeclaredElement._declared`,
    `BaseSystem._prepared_from`, `BaseElement.values` and `BaseSpace.fill` are declared on their class with a default,
    so `prepare`, the caches, the reports of agent rules and the fill of a space are read as attributes. A solver
    reads its `method`, `method_params` and `dt` through `get_params`, the one route, since a declaration on the
    base would make every solver's `dt` optional.
  - `_Node` of the compilation gains `get_placement`, `get_layer`, `get_rank` and `get_own_space`, which read `on`,
    `layer`, `rank` and `space` of an element or a group and give `None` for an interaction or a Wiener process, in
    place of about thirty probes of `node.component` across the passes.
  - The spaces are read by type: `graphs_` and `hyperedges_` of a `NetworkSpace`, `class_axes_` of a `PhaseSpace`,
    and `n_dim_` of a `ContinuousSpace` where a cone needs it. A compiled element reads `element.element.space` and `on`
    and the `states` and `parameters` of a compiled element directly.
  - Problems are read by type: `BaseProblem` declares `states`, `parameters`, `symbols`, `agents` and `renewals`, and
    the readable equations, delays, reductions, events and backend come from a `Problem`.
  - `compilation_` is read from a `PassCompiler`, the deposits of a partition from a `MesaSolver`, the tags of a
    solver or a backend from a `BaseConfig`, and `position` and `period` of an interaction through `_get_argument`.
    The check of a group of rewritten elements reads `GroupElement` in place of the `size` that groups no longer
    have.
- **Probes that stay, and why.**
  - Objects of other libraries: the `name` of Sage operators and `is_numeric` of Sage numbers, `__name__`,
    `__metadata__`, `__value__` and `__dataclass_params__`, `base_ring` of a Sage domain, the `space_` of Mesa and
    the `cell`, `position` and `pos` of Mesa agents, and `removed_`, a flag the solver sets on Mesa agents whose class
    Mesa types.
  - Namespaces, which are no components: `t` of a namespace, the members of a namespace of a pair or a hyperedge, and
    `getattr(member, name)` of the agent and namespace views.
  - Laws, which are frozen dataclasses with different fields: `value` and `target` of a law.
  - Objects a public function takes as anything: the side of `check_compatible`, which may be a function, a class or
    tags, the object of `get_tags`, the value whose `_get_compiler` names a compiler, the rule whose `get_table` gives
    a table, and the module of an analysis whose `KINDS` it reads.
  - Layering: the compiler sits below the solvers and the systems, so it reads the `phases`, `max_dimension` and the
    settings of a Metropolis sampler of a solver, the `compilation_` of the inner compiler of a learning compiler, and
    `_get_composite` of a system by name. Importing the solvers or the systems there would make a cycle. In the same
    way `GeometryVisual` reads `filled`, `angle`, `dimension`, `bounds` and `prototiles` of the word and patch elements
    that name it as their visual, so it cannot import them.
  - `size_` of a space, which every space that counts its sites sets when prepared, the spaces of the fields such as
    `CayleySpace` among them, and which the others lack. A `hasattr` that asks whether an object was prepared, such
    as `hasattr(space, 'size_')`, is the scikit-learn idiom of `check_is_fitted`, and stays too.
- **No convention check for probes.** A check would need to know the type of the receiver of `getattr(x, 'name',
  default)`, which the syntax does not give. A list of names would flag `label`, `values` or `name` on objects of
  other libraries, and a list of allowed sites would be a suppression. The check of computed names stays the one
  route, and the probes are reviewed by hand.
- **Learned attributes of `BaseSystem.prepare` (S2), recorded.** `prepare` prepares the built `System` and copies its
  learned attributes after `_prepare`, since every subclass sets `system_` as the last step of its `_prepare`, after
  `super()._prepare`. A hook that ran after the code of the subclass would need either a rename of `_prepare` in every
  system class of every field, or machinery that wraps `_prepare` when a subclass is defined, which the rules forbid.
  Properties that read the learned attributes of `system_` would hide them from `vars`, which scikit-learn reads to
  tell a fitted object. So the copy stays in `prepare`, the one public method that `BaseSystem` writes over its base.

### Parameters on interactions everywhere: core gaps (wave 4 phase 4)

The field agents of phase 3 left model parameters on elements in five places where the core read element values
alone. Each gap closes through the one route, the parameter symbols of the compiled problem and `get_parameter` of
agent rules, with no wrapper.

- **Visuals.** A visual reads the parameters of the interactions whose roles bind its element beside the values of
  the element, by their short names. `BaseVisual._prepare` sets the learned attribute `value_names_`, the dotted name of
  every value the visual reads, from `_get_parameter_names(element, problem)`: the parameters of every interaction of
  `problem.interactions` whose `roles` bind the path of the element, then the parameters of the element, then its
  states. A value of the element hides a parameter of the same name, and a name that two binding interactions give to
  different parameters names neither. `BodiesVisual` passes these values by keyword to `positions`, `outline` and
  `marks`, `PointsVisual` and `MatrixVisual` find their states through `value_names_`, and `RerunObserver` evaluates
  an option written as an expression of parameters, such as `'R_0 / 2'`, over the same names. The attribute is not
  `names_`, which `LinearProgramVisual` already sets to the variables it charts. The suggested
  `s.<interaction>.<name>` would make the drawing name the label of an interaction, but the drawing is a class
  attribute of the element and the label is chosen by the system that builds it, while the interactions that bind the
  element are known when the problem compiles. Every visual function of the fields already takes `**_`, so the extra
  keywords reach them unchanged. Tests draw a pendulum whose length a one-off swing holds and evaluate a radius option
  from an interaction, each before and after `set_params`.
- **Observables of a group.** The expression of one member reads the namespace of its system beside the values of the
  member, so it reads a parameter of an interaction as `s.<interaction>.<name>`, as an observable of the system does.
  `ObservableEvaluator._get_reduction_getter` and the measures of `LearningCompiler` merge
  `problem.get_namespace(scope)` under the values of the member, and `Observer` merges its new
  `_get_scalars(scope)`, the namespace of the single elements and interactions with the references of their symbols,
  which `_get_system_value` now reads too, so a law that reads such an observable reads the parameter as well. A
  value of the member hides a component of the same name. Tests record an observable of a group that reads
  `s.drag.k`, after `set_params` too, and a law that reads it.
- **`toward` weights.** `TowardsPass` lowers a weight in the scope of the nodes and now adds the single reads of the
  scope of the law that holds the request, the parameters of its interaction and the single elements it binds, to the
  references of that scope, so a weight that closes over `s.alpha` reads `alpha_graphlet` as the parameter of the
  interaction. The reads of the nodes win a clash. A test grows a network whose weight reads `s.alpha` of its
  interaction and moves the joined node after `set_params`.
- **General agent interactions.** `MovementInteraction`, `BirthDeathInteraction`, `ChoiceInteraction`,
  `EvolutionInteraction`, `ImitationInteraction` and `MatchingInteraction` take `params` last, passed to `Interaction`,
  as `EquationInteraction` does. Their functions read an entry with `system.get_parameter(name)`, a symbolic utility of
  the choice reads it as `s.<name>`, and `get_params` lists it, so a system names it `<label>__<name>`.
  `MatchingInteraction` keeps `rule_params` for the settings of its rule, as `metric_params` of scikit-learn, beside
  `params` for the model. `ImitationInteraction` runs no function of the user, so its `params` serves a subclass that
  renames its probability through `_get_parameter`, and `RewritingInteraction`, whose laws read no parameter, takes
  none. Tests run a cost of a movement, a death, a utility of a choice, an evaluation of an evolution and a function
  run after every match, each reading a parameter of its interaction, before and after `set_params`.
- **Parameters per member.** `PerMember(role)` of `skcomplex.core.types` marks in `Annotated`, beside the allowed
  values, an argument of an interaction class that holds one value per member of the group the role binds, such as
  `r: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 1.0`.
  `BaseComponent._get_annotated_declarations` turns it into the shaped parameter declaration the engine already had,
  `shape=(role,)`, with the allowed values as its domain. A parameter shaped by one role gets an entry with one row per
  member, `ScopesPass._read_per_member` reads it with `ReadKind.MEMBER` in the scopes of its interaction, and the
  reduction lowering takes it for a member of the group its role binds. A law over the members of that group thus
  reads `s.r` as the value of its own member, and a reduction over that group from another group, such as
  `reduction(s.w * s.resources.R, weights=c)` of the consumers, reads the value of every member it reduces. The
  parameter is compiled once, `parameters_` lists `growth.r[i]`, a number stands for every member, and the domain and
  the shape are checked when the system prepares. Before this change a parameter shaped by one role read its first
  entry, and nothing used one. A one-dimensional array is not detected as a parameter per member, as matrices are by
  `_get_member_shaped`, because it already is a vector parameter of the dimension of the space, such as the stiffness
  of a trap along each axis, and a length equal to the size of a group cannot tell the two apart. `params` of a one-off
  `Interaction` holds no annotation, so a model with parameters per member writes its interaction class, as every such
  model of the fields does. An agent rule reads one component of a vector parameter with
  `system.get_parameter('r[3]')`, which needs no change. Tests run a growth at one rate per species, alone and beside a
  reduction over resources, and a reduction that reads the energy of every resource, each before and after
  `set_params`, and check the domain and the shape.
- **For the next field round, the exact form of each gap.**
  - A parameter a visual reads moves onto the interaction that binds the element, as an argument of its class or an
    entry of `params`, under the same name, and the visual function and the options stay as they are:
    `_get_cart_and_bob(y, theta, l, **_)` reads `l` of the cart pendulum interaction, `_get_double_bobs` reads `l1`
    and `l2`, `_get_primaries(mu, **_)` reads `mu`, `_get_disc_wall(radius, **_)` and the walls of the billiards read
    `radius`, `half_side` and `spacing`, and an option such as `'radius': 'radius'` reads the parameter of the
    interaction. The interaction must bind the element through a role. A static element that no interaction binds,
    such as the disks of `ContinuumPercolationSystem`, keeps its radius as a value per member.
  - An observable of a group reads a moved constant as `s.<interaction>.<name>` beside the values of the member
    `s.<value>`, such as `s.stress.zeta` for the constants of the active gels, `s.<interaction>.Rd` for the
    quasi-geostrophic sites, and `s.<interaction>.temperature` for the customers of `PerishableGoodsDuopolySystem`,
    where `<interaction>` is the label the system gives the interaction that holds it.
  - A growth request whose weight reads a parameter is written in the laws of a function of the namespace, with the
    parameter in `params` or an argument of the interaction: `Interaction('growth', params={'alpha': alpha}, laws=lambda
    s: [UpdateLaw(None, 1, request='add-node', request_params={'edges': m, 'toward': lambda node: ... s.alpha
    ...})])`, in place of a closure that captures the number, so `set_params(growth__alpha=...)` moves it without a
    rebuild.
  - An agent model gives its general agent interactions `params={'upkeep': ..., 'newborn': ...}` and its functions read
    `system.get_parameter('upkeep')`, such as the herders of the tragedy of the commons, the steps and conditions of
    the ants and the walkers (`attraction`, `outward`, `food_radius`), and the agent models of ecology, epidemiology,
    evolution and oncology. A method of a ready-made system that served as a rule reads the parameter from the system
    view in place of `self.<name>`.
  - A parameter vector that laws read member by member is an argument of the interaction class annotated with
    `PerMember('<role>')` and its allowed values, holding one value per member, and the laws read it as `s.<name>`:
    `m` and `e` of `ConsumerGrowthInteraction` with `PerMember('consumers')`, `w` read in the reduction over the
    resources with `PerMember('resources')`, `r`, `K`, `kappa` and `omega` of `ResourceTurnoverInteraction` with
    `PerMember('resources')`, and `b` of `MicrobialGrowthInteraction` with `PerMember('target')`. The system passes
    the vector it holds, and the element keeps only the states. An agent model gives the vector as a parameter of its
    interaction and reads one component with `system.get_parameter(f'<name>[{index}]')`, where `index` is what the
    vector follows, such as the species of the agent, since the ids of agents grow as agents are born.

### Parameters on interactions everywhere: physics and mathematics, phase 5

- **Visuals.** The lengths and masses of `CartPendulumElement` and `DoublePendulumElement` moved onto
  `CartPendulumInteraction` (`m1`, `m2`, `l`) and `DoublePendulumInteraction` (`m1`, `m2`, `l1`, `l2`), the mass
  fraction `mu` of `RotatingFrameBodyElement` onto `RotatingFrameMotionInteraction`, and the radius of
  `DiscBilliardElement` onto `DiscWallInteraction`, each under the same name, with the bounds of the element. The
  visual functions stay as they are and read the parameters of the interaction that binds the element. The energy
  observable of the restricted three-body problem became `Observable('body.energy', ...)`, which reads `s.motion.mu`.
- **Billiard tables.** A visual reads a parameter only when one interaction that binds its element names it, and the
  Sinai, mushroom and three-disk tables had one `BilliardWallInteraction` per wall. The geometry would then have been a
  parameter of every wall, five places for one number, and the visual would have found none. So
  `BilliardTableInteraction` replaces `BilliardWallInteraction`: one interaction labelled `walls` takes the `table` and
  its sizes `half_side`, `radius`, `width`, `height` and `spacing`, and sets one event per wall, labelled with the name
  of the wall as before. `radius` is the disc of the Sinai table, the cap of the mushroom, or the discs of the
  three-disk table, as the element held it, and `BilliardsSystem` passes `cap_radius` or `disc_radius`. The three
  elements keep only the position and the velocity, and the functions that draw their walls stay as they are.
- **Active gels.** The constants of `PolarGelSiteElement` and `NematicGelSiteElement` moved onto
  `PolarGelFlowInteraction` and `NematicGelFlowInteraction`, labelled `flow`, and the velocity observables read
  `s.flow.<name>`. `_get_velocity` and `_get_molecular_field` take the order parameter and the namespace of the
  constants. `ActiveGelsSystem._get_constants` gives the defaults of each order to the interaction and to the
  starting order alike. In `ActiveViscoelasticGelSystem` the friction, the viscosity, the stiffness and the active stress
  were read by the transport of the cells, the displacement of the gel and the velocity observable, so one interaction
  labelled `stress` now holds them and sets both rates, the displacement `u' = v` and the conservative transport
  `c' = -divergence(v c)` that `AdvectionInteraction` wrote before. The observable `v` reads `s.stress.<name>`.
- **Observables of fields with operators.** The velocities of the gels and the streamfunction of the gyres apply
  field operators, so `ExtendProblemPass._get_observed_kernel` lowers them, and it evaluated the expression over the
  namespace of the field alone, so `s.flow.eta` failed there although the group observables of phase 4 read it. It
  now merges `Observer._get_scalars` of the system that holds the observable under the values of the field, and its
  references, as `ObservableEvaluator` does. A test of the core records a field observable with an inversion that
  reads `s.scale.k`, before and after `set_params`. This is the one edit outside physics and mathematics, beside the
  double pendulum test of `BodiesVisual`, which now reads `value_names_` of the visual.
- **Double gyre.** `Rd` and the planetary gradient `beta`, which a closure over `self.beta` read, are `params` of the
  interaction `transport`, read as `s.Rd` and `s.beta`, and the streamfunction observable reads `s.transport.Rd`.
  `AdvectionInteraction` takes `params`, as the general interactions do. The curl of the wind is
  `curl: Annotated[npt.ArrayLike, PerMember('target')]` of `WindStressInteraction`, one value per site, so
  `set_params(wind__curl=...)` reaches it. The positive bound of `Rd` became a check of `DoubleGyreSystem`, since a
  one-off `params` entry holds no bound.
- **Growth of networks.** The weights of `BarabasiAlbertSystem` (`offset`), `VertexCopyingSystem` (`randomness`),
  `PopularitySimilarityNetworkSystem` (`exponent`, `temperature`), `GraphletArrivalSystem` (`alpha`) and
  `DuplicationDeletionSystem` (`new`) are written in the laws of a function of the namespace, with the parameter in
  `params` of the interaction that holds the request, and read as `s.<name>`. The counts and probabilities the engine
  reads from `request_params` as numbers, such as `edges`, `closing`, `inherit` and `parent`, stay numbers of the
  request, as the settings of a neighbourhood do.
- **Values per member that moved.** `eta` of every Vicsek and Ginelli flocker became
  `eta: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)]` of `HeadingAlignmentInteraction`,
  since every model gives one noise to the whole flock. `c` of the tipping elements became `c` of
  `TippingCascadeInteraction` with `PerMember('target')`, since the control is the forcing of the model, which the
  system gives per element. In the same way the forcing `f` of `VorticityElement` became the new
  `VorticityForcingInteraction`, and the potential `V` of `WaveFunctionElement` became `V` of
  `SchrodingerInteraction`, both per site. The radius of `FlockingAgentElement`, which the soft repulsion read as a
  number and the visual drew, is `radius` of the new `SoftRepulsionInteraction`, beside `epsilon` and `exponent`,
  whose neighbourhood of two radii follows `set_params` since it is an argument of the class.
  `EinsteinFieldEquationsInteraction` takes `params`, and the perfect fluid of `FLRWCosmologySystem` reads `s.H0` and
  the density parameters from them. The curvature of its space and its starting rate stay numbers that the system
  computes from the same parameters.
- **Values per member that stay, and why.** Each is a value of one member that differs between members in the model,
  as a row of `X`, or a state.
  - The mass of a body, and the length of a pendulum rod in `PendulumSystem` and `CoupledPendulumsSystem`, are read by
    every force on the body, the springs, wells, drags, swings and gravity pairs alike, so the body is their one place.
    `gamma` of a Brownian particle divides every force of an overdamped body, so it stays for the same reason.
  - The natural frequencies `omega` and time scales `tau` of oscillators are drawn per oscillator, the couplings `J`
    and the pattern of spin glasses, the trapping times `tau` of `TrapSiteElement`, the energies of the random energy
    levels and of the microstates, and the static charges `q` are quenched disorder, one value per member.
  - The weights `D` of the hypergraph nodes, the degrees, clusterings, communities and positions of network nodes,
    the capacity of a loaded node, the signs of links and the weights `w` of links come from the network, as the
    degree does. The positions `x` of latitude bands and sited oscillators, the centres of the traps of
    `HydrodynamicallyCoupledTrapsSystem`, and the species and activity marks of movers are values of one member.
  - The depth `E` of a trap walker and the coefficient `D` of a transient walker are states that jumps reset, and the
    energy `E(r)` of a dust shell is the profile of the Lemaître-Tolman-Bondi metric per shell, whose functions
    `EinsteinFieldEquationsInteraction` names after values of its target.
  - The percolation disks keep their radius, since no interaction binds them.
- **Blocked by the core.** Two moves need the core.
  - The constant `c` of `QuadraticMapElement` stays: as `c: Annotated[npt.ArrayLike, PerMember('target'), CC]` of
    `QuadraticMapInteraction` the compiler rejects `z² + c_escape`, since it splits the complex values of elements into
    real and imaginary parts but not those of interaction parameters. For the Mandelbrot set `c` is the point itself,
    a row of `X`, and for a Julia set one number.
  - `r` of `LogisticMapSystem` stays a value of `map`, because `replicate` and the vectorized `orbit_diagram` give each
    member of a replicated element its own value by the dotted path `map.r`, and they cannot vary a parameter of an
    interaction per member. Moving it needs `replicate` to set a `PerMember` parameter of an interaction.
- **Merge-level fix.** `LatticeGaugeFieldsSystem` read `n_dim_` of the lattice the user gave, which is no longer
  prepared in place since the cell complex prepares a clone, so it reads the prepared `space_` of the complex.
- **Left.** The scan for closures over `self.<parameter>` in the laws of the systems of physics and mathematics found,
  beside the gyres, the perfect fluid and the growth weights above, only settings the engine reads as numbers. It
  covers lambdas and methods that take a namespace `s`, `node` or `namespace`, so a law function under another
  argument name is not covered.

### Parameters on interactions everywhere: biology, phase 5

- **Agent models read their interactions.** The agent models of ecology (agent predation, meadow, stigmergy, wolf sheep,
  sequential ecosystems), epidemiology (agents, adaptive and activity-driven networks, recurrent centres,
  differentiable COVID), oncology (angiogenesis, off-lattice tumour) and evolution (assembly, drift, finite
  populations, substitution, networks) give the general agent interactions and their one-off rules `params`, and the
  rules read a value with `system.get_parameter(name)`, the parameter of the interaction that runs the rule. A value
  that several rules read is given to each, such as `activation` of the laying, the branching and the chemotaxis of
  the sprouts, or `food_radius` of the search and the arrival of the ants. The element keeps its states, and a view
  protocol left with no attribute, such as the views of prey, sprouts and vessels, is gone, its `isinstance` check with
  it.
- **Names that clash with an argument.** `params` cannot hold the name of an argument of its interaction, so the birth
  and death probabilities of the agent predation, which `BirthDeathInteraction` would read as `birth` and `death`, are
  `probability` of `prey_birth` and `predators_death`. The system keeps `birth` and `death`.
- **New constructor parameters.** A parameter that an element held as a default and the system did not take is a
  constructor parameter of the system, with the bound it had on the element: `sheep_gain`, `sheep_reproduction`,
  `wolf_gain` and `wolf_reproduction` of `WolfSheepSystem`, the maturities, reproductions, starvations, `memory` and
  `communication` of `StigmergicPredatorPreySystem`, the rates and thresholds of `TumourAngiogenesisSystem`,
  the mature volumes of `MangroveSuccessionSystem`, and `I_stimulated` and `I_unstimulated` of `LegionSystem`. The
  probabilities of the agent models and of the epidemiology agents gained their bounds on the system, which checks them
  at `prepare`, since a one-off `Interaction(params=...)` checks none.
- **Interaction classes take the parameters.** `GrassRegrowthInteraction` (`regrowth`), `PastureRegrowthInteraction`
  (`growth`), `GrazingInteraction` (`bite`), `AssemblyDiscoveryInteraction` (`k`, `alpha`), `KimuraDriftInteraction`
  (`Ns`), `ClimbingInteraction` (`n`, `k`, `seed`), `AutocatalyticGrowthInteraction` (`h`, `p`, `period`),
  `TumourGrowthInteraction` (the rates of Wang et al. and the spring length `s`), `CovidTransmissionInteraction` (the
  three transmissions and `gamma`), `SchoolingInteraction` (`omega`), `PioneerGrowthInteraction` and
  `SuccessionalGrowthInteraction` (the mature volumes they read, given to each), and the extinction of the sequential
  ecosystem (`threshold`).
- **Per-species vectors (`PerMember`).** `ConsumerGrowthInteraction` holds `e` and `m` with `PerMember('consumers')` and
  `w` with `PerMember('resources')`, read in the reduction over the resources, `ResourceTurnoverInteraction` holds `r`,
  `K`, `kappa` and `omega` with `PerMember('resources')`, and `MicrobialGrowthInteraction` holds `b` with
  `PerMember('target')`, as the core section gives. The same form serves `growth` of `CatalysisInteraction`, `psi` of
  the COVID agents, `h` of `SubstitutionInteraction`, which its fitness reduces over the loci, `omega` of
  `CellRotationInteraction`, `c` and `p` of `ContourUptakeInteraction`, `I` of `TermanWangInteraction` and `eta` of
  `ThetaNeuronInteraction`. `ConsumerElement`, `ResourceElement`, `MicrobeElement`, `MoleculeElement` and
  `ThetaNeuronElement` hold only their states. `NeutralBiodiversitySystem` of speciation needed no change: its species
  label is a state and the mutation already belongs to `NeutralReplacementInteraction`.
- **Values per member checked again.** A value stays on an element only when it is data of the run, as a row of `X`.
  - The sepsis frequencies `omega` are model parameters, one per cell, drawn from three system parameters, so they moved
    to `CellRotationInteraction` as `PerMember('target')`. The fixed connectivity `a` of the cytokine links stays: it
    tells whether a link belongs to the layer drawn for the run, as the edges of a graph do.
  - The quotas `c` and powers `p` of the contour cells are parameters of the uptake, one per cell, and moved.
  - In LEGION the marks `m` are the stimulus, the data the network segments, and stay. The input `I` of every
    oscillator is a parameter of `TermanWangInteraction`, one per oscillator, built from `I_stimulated` and
    `I_unstimulated`. The link weights `W` were the total weight `W` divided by the stimulated neighbours of a site, so
    `W` is a parameter of the excitation and the element holds `share`, the division that the stimulus alone fixes.
  - The excitabilities `eta` of theta neurons are parameters, one per neuron, and moved.
  - The informed weights `omega` of the shoal were `omega` for the informed fish and 0 for the others, so the element
    holds `informed`, 1 or 0, the data of who knows the direction, and `SchoolingInteraction` holds the weight `omega`.
    The drawing colours by `informed`.
  - The activities `a` of the activity-driven hosts are drawn per node from a power law and stay, data of the run as
    the degrees `k` and shares `P` of the degree classes. The wiring `inputs` and tables `table` of random Boolean
    nodes stay too: they are the network of the run, and the annealed variant redraws them as states.
- **Sweep of the other elements.** `StandElement` of the mangrove succession held the mature volume that the growth
  read, `HostElement` of the common networks the rewiring rate `w` that only the rewiring of `AdaptiveSISSystem` read
  (now `params` of `rewiring_source` and `rewiring_target`), `MasterSequenceElement` of the Eigen quasispecies `u` and
  `sigma` (now `params` of the selection and of every mutation), `EpidemicCenterElement` `a`, `recovery` and `e`
  (now `params` of both visits), and `PathCellElement` the number of `cells` that its drawing reads. The last needs
  `params` on `SequenceSamplingInteraction`, which takes it last as the general agent interactions do, and the drawing
  reads `cells` of the sampling that binds the residues. The other values of biology elements are states, controls
  that an `ObjectiveLaw` steers, or data per member: genomes, homes, positions, tree geometries, structures.
- **Rules of interaction classes.** Rules that read their own interaction by attribute read through
  `system.get_parameter`, so a value set during the run reaches them: `alpha`, `beta`, `rho` and `Q` of the ant colony
  optimisation, the radii, speeds and grazing of the shepherding, `p` and `gamma` of the colocation of EpiSims, and
  `p` of the competitive selection of Jain and Krishna. Integer settings that shape the run, such as the seed and
  length of the Tangled Nature couplings, the number of ants, or the round of a cut, stay attributes, and so do the
  five weights of the shepherding, a sequence that the compiler does not take as a parameter, so `get_parameter`
  cannot read it.
- **Gap of the core.** `ExtendProblemPass` evaluates an expression observable of a group in the namespace of the group
  alone, without the namespace of the system that phase 4 merged into `ObservableEvaluator`, so `field_share` of
  `OriginFixationWalkSystem` could not read `s.substitution.h`. It reduces the alleles with the fields as a function
  observable, as `coupling_share` does. Merging the namespace there too is left to the core.
- **Tests.** Tests that read a moved value from an element read the nested name, such as
  `get_params()['substitution__h']`, and the COVID gradient locates `spread.beta_household`. New tests run the wolf and
  sheep without reproduction and check that no count grows, and starve a consumer by raising its maintenance through
  `set_params`.

### Parameters on interactions everywhere: other fields, phase 5

This part finishes the rule in economics, social, chemistry, computer science and engineering, after the core gaps of
phase 4. Every element constructor of the five fields was listed with its arguments and every element the systems
build was read with the values they pass.

- **What moved, and how.** A model parameter that a rule reads moves onto the interaction that reads it, as an argument
  of its class with the bounds it had on the element, or as an entry of `params` of a one-off or general interaction.
  Agent rules read it with `system.get_parameter(name)`, and symbolic laws as `context.<name>`, the namespace of the
  interaction.
  - Economics. The Gibrat growth holds `mu` and `sigma`, the Kesten growth its four bounds, with a check that each
    lower bound is below its upper. The limit orders hold `fundamental`, `reversion`, `extrapolation` and `noise`, and
    the accounts the fundamental value too, since they value the shares at it before the first trade. The arbitrage
    transport holds `D`, `A_x`, `E` and `A_t`. The phone adoption holds `growth` and `threshold`, the triggering of
    the urns `rho` and `nu`, the combination `r`, and the choice of the El Farol bar `capacity`. The banking payments
    hold `spending` and `repayment`, the credit balance sheets `leverage`, `mean_return`, `volatility`, `entry`,
    `alpha` and `capital_ratio`, the toy firms' investment `gamma`, `phi`, `r` and `pbar`, and the herding `gamma` and
    `sigma`. The quotes of the double auction hold `ceiling` and `constrained`, the household demand `change` and
    `initial_price`, the shopping of fair food the premium and the three weights, the job offers the vacancy rate, the
    wage range (with a check of its order), the separation, the reservation wage and its decline, the Cournot best
    responses the demand, costs and cross holdings, and the indifference of the price points `alpha`, `beta` and
    `n_firms`. The commons purchase holds `upkeep` and `newborn` in its `params`, and `TragedyOfTheCommonsSystem`
    takes `newborn`. The stock growth of the harvesting holds `r` and `K`, and the quota harvest of the measurement
    errors `r0`, `sigma_r`, `K`, `error`, `step` and `restocking`.
  - Social. The coupling of Hegselmann-Krause holds `confidence`, the Deffuant encounters `confidence` and
    `convergence`, the adoption of the threshold system `reach`, the learning of the influentials its increment
    `learning`, the social impact `exponent` and `noise`, the cultural influence `features` and `traits`, the plays of
    the lattice and hypergraph games `temptation`, `noise`, `synergy` and the payoffs, rounds and mutation of the
    iterated dilemma, the Kauai sentiment `convergence`, `event_rate`, `cell_size` and `partners`, the execution of
    the priority queue `greed`, and the Watts activation `threshold`. The contributors held a noise that no law read,
    since the imitation takes its inverse as `intensity`, so it is gone.
  - Engineering. The cart pendulum motion holds `M`, `m` and `l`, and the driven oscillator `omega` and `zeta`, which
    the plain elements of the regulated plants held.
- **Parameters that observables read.** An observable that read a parameter of an element reads it from an interaction
  through the namespace of the system, the form of phase 4. Where several observables read the states and the
  parameters of one model as one namespace, a partial of `_observe` joins the namespace of the interaction that holds
  them with the stocks of the element, as the process systems of engineering do: the commodity market
  (`capacity_flows`), the car dealer (`cars`), the hilsa (`egg_deposition` and `weighing`), the rice sector (`sector`)
  and the cocoa plantation (`land_use`). The observables keep their dotted names, such as `market.price`, and lose `element=`. The
  food balance reads `s.land.crop_yield` and `s.people.food_per_capita`, the price points read `s.indifference.alpha`
  in their group observable, the oscillator energy `s.motion.omega`, and the sector indices of the purchasing power
  read the policies of `dynamics`.
- **Parameters several interactions read.** As `F` of Gray-Scott, such a parameter is one constructor parameter of the
  system and one entry of every interaction that reads it: the demand and price of the commodity market on both flows,
  the adult harvest and spawning time of the hilsa on the deposition and the spawning, the world price of the trade on
  the adjustments of `E` and `M`, and the fundamental value on the quotes and the accounts.
- **Parameters only observables read.** The import share, demand and government spending of the trading economy and
  the weights of the hilsa are read by no law. They sit on a one-off interaction without laws, `spending` and
  `weighing`, which compiles and follows `set_params`, rather than on an interaction they do not concern. The yield and
  the need per person of the food balance sit on the flows of the land and of the people, which they concern.
- **Vectors per member.** A vector the system takes as a model parameter moves with `PerMember('target')`: the costs of
  the Cournot firms and the task sizes and task counts of Hora and Tempus. The agent rules read one component with
  `system.get_parameter(f'cost[{index}]')`, where `index` is the position of the agent in its group, since these
  groups never gain or lose members. The policies of the purchasing power are six scalars `policy<i>` and
  `policy_time<i>` in `params` of `PurchasingPowerInteraction`, which takes `params` as the general interactions do,
  since an argument of a sequence type is no parameter and the names of the laws are those scalars.
- **What stays on elements, and why.** Values drawn at random per member are the data of the members, as rows of `X`:
  the volatilities of the guru traders, the budgets, budget shares and elasticities of the households, the weights of
  the goods traders, the persuasiveness and supportiveness of the social impact, the thresholds of the threshold
  adoption, the influence of the influentials, the willingness of the voters, the contrarians, and the per member
  values that phase 3 kept. Values that rules change are states, such as the quota of the herders and the reserve
  ratio of the banks, which their regulators set, the price rules of the toy traders, which evolve, and the bid of the
  shop residents, which the matching reads by name. The Watts threshold was documented as one per node or shared, but
  the system gives one number and an agent rule has no member index on networks, so it is a scalar of the activation.
  The tables of the fishing fleet of `FisheryCapitalSystem` were stored on its element and copied into the laws, so
  they are gone from the element and the laws take them from the system and the module constants, as every other table
  of the system dynamics models.
- **Perishables, left for the core.** The temperature of the customers of `PerishableGoodsDuopolySystem` could move to
  the choice, which reads it with `get_parameter`, but its group observable `m` reads it per customer, and the customers
  are Mesa agents. `ObservableEvaluator._get_agent_getter` passes the bare agent view to the expression of a group
  observable of agents, without the namespace of the system that phase 4 merges for compiled groups, so
  `s.choice.temperature` fails. The temperature stays on the element until the agent getter evaluates the expression
  over the agent view beside the parameters of the interactions at `p`, by their labels.
- **Process flows documented.** The four interactions of the process systems of engineering list every argument they
  took from their elements in phase 3, with the units of their systems.
- **Banking.** The tests of the fractional reserve banking and the credit network, which run long, pass, with the
  common banking package that the fire sales and the solvency share.

### The fields on one recipe interaction (7.3.4.2, wave 4 phase 4)

- **Names.** The doctests, tests and gallery scripts of the field systems on the recipes read `equations__<name>`, or
  `flows__<name>` on `StockFlowSystem`, and the compiled names `equations.<name>`, such as `equations.mu` of the tent
  map. Systems that build their own interactions keep their labels, such as `v_diffusion` of the Brusselator and
  `depreciation` of the fishery capital, since only the recipes changed.
- **Observables.** An observable of a recipe system reads the parameters as `s.equations.<name>`, in place of the
  label of one rate or map, such as `s.x_rate.q` of optimal harvesting, `s.k_map.n_traders` of Kirman's market, the
  wealth map of the crop and livestock household, the white daisies of Daisyworld, the population rate of the
  population and pollution model, the net saving of optimal consumption and the angle of the satellite transfer.
- **Reactions.** The Min proteins give every reaction the rates its propensity reads, `k_d` and `k_dd` to the
  attachment, `k_de` to the recruitment, `k_off` to the release and `lam` to the exchange, and their `_get_parameters`
  returns only the diffusivities `Dm` and `Dc`. Gray-Scott and Schnakenberg already did so.
- **Spacetimes.** `SpacetimeSpace` sets `axes_` to no axes, as the compiler now reads `axes_` of every continuous
  space where it used to probe for it. A spacetime has no box and places no points by axes.
- **Left.** The medium of the FitzHugh-Nagumo neuron reads its diffusivity from the system, and the elements of
  several fields still hold model parameters. This phase moves no parameters, and the next round converts them.

### Parameters on interactions everywhere: core follow-ups (wave 4 phase 6)

- **Cheap parameter reads.** `BaseComponent._get_law_params()` ran `inspect.signature` on the class and on every base at
  each call, and agent rules read parameters through it at every step, at about 0.6 ms per read. The names it reads are
  now computed once per class by the cached classmethod `_get_law_param_names()`, and `_BaseEstimator._get_param_names`,
  which `get_params` calls, caches the sorted constructor names per class the same way. The values are still read at
  every call, so `set_params` and attributes set after a read are seen. `RandomWalkerEpidemicsSystem` with 1000 walkers
  for 30 steps ran in 8.5 s before and 1.2 s after, and the profile of 200 walkers for 20 steps fell from 3.2 s to
  0.9 s, `_get_law_params` from 2.5 s to 0.13 s of it.
- **Only the parameters of the own constructor compile.** `_get_law_params` also returns the keyword arguments a
  subclass passes to its base, such as `form='exponential'` of `ExponentialGrowthInteraction`, so laws read the
  settings of the base. It also returned the numeric defaults of the base that the subclass never takes, so the
  exponential growth compiled `growth.K`, `growth.p`, `growth.h` and `growth.tau`. The new `_get_compiled_params()`
  leaves out every argument of a base that the constructor of the class does not take, and `BaseInteraction._get_declared`
  and the matrix detection of `LayoutPass` read it. A law that reads such an argument still reads it as the number it
  holds. The `LayoutPass` doctest now lists `growth.r`, `predation.a`, `predation.b` and `death.d`.
- **Group observables over agents.** `ObservableEvaluator._get_agent_getter` evaluated a group observable on the bare
  agent view. It now passes one namespace per agent: the values of the single elements and interactions of the system
  at the current `x` and `p`, nested by label as `get_namespace` nests their symbols (`_get_system_values`), with the
  states and parameters of the agent, read through `get_value`, over them. So `s.choice.temperature` reads the
  parameter of the interaction beside `s.s1` of the customer, and a value of the agent hides a component of the same
  name. The temperature of `PerishableGoodsDuopolySystem` moved from `CustomerElement` to `params` of the choice, read
  by the utility with `system.get_parameter('temperature')` and by the observable `m` as `s.choice.temperature`, and
  the system checks that it is positive.
- **Parameters per member in group observables.** Phase 5 merged the namespace of the system into field observables
  that apply an operator, but that namespace holds only single values, so `s.substitution.h`, one field per locus, was
  still missing. `BaseProblem.get_namespace(scope, group)` and `Observer._get_scalars(scope, group)` now also hold the
  parameters per member of the interactions whose role binds the group (`_get_member_parameters`), read per member, so
  the expression of one member reads its own value as `s.<interaction>.<name>`. `ObservableEvaluator` reads them as
  member arrays, and `ExtendProblemPass` and the observer of laws read them with `ReadKind.MEMBER`. The observable
  `field_share` of `OriginFixationWalkSystem` is now `s.s * s.substitution.h` summed over the genome, with no copy of
  the fields in a partial.
- **Complex parameters per member.** `LayoutPass._declare_shaped` declares a parameter per member of the domain `CC` as
  a complex entry with the real and imaginary part of every member in a row, read as `c_re + I*c_im`, as a complex
  value of an element. Scalar complex parameters were already split. `c` of `QuadraticMapElement` moved to
  `c: Annotated[npt.ArrayLike, PerMember('target'), CC]` of `QuadraticMapInteraction`, the point of every site of the
  Mandelbrot set or one constant for the Julia set, so `set_params(escape__c=...)` moves it.
- **Parameters per member of a single element, and `replicate`.** A parameter per member whose role binds a single
  element is a plain parameter of one value (`LayoutPass._binds_one`), and the shape check of `PassCompiler` lets it
  pass. So one interaction class serves one map and a group of maps. `_replicate_prepared` takes the path
  `<interaction>.<name>` of a parameter per member of an interaction beside the values of elements, and sets the
  values of the replicas on the clone of the interaction. `r` of `LogisticMapSystem` moved to
  `r: Annotated[npt.ArrayLike, PerMember('target')]` of `LogisticMapInteraction`, so its path is `logistic.r`, which
  `orbit_diagram`, the vectorized one included, the gallery and the user guide now use.
- **Sequence parameters.** A tuple of numbers stays a setting the compiler does not take, as the offsets of a stencil.
  `SystemView.get_parameter('weights[i]')` now falls back to the arguments of the interaction that owns the view and
  returns entry `i` of such a sequence, through `_get_law_params`. The shepherding reads its five weights this way.
  They were already arguments of `ShepherdingInteraction`, so `set_params(herding__weights=...)` reaches the rule.
- **One parameter in one place.** The laws of an interaction now read a parameter of another interaction of the same
  system as `s.<label>.<name>`, as observables do. `ScopesPass._get_scopes_of` adds to the scope of every interaction
  the single parameters of the other interactions of its system, by label, with their references
  (`_copy_with_interactions`), and a name of the scope, a role or a parameter of its own, hides an interaction of the
  same label. A read of `s.<label>` that names no interaction raises a `LabelError` that lists what the namespace
  holds, and a read of a parameter that the other interaction does not have raises a `LabelError` that lists its
  parameters. The dispersion relation of `stability` gives the laws the same namespace. Three systems are converted.
  The exchange rate of the trade reads `s.M_adjustment.world_price`, `s.PH_adjustment.home_price` and
  `s.PH_adjustment.inflation`. The pricing of the commodity market lives on `commodity`, where the capacity flows and
  the observables read it. The adult harvest and the spawning time of the hilsa live on `spawning`, and the egg
  deposition reads them as `s.spawning.<name>`.
- **FitzHugh-Nagumo.** The diffusion of the medium read `self.D` in a closure. It is now `params={'D': ...}` of
  `v_diffusion`, read as `s.D`, so `v_diffusion.D` is a parameter of the run.
- **Docstring.** The `PerMember` docstring is wrapped at 120 columns and names the reads of observables, the single
  element case, and complex values.
- **Not converted, and why.**
  - Gray-Scott gives `F` to `feed`, `washout` and `outflow`, which are `ReactionInteraction`s whose rate is the class
    argument `k`. To read `s.feed.k` a washout would need a `propensity` function and would still compile its own `k`,
    unused, which `set_params(washout__k=...)` would change to no effect. A plain fix is a rate constant given as a
    function of the namespace, or one interaction that holds the feed and both washouts.
  - The order book gives `fundamental` to `LimitOrderInteraction` and `AccountingInteraction`, both reusable classes
    whose agent rules read their own argument with `get_parameter`. Reading it from the quotes would need an agent
    rule to read another interaction, which `SystemView.get_parameter` does not, and would make the accounts depend on
    the label of the quotes. `opening` of the book is the first price, a different setting.
  - Schnakenberg and the Min proteins give each rate to one reaction already. The supplies `a` and `b` of Schnakenberg
    also set its starting state, and the rates of the Min proteins its uniform state, which the system computes from
    the same constructor values, as phase 5 kept for the curvature of the cosmology.
  - A scan with `ast` for a constructor attribute passed into two interactions of one method lists about 150 more
    places, most in oncology (`_stem_cells`, `_hormone_therapy`, `_immunotherapy`, `_combination_therapy`,
    `_cell_kinetics`), the neural masses, the conductances and the pendulums. Many are settings such as `mode`,
    `kind` or `side`, and many pass a constant into one-off interactions of many terms of one model. They are left to
    the field round that owns them, since another agent works in the fields.

## Ready-made systems build in `_build_system` (7.3.4.6)

- **The hook.** `BaseSystem` declares the abstract `_build_system(self)`, which returns the `System` of the
  components built from the model parameters. `BaseSystem._prepare` calls it, sets `observables_` and
  `initial_state_`, gives the built `System` the observables, and the solver and the backend with their arguments when
  they are not `'auto'`, prepares it, and sets `system_`, `states_`, `parameters_`, `equations_`, `form_`, `solver_`,
  `backend_` and `_prepared_from`. `BaseSystem` has no `prepare` of its own, so `prepare` is the one of the root,
  which calls `_check` and then `_prepare`, as for every other class.
- **The return type.** The base annotates the hook with `BaseSystem`, since `_system.py` imports `_base.py` and the base
  cannot name `System` without a cycle. Every subclass annotates it with `System`.
- **`System` itself.** A `System` compiles its own components in its `_prepare`, which sets `observables_`,
  `initial_state_`, `system_ = self` and `_prepared_from` itself and does not call the hook. Its `_build_system`
  returns the system itself, only because the hook is abstract. `System` overrides `_get_composite`, so nothing calls
  it.
- **Observables that depend on the model.** About thirty systems set `observables_` from their model parameters, or
  from the built `System`, such as the energy of a lattice of spins or the classes of a kinetic model. They now give
  these observables to the `System` they return, as `observables=` or `system.set_params(observables=...)`, and
  `observables_` is the parameter `observables` followed by those of the built `System`. A system that added its
  observables only when none were given keeps that with `() if self.observables else ...`, or returns the system
  unchanged when observables are given. A system that replaced the given observables, such as the gauge arbitrage
  market or Metaphoria, now adds its own after them, so an observable a user gives is no longer dropped.
- **`_get_composite`.** It builds the components of a copy with `clone(self)._build_system()`, as it prepared a copy
  before, so reading the tags before `prepare` changes nothing and draws nothing from a generator given as
  `random_state`.
- **Learned attributes the build needs.** `SIRSystem` in the mode `'agents'` sets `agents_` and `MetapopulationSystem`
  sets `graph_` before building, and the rules and hooks of the build read them. They set them at the start of
  `_build_system`, since `_get_composite` builds a copy without `_prepare`. `QuantumHeisenbergSystem` sets
  `initial_state_` from its model, which the build does not read, so it keeps a `_prepare` that calls
  `super()._prepare(context)` first.
- **Codemod.** A script with `ast`, kept out of the repository, turned 654 methods `_prepare` that ended by setting
  `system_` into `_build_system`: it renamed the method, dropped `super()._prepare(context)` and the `context`
  argument from the docstring, turned `self.system_ = X` into `return X` and dropped the bare `return` after it, and
  turned summaries that began with "Set" into "Return". The 28 that set other attributes or read `self.system_` were
  converted by hand. The template of the system dynamics module writer, the tests that write systems, and the user
  guide pages `share`, `system_classes`, `build_a_custom_system`, `core_components/systems` and `CONTRIBUTING.md`
  follow.
- **Convention check.** `check_systems_build_only_in_build_system` reports every class whose name ends in `System`
  outside `src/skcomplex/core` that defines `prepare` or sets `self.system_`, with the self-check
  `check_system_builds_are_named`.
- **Agent rules read another interaction.** `SystemView.get_parameter('<label>.<name>')` reads a parameter of another
  interaction of the system of the owner, as a law reads `s.<label>.<name>`, also in a nested system. An unknown
  label, or a parameter the interaction does not have, raises a `LabelError` that lists the labels or the parameters,
  as the law route does. The order book now gives `fundamental` only to `LimitOrderInteraction`, labelled `quotes`,
  and `AccountingInteraction` reads it as `quotes.fundamental`, so `accounts__fundamental` is gone. `opening` of the
  book stays, since it is the first price of a general matching, a setting of its own.

### Parameters on interactions everywhere: economics, social, chemistry, computer science and engineering, phase 8

- **Values per member of agents.** The values that phase 5 kept on the elements as data per member are parameters per
  member, `PerMember('<role>')`, of the interactions that read them: the volatility `sigma` of every guru trader on the
  market, the budget, the budget share `alpha` and the elasticity of every household on the demand, the persuasiveness
  and the supportiveness on the social impact, the threshold of every adopter on the adoption, the willingness on the
  willing majority, and whether a voter is a contrarian on the voting. The influence of the influentials is an entry of
  `params` of the one-off `learning`, a vector that `get_parameter('influence[i]')` reads. The Watts threshold is a
  parameter per member of the activation again, so a number gives one threshold to every node and an array one per
  node, as the model of Watts allows.
- **The member index.** An agent rule reads one value with `system.get_parameter(f'<name>[{index}]')`, where `index` is
  the place of the agent in `system.get_agents(role)`, as the Cournot firms did in phase 5. These groups never gain or
  lose members, so the place of an agent is its member index. A rule that runs per agent, `UpdateLaw(s.target, rule)`,
  has no index, so the learning and the caring of the influentials are now system rules, `UpdateLaw(s, rule)`, that
  walk the agents in a random order, and the Watts activation builds the thresholds by agent id before
  `_update_agents`, whose `get_next(agent, system)` has no index either.
- **Weights of the barter.** `ExchangeInteraction` holds the Cobb-Douglas weights as `first_weight`, `second_weight` and
  `third_weight`, one per good of `goods` in order, so the goods traders and the barterers share it. `cobb_douglas`,
  `marginal_rate` and `trade_goods` take the weights as numbers in place of the names of agent values. The group
  observable `utility` read the weights per agent, which an observable of an agent group cannot read from an
  interaction, so the exchange sets the logarithm of the utility of every trader as the state `utility` at the end of
  every step, the systems give its starting value, and the observable and the visual read that state.
- **One place for a shared value.** Gray-Scott holds `F` on one interaction, `flow`, with the feed of the substrate and
  the washouts of both species, `flow__F`, so `feed__k`, `washout__k` and `outflow__k` are gone. The outflow of
  `CubicAutocatalysisSystem` reads `s.feed.F`. The time scales of the Oregonator live on a lawless interaction
  `scales`, `scales__epsilon` and `scales__delta`, since every reaction reads them and none owns them. The road, tire,
  wheel load and ballast forces of engineering take `mass` as the path of the parameter that holds it, such as
  `'suspension.m2'`, so the masses live only on the spring dampers. The relaxation of `PayneSystem` reads `vmax`,
  `rho_max` and `tau` of `flow`. The loans and sales of `StockFlowConsistentEconomySystem` read the shares of
  `circuit`, the price adjustment of the shops reads `settlement.unit_cost`, and the growth of the urban interactions
  holds `population`, which the bridging reads.
- **Left, and why.**
  - Observables and visuals of agent groups. `ObservableEvaluator._get_agent_getter` passes the single values of the
    system, `entry.members is None`, and the values of the agent, so a group observable of agents cannot read the
    value per member of an interaction for its own agent. The core needs either the member index of an agent or the
    parameters per member of the interactions bound to the group in that namespace, as compiled groups have since
    phase 6. The utility of the barter works around it with a state. An agent view that knows its member index, or
    `SystemView.get_parameter(name, agent)`, would also serve rules that run per agent and `_update_agents`.
  - Shared values in reusable classes. The `need` of Metaphoria is an argument of `LivingInteraction`,
    `ProductionInteraction` and `FoodMarketInteraction`, and `labour` of `ProductionInteraction` and
    `CommonsInteraction`. The food market reads `need` in `_read`, which has no system view, and the others are
    reusable classes, so reading one holder would bind them to its label. The beer game keeps `dispatch_time` and
    `mail_delay` on several interactions, as phase 5 decided. Derived values, such as the infection rates of the
    simplicial contagion computed from the recovery and the prices of the trade computed from the exchange rate, are
    different parameters and stay.
  - Element values not yet audited one by one in this phase: the reservation values of the double and adaptive
    auctions, the vision and metabolism of the foragers and the capacities of the sugar patches and pastures, the
    settlers and plots of Metaphoria, the income and class of the phone adopters, the strategies of the minority and El
    Farol players, the residents of Kauai and the eaters of the obesity model, the employees of the sabotage, the
    patterns of the diluted Hopfield network, the input weights of the echo state network and the Hebbian weights of
    the Hopfield network, and the capacities of the process systems of engineering.

### Parameters on interactions everywhere: physics and mathematics, phase 8

- **Masses (decided by the user, 2026-12-03).** A body holds only its position and velocity. The new
  `InertiaInteraction` of `physics.common.particles` holds `mass: Annotated[npt.ArrayLike, PerMember('target')]` and
  sets no law, and every force on the body divides by `s.<masses>.mass`, where `masses` is an argument of the force,
  `'inertia'` by default. `RestoringForceInteraction`, `DampingInteraction`, `LinearDragInteraction`,
  `ConstantForceInteraction`, `PeriodicForceInteraction`, `LennardJonesInteraction`, `LangevinThermostatInteraction`,
  `PotentialEnergyInteraction` and its subclasses, `ExponentialWellInteraction` and `MagnetInteraction` take
  `masses: str`, and the forces between two bodies, `SpringInteraction`, `ElasticLinkInteraction` and
  `GravityInteraction`, take `masses: tuple[str, str]`, one label per body. The argument is not named `inertia`,
  since `GradientInteraction`, the base of `PotentialEnergyInteraction`, already takes `inertia: bool`.
  `MassPointElement` only added the mass to `PointElement`, so it is gone, and `GasMoleculeElement` and `BeadElement`
  derive from `PointElement`. Systems of separate bodies, the N bodies, the spring chain and the two masses on
  springs, give every body its own `InertiaInteraction`, labelled `inertia_<i>`, `first_inertia` and so on, since
  each mass belongs to one body.
- **Pendulums and clocks.** `PendulumSwingInteraction` holds `mass` and `length` per pendulum, and
  `PendulumSpringInteraction` reads them as `s.<swing>.mass` and `s.<swing>.length` through `masses`, the labels of
  the two swings. `SupportSpringInteraction` reads `m`, `l` and `M` from the `ClockPendulumInteraction` of every
  clock, and `BulletImpactInteraction` reads the rod length of `BlockSwingInteraction` through `swing`. The stick-slip
  model is one interaction, so `StickSlipInteraction` holds its mass `m`, as the Lagrangian interactions of phase 5
  hold theirs.
- **Overdamped bodies.** `FrictionNoiseInteraction` and `ThermalNoiseInteraction` hold the friction
  `gamma: PerMember('target')` of the bath, and the optical trap and the ratchet forces divide by
  `s.<friction>.gamma`, with `friction='bath'`.
- **Core, read per member.** `ScopesPass._copy_with_interactions` read only single parameters of other interactions.
  It now also adds a parameter per member of another interaction whose role binds the group the laws run over, read
  with `ReadKind.MEMBER`, so a force on a gas reads the mass of its own particle. `LammpsSolver` reads the mass of an
  atom type from the parameter `mass` of the interaction that binds the group, and reports a group of several masses
  as before. `GradientInteraction` reads the mass through the hook `_get_mass(namespace, role)`, which
  `PotentialEnergyInteraction` overrides, and whose default keeps the value `m` of the member for the other fields.
  These are the edits outside physics and mathematics, beside the LAMMPS core test, which gives the gas an inertia.
- **Frequencies, couplings, quenched values.** `PhaseRotationInteraction` holds `omega`, `StuartLandauInteraction`
  `omega` and `tau`, and `WinfreeMeanFieldInteraction` `omega`, all per member, and the phase oscillator elements hold
  only the phase. The group observables of the heterogeneous coupling read `s.flow.tau`. `BondSamplingInteraction`
  holds the four couplings per spin, and the new `MattisSamplingInteraction` also the pattern, which the overlap reads
  as `s.sampling.pattern`. `BoltzmannSumInteraction` holds the random energy levels per level, the new
  `DustShellsInteraction` the energy per shell of the Lemaître-Tolman-Bondi ball, and
  `LatitudeEnergyBalanceInteraction` the sine of the latitude of every band. `EinsteinFieldEquationsInteraction` now
  resolves a function of the ansatz against a state of the target and then a parameter of the interaction.
- **Static charges.** No law read the charges of `LatticeGaugeFieldsSystem`, only the Gauss residual, so
  `StaticChargeElement` is gone. The charges are the parameter `charges` of `MaxwellInteraction`, one value per site,
  and the residual reads them from it through `get_params` (answer of the user, 2026-12-03).
- **Weights of links.** The weights `w` of the Kuramoto links were always 1, and a weighted graph would give them, so
  the network Kuramoto system has no group on its edges and `EdgeCouplingInteraction` reads no weight.
  `LinkElement` then served only the group of the triangles of the topological Kuramoto system, whose order
  parameter reduces over it, so it moved there as `TriangleElement`, which keeps the unit weight `w` since the core
  cannot reduce over a group that holds no value.
- **Left, blocked by the core.**
  - Lattice rules with a neighbourhood, `UpdateLaw(..., neighborhood=...)`, read only states of the lattice group, so
    the potential `U` of the master equation on a ring and the trapping times `tau` of the trap sites, which the
    rules read at the neighbours, stay on the elements.
  - A parameter per member holds one number per member, so the trap centres of the hydrodynamically coupled spheres,
    a vector per sphere, stay on the element.
  - A reduction over the members of a hyperedge reads a parameter per member of the interaction at the focal member
    only, so the weight `D` of the hypergraph walker stays on the nodes. Moving it changed the run.
  - The edge of a coupling along edges is no declared role, so a parameter cannot be per edge, and the signs of the
    regulated links and the regulator counts of the signed links stay. The species of the nonreciprocal movers are
    read at the neighbour as `s.target.other.species`, which a parameter per member of an interaction does not give.
  - The capacity of a loaded node stays, since the overload removes nodes, and the parameters per member of an
    interaction do not follow a change of the members.
- **Left, and why.** The active marks of the active and passive agents are read by a function observable from the
  values of `agents.active`, so moving them needs that observable to read a parameter. The degrees, clusterings,
  betweennesses and communities of the network nodes come from the graph, and belong to the space, which has no way
  to give them to laws yet. The percolation disks keep their radius, since no interaction of that system reads it.

### Parameters on interactions everywhere: biology, phase 8

- **Learned attributes the build needed.** `SIRSystem` in the mode `'agents'` merges `mode_params` with `AGENTS` inside
  `_build_system` and passes the settings to `_get_travellers`. The rules of the travellers read `tau`, `days`, and
  `m` with `system.get_parameter`, as `params` of the interactions `infection`, `recovery`, and `travel` that run
  them, so `agents_` is gone and the rules are static methods. `MetapopulationSystem` returns the given graph or a
  Barabási-Albert graph drawn from the random state from its hook `_get_graph`, and `_get_states` sizes the
  compartments from `n_nodes` or the given graph, so `graph_` is gone. The base calls `_get_graph` twice, in the check
  of the equations and in the element, so a generator given as `random_state` draws two graphs and the element keeps
  the second. An integer seed draws the same graph both times, as before.
- **Values per member checked again under the decision of 2026-12-03.**
  - The activities `a` of the activity-driven hosts are a parameter per node of the new
    `ActivityFiringInteraction` (`a: PerMember('nodes')`, `m`), which runs the firing on every node, so
    `ActiveHostElement` holds `i` alone and `set_params(firing__a=...)` moves them. A run with the same seed is equal
    to the one before.
  - The degrees `k` and their probabilities `P` of the degree classes are parameters per class of the new
    `DegreeClassInfectionInteraction` (`beta`, `k`, `P`, `compartments` of `'sis'` or `'sir'`), shared by
    `HeterogeneousMeanFieldSISSystem` and `HeterogeneousMeanFieldSIRSystem`, so it lives in `biology.common.networks`,
    since one system module may not import another. The SIR classes had an `infection` and a
    `contagion` that both read `beta`, `k`, and `P`, now one interaction with the laws of `s` and `i`, and the
    observables `infected` and `recovered` read `member.infection.P`. A reduction over the target group reads the
    value of every member it reduces, so the mean field is `reduction(k P rho, over=s.target)`. A reduction over
    `s.target.other` reads the own value of the member for every term, which gave wrong runs, so it is not used.
  - The inputs and truth tables of the random Boolean nodes are arguments `inputs` and `table` of
    `TruthTablesInteraction`, tuples of rows that the compiler does not take, read by the update in Python as it read
    the columns before. `RandomBooleanNodeElement` holds `x` alone, a quenched interaction without both raises a
    `ValidationError`, and `set_params(functions__table=...)` reaches the update, which a new test checks.
  - Left: the connectivity `a` of the sepsis links and the marks `m` and shares `share` of LEGION are read at the ends
    of a pair along the edges. A parameter per member of the links, shaped by a role that binds the group on the
    edges, compiled but every link read 0, and the core reads a parameter per member by the row of the scope, so the
    ends of a pair cannot read their own value. The core needs a read of a parameter per member at `s.source` and
    `s.target` of a pair, or along the edges, before they move. The informed fish of the shoal, the homes and
    workplaces of the commuters, and the goals of the trail walkers are read by agent rules from the agent view, and
    `system.get_parameter` returns a single value, or one entry by an index the rule does not know. They stay until
    a rule can read the value of its own member. The open neighbours of the invasion lattice and the geometry of the
    branching vessels are structure of the space. The other values of biology elements are states.
- **Shared values.** A constructor attribute given to two or more interactions now lives on one, and the others read
  it as `s.<label>.<name>`, or `system.get_parameter('<label>.<name>')` in a rule. Helpers that read a shared value
  take the namespace that holds it, such as `_get_receptor_growth(receptors, psi1, phi1)` of the prostate, which the
  normal growth calls with `s` and every other interaction with `s.normal_growth`.
  - Oncology: the prostate androgen receptor (the activations, half saturations, crowding, and volume on
    `normal_growth`, `psi4` on `normal_death`, the dependent rates on `dependent_division`), the continuous and Ideta
    androgen suppressions (`U0` and `du` on `androgen_production`, `b` on `dependent_growth`), the cell quota (`rm`
    and `q1` on `dependent_growth`, `q2` on `independent_growth`, `n` on `to_independent`, the uptake rates on
    `dependent_uptake`), tamoxifen (`Asat` on `g1_exit`, `V` on `drug_kill`), anti-PD-1 (`rho_r` and `du1` on
    `activation`), the DC vaccine (`g3` as `km` of `cytotoxic_priming`, `tau2` on `primed_expansion`, `tau3` on
    `antigen_expansion`), the immune suppression, the three stem-cell systems, the five combination therapies, the
    cell cycle and erythropoiesis, the oncolytic virus with dendritic cells, and `activation` of the angiogenesis on
    `laying`.
  - Reactions that shared a rate constant are one interaction of rate laws, since a `ReactionInteraction` compiles
    its own `k`: the transit of the damaged cells of the radiosensitizer (`transit.m1`, and the damaged division is
    part of `growth`), the degradation of both quotas (`degradation.d3`), the clearance of the secondary site of the
    metastasis, the elimination of both drugs of the angiogenesis immunotherapy (with `alpha_*` and `beta_*` in
    place of the product `k`, reading `s.redistribution_*.k`), and the growth, the mutations per drug, and the kills
    per drug of the multidrug resistance (`growth.r`, `mutation_<drug>.m`, `kill_<drug>.a`, and `kill_1.Uth`). The
    Goodwin oscillator has one `synthesis` and one `degradation` for all stages. A Michaelis constant or a maximal
    rate shared by several `MichaelisMentenInteraction`s is given to the others as `km=lambda s: s.<home>.km`, which
    the class takes, in the circadian clock, the phosphorylation loop, the DC vaccine, the resting and hunting cells,
    and the metastasis.
  - Other fields: `c0` and `kappa` of the adaptive response costs, the meal duration and the Hill constants of the
    glucose control, `mu` of the polyhomeostatic neuron, and `food_radius` of the foraging ants on `search`.
  - Computed-name `getattr` reads on namespaces in the multidrug resistance, the metastasis, and the angiogenesis
    immunotherapy became `vars(namespace)[name]` or explicit arguments.
  - Not converted, and why. A value given as the argument of a reusable interaction class to two instances or two
    classes stays on each: `C` of the four Hodgkin-Huxley currents, `beta` of both sepsis couplings, `sigma` of the
    resident and invader maps, `alpha` of the neutral birth and death, `n` of the consumer growth and the resource
    turnover, `km` of both exchanges of the regulatory FBA, `l_3` of the flanking and encirclement of the swarm,
    `tau` of the winner-take-all units, the mature volumes of the mangrove growths, and the networks that build one
    element and one interaction per neuron or unit (the delayed LIF, the adaptive delays, the binary ant decision, the
    stigmergic decay). The class would need an argument that is a function of the namespace, as `km` of the
    Michaelis-Menten reaction, or the model one group with one interaction. The dosing schedules (`period`, `width`,
    `start`, `doses`) and the neighbourhood radius `R` of the swarm shape the breakpoints and the neighbourhoods of a
    run and stay settings. The scan also lists branches of one `if`, such as the flat and spatial boids, which share
    nothing.
- **Arguments of bases.** The biology interaction classes that pass arguments to a base pass settings, names of their
  own parameters, or their own parameters, such as the radii of the flocking, so the phase 6 change of what compiles
  lost no parameter in biology.
- **Out of scope.** `tests/core/analysis/test_automata.py` reads `nodes.table` and `nodes.inputs` of the random Boolean
  nodes in two tests, which now read `np.asarray(system_.get_params()['functions__table'])` and the inputs the same
  way.

### Parameters on interactions everywhere: agent members and the last values, phase 9

- **The value of one agent.** `SystemView.get_parameter(name, agent)` returns the entry of a parameter per member,
  `PerMember('<role>')`, for one agent, also of another interaction as `get_parameter('<label>.<name>', agent)`. The
  entry is the place of the agent among the members its group starts with: the stepper stores the index of every
  member when it populates a group, and the new public `AgentView.member` (and `AgentViewProtocol.member`) gives it. A
  parameter of one value is the value of every agent. The role of the parameter must bind the group of the agent, or
  the read raises a `SimulationError` that names both. So rules that run per agent, `_update_agents` with its
  `get_next(agent, system)`, and matching hooks read the value of their own agent with no index and no map by id.
- **Groups that change.** An agent created during the run has no starting place, `member` is `None`, and reading a
  value per member for it raises a `SimulationError`. A removed agent keeps its entry, and an agent renewed in place by
  `BirthDeathInteraction(renew=True)` keeps its place and so its value. A value that newborn agents inherit or that a
  rule changes is a state, as it was.
- **Group observables of agents.** `ObservableEvaluator._get_agent_getter` now adds the parameters per member of the
  interactions whose role binds the group, read per agent, to the namespace of every agent, so `s.<interaction>.<name>`
  is the value of the agent, as for compiled groups since phase 6. An agent created during the run reads `nan`
  there. `_get_system_values` became `_get_system_items`, a flat mapping the getter nests once per agent.
- **Matching reads with the system view.** `MatchingInteraction._read(agent, name, default, system)` takes the system
  view, so the food market and the labour market of Metaphoria read `need` and `maturity` of the living there.
- **One route for a path in laws.** `BaseInteraction._read_parameter(context, path)` reads the parameter of another
  interaction that a path such as `'suspension.m1'` names, as `s.<label>.<name>`. The road, tire, wheel load and
  ballast forces read their mass through it, in place of two `getattr` calls with computed names. A path that is not
  `<label>.<name>` raises a `LabelError` at `prepare`, and an unknown label or name raises the `LabelError` of the
  namespace check at `prepare`, as tests of the four forces show. A plainer form, a function of the namespace such as
  `mass=lambda s: s.suspension.m1`, was rejected: it does not pickle for parallel runs and is no value that
  `set_params` or a sweep can set. Agent rules take the same `'<label>.<name>'` paths and read them with
  `get_parameter(path)` or `get_parameter(path, agent)`, checked when the rule first reads them, since rules are Python
  functions the system cannot inspect at `prepare`.
- **Workarounds of phase 8 removed.** The exchange reads the weights of every trader with `get_parameter(name, agent)`,
  and the barter and goods traders lose the state `utility`: their observable reads
  `s.exchange.first_weight` and the holdings, and the traders are coloured by their first good. The duopoly, the guru
  order book, the voters, the persuasion, the willing majority, the watchmakers and the Watts cascade read per agent
  with no index or id map, and the cascade uses `_update_agents` again. The learning of the influentials is the new
  `BeliefLearningInteraction` with `influence` per member, a rule of every agent again, since a one-off `Interaction`
  cannot mark an entry of `params` per member, and the caring is a rule per agent again.
- **Values converted.**
  - The auctions hold the value of every buyer and the cost of every seller: `AdaptiveAuctionInteraction` and
    `QuotingInteraction` as `value` and `cost`, and the ledger and the profits read them as `quotes.value` and
    `quotes.cost` (`AuctionLedgerInteraction(quotes='quotes')`).
  - Sugarscape: the new `ForagingInteraction` holds the vision and metabolism of every forager and harvests and burns,
    and the search reads `foraging.vision`. `RegrowthInteraction.capacity` is now the capacity of every agent, a
    parameter per member, in place of the name of an agent value, and the regrowth reads and sets the resource with
    `get_value` and `set_value`.
  - Metaphoria: the regrowth holds the capacity of every plot, the production and the commons the resistance of every
    plot (a new role `patches`), and only one of them is in a system, by the economy, as is `labour`. The living holds
    `need` and `maturity`, which the production and the food market read as `need='living.need'`, and the commons and
    the labour market as `maturity='living.maturity'`. The settlers keep their propensities as states, since children
    inherit them mutated.
  - Pastures: `RegrassingInteraction.capacity` per pasture, read by the quota regulator as
    `capacity='regrowth.capacity'`.
  - The phone adoption holds the social class of every household, which scales the incomes at the start and groups the
    gallery. The income grows every year, so it stays a state.
  - El Farol: `PredictingInteraction.predictors`, the bit mask of every patron. The minority players keep their two
    strategies as states, since the evolution replaces them.
  - Kauai: the commute holds `work` and `favourite`, which the visits read as `favourite='commute.favourite'`, and the
    sentiment holds `race`, `gender`, `occupation` and `age`. Obesity: the diet holds `height`, `age` and `male`, and
    the new `MealInteraction` holds the `habit` of every person, the `kind` of every restaurant and the one `reach`, in
    place of three one-off meals that each held `reach`. Sabotage: the new `RiskInteraction` holds the `affect` of every
    employee. Ajani's Choice: the working day holds the `workforce` and `area` of every employer. The crowds of
    criminality: `RecruitmentInteraction.share` per efficacy class, so `SecurityAgentsElement` is gone. Echo chambers:
    `RadicalizationInteraction.activity`. The Fair Food Program: the market holds the `need` of every buyer and the
    `acres` of every farm. The produce market: the shopping holds the `stock` and `markup` of every stall, which is a
    plain group read by `agent.member`, so `StallElement` and `StallView` are gone.
  - Neural networks: the new `ReservoirInteraction` of the echo state network holds the input weight `w_in` of every
    unit, the leak, the amplitude, the frequency and the recurrent weights. The diluted Hopfield network measures the
    overlap with the first pattern as a constant of the observable, `reduction(spin, kind='mean', weights=pattern)`, as
    its couplings are a constant of the choice, since both are built from the drawn patterns and a parameter for the
    pattern alone would drift from the couplings after `set_params`.
  - The beer game holds `dispatch_time` and `mail_delay` on one lawless interaction `timing`. The echelon, supply link
    and retail demand classes take `dispatch_time='timing.dispatch_time'`, and the system checks that both times are
    positive. The desired stocks stay computed from the constructor values at build, as the equilibrium start.
- **Left, and why.**
  - Vectors per member. A parameter per member holds one number per member, and `PerMember` with trailing dimensions
    does not exist (a value of shape `(3, 2)` is rejected). The topic weights of the Kauai residents and the Hebbian
    weights of the Hopfield neurons, a row of the coupling matrix per neuron, stay on the elements. The plain fix is a
    parameter per member with trailing dimensions in the core, or for the Hopfield network the edge weights of its
    network space read by the rule.
  - Entries of `params` per member. One-off interactions and the general agent interactions (`ChoiceInteraction`,
    `MovementInteraction`, `BirthDeathInteraction`) take model parameters in `params`, a mapping that cannot mark an
    entry per member. The ethics and budget of the fair food consumers, read by the utility of a `ChoiceInteraction`,
    and the efficiency of the trafficking premises, read by a one-off rule, stay. A small subclass, as for the
    influentials, Sugarscape, obesity and sabotage, or a `PerMember` marker for entries of `params` in the core, would
    move them.
  - Kinds that visuals colour by. Agent visuals colour by a state, so the kind of a Schelling resident and whether
    premises are a brothel or a woman a victim stay states. A visual that reads parameters per member would move them.
  - Space structure. The census region of a Kauai resident names a region of the space it starts in, and the distance
    of a land use cell to the market follows from its position, so both stay with the space, as positions do.
  - States, not parameters. The capacities of the rice mill and of the waste collection follow rate laws, and the other
    capacities of the process systems are already parameters of their interactions. The exponent of the word
    frequencies is solved by an equation of the system. The minority strategies, the settler propensities, the
    predisposition of a hire, and the incomes of the households change during the run.

### Values per member the scikit-learn way (answers of the user, 2026-12-05)

scikit-learn places a value by its size. A value per sample is data, given to `fit` or `predict` like `sample_weight`,
never to the constructor. A value per feature or per class can be a constructor parameter, like `monotonic_cst`,
`categorical_features` and `class_weight`, and `fit` checks it against the data. The members a model fixes, such as
the bodies of a three-body problem, the neurons of a network or the sites of a lattice, are like features, so their
fixed values are constructor parameters per member and `prepare` checks their length. The members data brings, such as
agents created during a run or the individuals of a record, are like samples, and their values belong to the data of
change #143, not to the constructor. The user agreed to the four answers below ("agree, go").

- **The interaction a force reads.** A force names the interaction that holds the mass by its label, as a pipeline
  names its steps. The argument is named for what it holds, `inertia`, not `masses`, such as
  `HarmonicPotentialInteraction('trap', target='p', inertia='inertia')`, and a pair force takes a pair of labels. One
  `InertiaInteraction` holds the masses of a group as a vector, not one interaction per body. `MassPointElement` and
  `StaticChargeElement` stay removed.
- **Vectors per member.** A parameter per member may hold a vector per member, an array of shape `(n_members, k)`,
  checked by `prepare` like `validate_data` checks a shape, with no new type. It holds the topic weights of a resident,
  a row of Hopfield weights, and the centre of a trap.
- **Entries of `params` per member.** scikit-learn marks the meaning of a value explicitly, as `categorical_features`
  or `set_fit_request(sample_weight=True)` do, and never guesses it from a shape. `Interaction` and the general
  interactions that take `params` take `per_member`, a mapping from the name of an entry to the role whose members it
  has a value for, such as `Interaction('ethics', params={'e': values}, per_member={'e': 'target'})`. The `PerMember`
  annotation stays the way for constructor arguments of a class.
- **Visuals coloured by a parameter.** As the displays of scikit-learn take their styling in the plotting call and read
  what the estimator exposes, the plotting call takes the value to colour by, such as `color='moves.kind'`, read
  through `get_params` for a parameter, and the element class does not name it.
- **Done for the interaction a force reads (2026-12-05).** Every force of physics that divided by the mass of another
  interaction took its label as `masses` and now takes it as `inertia`, with no alias, such as
  `ConstantForceInteraction('push', target='p', inertia='inertia')`. The renamed forces are those of
  `physics.common.particles`, the wells, springs and pendulums of mechanics, the gravity of celestial mechanics, and
  the potential energies of waves. A pair force, such as `GravityInteraction`, `ElasticLinkInteraction` or
  `SpringInteraction`, takes a pair of labels. `GradientInteraction` takes for `inertia` either a flag or the label or
  pair of labels of the interaction that holds the masses, so `PotentialEnergyInteraction` passes its label on and no
  longer reads the mass itself. Every system already builds one `InertiaInteraction` per element, and a group holds
  its masses as a vector. `NBodySystem` and `SpringChainSystem` keep one per body because every body is an element
  of its own and their forces bind pairs of elements, so one inertia per group would need the bodies as one group
  with pair laws inside it, which changes their paths. Runs are unchanged.
- **Built: vectors per member and `per_member` (task 7.3.4.5).**
  - The layout pass declares a real parameter per member given as an array of shape `(n_members, k)` with the shape
    `(n_members, k)`, one row per member, and laws read `s.<name>` as the vector of their own member, as they read a
    vector state. `prepare` rejects an array whose rows do not match the members of the role, naming both shapes. A
    role that binds one element gives a plain vector of length `k`. A parameter per member is never taken for a matrix
    that couples the members, so a square array per member stays rows. Complex values stay one number per member.
  - `SystemView.get_parameter(name, agent)` stays a number: a rule reads one component of a vector per member as
    `name[j]`, such as `get_parameter('weights[3]', agent)`, and reading a vector per member without an index raises a
    `SimulationError` that names its length. Group observables of agents read the row of every agent.
  - `Interaction` and every general interaction that takes `params` (`ChoiceInteraction`, `MovementInteraction`,
    `BirthDeathInteraction`, `EvolutionInteraction`, `ImitationInteraction`, `MatchingInteraction`,
    `EquationInteraction`, `FlowInteraction`, `EncounterInteraction`, `EulerLagrangeInteraction`,
    `GradientInteraction`, `ReactionInteraction`) take `per_member`, a mapping from the name of an entry of `params` to
    the role whose members it follows. Such an entry declares `{'kind': 'parameter', 'shape': (role,)}` from data and
    compiles as a `PerMember` argument does, `get_params` lists it under `<label>__params` and `<label>__<name>`, and a
    `ValidationError` names a `per_member` that is no mapping, an entry not in `params`, or a role the interaction does
    not have.
  - Converted: the Hebbian weights of the Hopfield neurons are `HopfieldUpdateInteraction.weights`, a vector per
    member read by the rule one weight at a time with `get_parameter('weights[j]', agent)`, so `NeuronElement` holds
    `spin` alone. The ethics and budget of the fair food consumers are entries of the `params` of the shopping
    `ChoiceInteraction`, marked per member, so `ConsumerElement` holds `fair` alone. The efficiency of the trafficking
    premises is an entry of the `params` of `bills`, marked per member, read by the system rule for every premises, and
    the recorded run is unchanged. The topic weights of the Kauai residents and the other fields wait for a later wave.
  - Local rules of lattices read a parameter per member of their target at the site and its neighbours as they read a
    state, for a function rule on a fixed neighbourhood only, and a lookup or translation rule that reads one is
    rejected. Converted: the trapping time `tau` of every site is `BiasedHopInteraction.tau`, and the potential `U` of
    every state of a discrete master equation is a parameter per member of its hopping interaction.
  - Agent snapshots keep the starting place of every agent, so `AgentsVisual(color_by='<interaction>.<name>')` colours
    agents by a parameter per member. Converted: `brothel` and `victim` of the trafficking system are parameters per
    member of `DailyMovementsInteraction`, and the kind of every Schelling resident is `RelocationInteraction.kind`.
    `ResidentElement` held only the kind, so it is removed and the residents are a plain `Element`.
  - A parameter per member is read on the namespace of every member of the group its role binds, `s.source.a`,
    `s.target.other.a` and `s.edge.a`, and a name it shares with a value of that group raises a `LabelError`. On a
    group whose members change during a run, it is given for the starting members and later members take its
    default. Converted: the fixed connectivity `a` of the cytokine links is `AdaptivePhaseCouplingInteraction.a` over
    its new role `links`, and the capacity of every node of the overload cascade is `OverloadInteraction.capacity`.
    The unit weight `w` of `TriangleElement` stays: it is the only symbol that lets the order parameter of the
    triangles reduce over them.
  - The topic weights of the Kauai residents are `SentimentInteraction.weights`, a vector per member read one topic at
    a time, and `census` of `ResidentElement` is removed, since it repeated the value `region` and nothing read it.
    Further moves: `informed` of the Couzin fish to `SchoolingInteraction`, the economic `value` of the DebtRank banks
    to `DebtRankCascadeInteraction`, read by the value at risk as `s.cascade.value`, the `employer` of every cell of
    the employment takeover to `EmploymentTakeoverInteraction`, read by its local rules at the neighbours, the homes
    and workplaces of EpiSims to `ColocationInteraction`, the homes and workplaces of the obesity system to the moves
    `go_home` and `go_work`, the evening move reading `go_home.home`, and the exit of every kinetic walker to
    `KineticCrowdInteraction.side`, renamed since `target` names its role. Every default run is unchanged.
  - Found by compiling every ready-made system and listing the parameters its elements own, since an element value no
    law writes compiles as a parameter. Left on elements, and why: the predisposition of the insider sabotage
    employees, since new hires draw their own during the run; the external assets of `BalanceSheetElement`, a state
    the fire sales write; the flux bounds of the metabolic networks, which the network gives the cell as its values;
    the degrees, clusterings, communities, signs and weights a network gives its nodes and links, as the degree does;
    positions, nodes, ranks and tree levels; the stimulus of the Legion lattice and the amino acids of a folding chain,
    the data of the run; the price grid of the oligopoly, whose members are the prices; and the percolation disks.
  - Moved from that list: the centre of every trap of `HydrodynamicallyCoupledTrapsSystem`, a vector per member of
    `BlinkingTrapsInteraction`; the species of the nonreciprocal Vicsek movers to `NonreciprocalAlignmentInteraction`;
    the marks `active` of the active and passive agents to `TargetSpeedInteraction`, which `VelocityFlockingInteraction`
    reads through its new label `activity` and the observables read as `propulsion.active`; the phase of every
    triangle of `HypergraphConsensusSystem` and the connection `A` of every link of `GaugeNetworkAgentsSystem` to their
    couplings, over the new roles `triangles` and `links`, so `ScheduleElement` and `ConnectionElement`, which held
    nothing else, are removed; the quenched `cost` of the words to `LeastEffortInteraction`; the signal `x` of the
    herding agents to `HerdingInteraction`; `deciding` of `JoinAClubSystem`, one value, to the `params` of `choice`;
    `L`, `R` and `C` of the RLC and impulsive circuits to `KirchhoffVoltageInteraction`, read by the impulse as
    `s.free.L` and `s.free.C`; and the power `P` of every node of `PowerGridSystem` to its `SwingInteraction`.
  - The infusion `u` of `TumourImmuneChemotherapyElement` stays: `OptimalChemotherapySystem` reuses the element and
    its interaction and writes `u` as the control of an `ObjectiveLaw`.

### Duplicates read again (task 5.5, 2026-12-06)

- **Done earlier.** The two `FreeFlightInteraction` classes are one class in `systems/physics/common/particles`, the
  private `_resolve` and `_evaluate` of the core and their mechanics copy are the public `express`, and the trend of
  `early_warning` comes from `rolling`, as the user decided on 2026-11-29. No core helper has a field copy left.
- **Same name, other work.** `_trend` of `core/analysis/_rolling.py` is Kendall's tau of a rolling statistic, and
  `_trend` of the economic forecasting heuristics is the trend-following forecast `x(t) + g (x(t) - x(t - 1))`. They
  share only the name.
- **Found: one relaxation in four fields.** `SpeedAdaptationInteraction` of traffic, `PartialAdjustmentInteraction` of
  the food system, `RelaxationTimeInteraction` of the kinetic equations and `LeakyIntegrationInteraction` of
  neuroscience each write `x' = (goal - x) / time` with an optional noise, take the goal, the time and the noise as a
  number or a function of the namespace, and broadcast a number goal over a vector state. One general relaxation
  interaction could serve all four, with the field names kept as subclasses that only rename.
- **Found: a number setting baked into the law.** `SpeedAdaptationInteraction`, `PartialAdjustmentInteraction`,
  `MassExchangeInteraction` and `MichaelisMentenInteraction` evaluate a number setting to the number itself, while
  the leaky integration and the kinetic equations read the symbol of its compiled parameter. The number is still a
  parameter of the layout, so a sweep of its dotted path changes the parameter and not the law: sweeping `relax.goal`
  over 2 and 4 gives one result twice, while `relax__goal` doubles it. Reading the symbol, as the other two do, fixes
  it.
- **Decided and done (answer of the user, 2026-12-06).** One `RelaxationInteraction` in `systems/general/dynamics`
  holds the relaxation, with the hooks `_get_goal`, `_get_time` and `_get_noise` for subclasses such as
  `OptimalVelocityInteraction` and `BhatnagarGrossKrookInteraction`. The five field classes, with
  `MassExchangeInteraction`, are subclasses that only rename. A number setting of the relaxation and of
  `MichaelisMentenInteraction` reads the symbol of its parameter, and a test checks that a sweep of the dotted path
  equals the `set_params` sweep. The default runs of 179 of the 183 systems that use them are bit for bit the same; four
  oncology and signalling systems, `DelayedDCVaccineSystem`, `GliomaChemovirotherapySystem`, `KirschnerPanettaSystem`
  and `SirnaTGFBetaSystem`, differ by at most 3e-5 relative, the roundoff of a symbol in place of a float in
  `vmax` and `km`.

## Audit for the scikit-learn way (task 7.1)

Findings, gathered before the proposals of task 7.2. Each names the place, the scikit-learn reason and whether it
breaks the API. Nothing here is accepted yet.

### Attributes (found while answering the user, 2026-11-29)

- Learned attributes ending in `_` are set outside `_prepare` in 195 places, such as `EllipsePath._run` setting
  `parameters_`, `angles_` and `cells_`. scikit-learn sets them only in `fit`.
- `RandomStream.generator_` and `NeighborhoodKernel.paths_` have class-level defaults, so they exist before `prepare`.
- Public attributes are set outside `__init__` in 27 places. In scikit-learn a public attribute without `_` is only a
  constructor argument.
- Systems carry public class attributes of catalog metadata, `field`, `topics`, `references`, `until` and `visual`.
  scikit-learn keeps such information in tags read through `get_tags`.

### Core components and systems

- **Constructor contract.** `PhaseSpace` copies its arguments into the attributes of its `LatticeSpace` base, and
  `CellComplexSpace` passes its base a graph the user never gave and overwrites `graph` and `hyperedges` in `prepare`.
  `BaseSystem.prepare` and `BaseInteraction._prepare_on` set state outside `_prepare`, `Element._check_on` prepares the
  user's space in place, and a getter of `PassCompiler` sets `nodes_`. `Element.get_params(deep=True)` flattens its
  values without prefixes, a second way beside `values=`.
- **Run settings.** `BaseSystem` keeps `until`, `dt`, `observables`, `initial_state`, `invariants` and `schedule` as
  class attributes beside the `simulate` keywords, and observables arrive three ways. `random_state` seeds the build in
  the constructor and the dynamics in `simulate`. `System._prepare` sets `system_` to itself, the equation text
  rendering sits in the estimator, `get_tags` prepares a clone, and `_check_prepared` compares every parameter.
- **Variants as types.** `Interaction.along` takes six encodings, including `RandomPartition`. The type of the target
  of `UpdateLaw` picks its mode, and `JumpLaw` encodes requests as `(kind, params)`. `TrainingInteraction` spreads its
  optimizer settings as keywords, states no laws although training is an experiment in the project's design, and
  annotates with the private `_Parameter`. Shared noise is stated through `NoiseLaw.process` and through `WienerProcess`
  roles. `System` takes solvers and backends only as objects or `'auto'`.
- **Second ways.** A law value is a function or a `CallSpec`. Draws have `normal` beside `draw('norm', ...)` with two
  vocabularies. Reductions have functions per kind beside `reduction(...)` and `reduce=`, with `over` and `weights`
  meaning different things. Tensors and state markers are stated in two places, and `EntrySpec` and `TensorSpec` are
  engine values in components. Requirements state time and space as classes and as tags. Schedules have five
  vocabularies, and `schedule` names two things. `ties` takes `'first'` or `'order'`. The law class lookup, the domain
  parsing and the prepared check are each written two or three times.
- **Names.** `rng` beside `random_state`, `terminal`, `direction` and `activity` with two meanings each, `target` beside
  `targets`, `default_visual_` as a tuple or a string, `dimension`, `n_dim` and `degree`, `max_iterations` beside
  scikit-learn's `max_iter`, `count` beside `size`. Law tags do not match the seven law kinds. Spaces, neighbourhoods
  and times take `label` last and keyword only while other components take it first, and neighbourhoods are components
  although they are settings. `Tags`, `Observable`, `Period`, `Tensor`, `Member`, `Quantity` and `RandomPartition`
  derive from `BaseSpec` without the suffix.
- **Privacy.** 98 files outside components import private component modules, and public names in private modules
  serve only the engine. `core/systems` imports engine internals and calls 13 private members. `get_states`,
  `EDGE_KINDS`, `RoleSpec.accepts`, `Tags.get_missing` and the behaviour of some values serve only the engine.
- **Errors.** About 189 of 281 messages in components and systems name neither the class nor the label. `_check_label`
  raises `ValidationError` where `LabelError` exists, a training getter raises `ValidationError` where
  `NotPreparedError` fits, and two checks run while evaluating. `ValidationError` does not derive from `ValueError` and
  `NotPreparedError` not from scikit-learn's `NotFittedError`. Two errors are never raised, and one check catches bare
  `Exception`. Validation is hand written where scikit-learn declares `_parameter_constraints`.
- **Results.** `RequirementsResult` is a declaration, not a result, holds a mutable dict, and lives in `laws`.

### Engine, analysis and experiments

- **Correctness.** `Simulation._start` overwrites the `random_state` and `until` of the user's own solver object
  without cloning it, so a value the user set on a solver is silently replaced, and there are two ways to seed a run.
  Solver options are checked only when a run starts, and no solver, backend or observer has a `_check`. An experiment
  stores every field of every analysis result per run, including the echoed input series and compiled problems.
- **Results.** `ExperimentResult` has methods (`get_column`, `get_series`, `get_ensemble`, `get_summary`,
  `convert_to_frame`, the property `rows`) and wraps private run records, where scikit-learn returns a dict of arrays
  like `cv_results_`. Seven results hold a compiled problem and several hold private records. `StabilityResult` holds
  the analysis logic as private methods. `values` is the echoed input in about 25 results and the output in others,
  `samples` has three meanings, and `estimates` is a dict in some results and a DataFrame in others. Union results
  carry up to 31 optional fields of which a kind fills a few. `NetworkSnapshotResult.get_graph` is a helper method.
  `Trajectory` is mutable, stores `agents` as `agents_by_frame`, and `get_member` takes a compiled problem.
- **Experiments.** `analyses=` with `bind_analysis` turns every result field into an output, beside `outputs=` that also
  takes callables, where scikit-learn takes `scoring={'name': callable}`. Nine experiments take `solver=` and four
  `observables=`, which the system already holds. `executor` is missing from `calibrate`, two seeding schemes coexist,
  two experiments set the global NumPy seed and change third party logger levels, and none has `verbose`. Outputs are
  `output`, `outputs` positional or `outputs` keyword, counts are `n` or `n_samples`, `replicates` means two things,
  and a scenario `schedule` differs from the `simulate` one. `CalibrationResult` hard codes its metrics and no
  experiment takes scikit-learn scorers or splitters.
- **Analysis signatures.** Kind settings are flat keywords, up to 16 per function, against `*_params` in components.
  Selectors mix `kind` with `measure`, `method`, `law`, `rule` and `redundancy`, and `entropy` has two ways to say
  Shannon. Options mix hyphens and underscores. Counts are `samples`, `n`, `resamples`, `bootstrap`, `simulations`,
  `tries`, `sweeps` or `population` beside `n_*`, and significance is `level`, `significance` or `confidence`, with
  `level` meaning three things. `normalize`, `frames`, `points` and `at` each mean two things. `random_state` defaults
  to 0 in four functions and `None` elsewhere. `parameters=` overrides system values in two analyses and means control
  values in two others.
- **Packages.** Three analyses fit systems and share their fields, which the project's design calls an experiment of
  identification. There are four ways to compile a system and three to run it, and the public `compile_problem` and
  `run_problem` serve only the library. 60 private module imports cross packages, the public `AnySystem` names the
  private `_CompositeSystem`, which still exists beside `System`. `Simulation.extend`, `JaxBackend.advance` and
  `unroll`, and `AnalysisTags` are public but serve only the library, and `HorizonError` lives outside `core.errors`.
  Invariants and the clock each have two ways.
- **Solvers.** Variant subclasses that add no parameter (the SDE, split, convolution and Monte Carlo variants), against
  the rule that a variant is a string option. About 18 solver constructors take positional arguments where
  scikit-learn makes them keyword only. `schedule`, `method` beside `scheme`, `precision`, `parallel` and the
  translator's `system_` clash with names used elsewhere. `get_supported_tags` is a public classmethod.
- **Errors.** About 137 of 309 analysis messages and almost all experiment and solver messages do not name the owner.
  One failure, an invalid option, raises `AnalysisError`, `ValidationError` or `SolverError` by package.

### Systems, docs and README

- **Already the way.** Every system and component constructor only stores its arguments, `_prepare` sets only
  attributes ending in `_`, all systems end with `label`, `solver` and `backend`, and the seed is always
  `random_state`.
- **Constructor contract.** About 53 subclasses of the general systems call the base constructor and inherit its
  parameters as public attributes that are not theirs, so `SIRSystem(stochastic=True).mode` is `'rate'`. 698 of 741
  systems take positional parameters, up to five, where scikit-learn makes them keyword only. 98 checks sit inside
  `_prepare` across 82 systems, only one system has `_check`, and 47 string options are not checked by their system,
  so they fail later naming an inner component or pass silently.
- **Variants.** 12 systems take `stochastic` beside the `mode='rate'|'jump'` option of the reactions, and the README
  shows a third way through `solver=`. `mode` means six unrelated things. Same-model pairs exist, such as `BoidsSystem`
  and `Boids3dSystem`, `IsingSystem` and `GraphIsingSystem`, `KuramotoSystem` and `KuramotoOnNetworksSystem`, the forced
  and unforced Van der Pol, the two voter systems, and the two FitzHugh-Nagumo systems in two biology subfields. Only
  one system uses `*_params`, others spread variant settings as keywords. 131 public methods on 103 interactions serve
  as extension hooks, and `PolicyRuleInteraction` takes a rule or a subclass override. Some interactions read their
  model parameters from the element, such as `LorenzElement` holding `sigma`, `rho` and `beta`.
- **Run settings.** `until` and `dt` are class attributes of most systems and cannot be set with `set_params`,
  `LatticeGaugeFieldsSystem` overrides `simulate` to change them, and two systems take a step parameter beside `dt`.
- **Names.** `size`, `n` and `width` each mean several things. The network is `graph`, `network`, `topology` or
  `ensemble`, the temperature `temperature`, `T` or `kT`. `initial` is a string option in some systems and an array in
  others. `random_state` defaults to 0 or 1, never `None`, with three annotations, and many stochastic systems have no
  constructor seed while `simulate` has one. 16 systems build a graph of a hidden size when `graph=None`, two hard code
  a seed, and 101 hard code a tuned solver in `_prepare` while `get_params` shows `'auto'`.
  `PowerSeriesAutomatonSystem(field=...)` shadows the catalog attribute `field`.
- **Duplicates.** Two `StuartLandauInteraction`, two `NodeOscillatorElement`, two `SelfPropulsionInteraction`, and
  identical element bodies across subfields and fields. 14 subfield packages re-export names of their `common`
  package. Twelve exported functions return tuples or dicts where a `*Result` fits.
- **Docs.** The guide shows three shapes of custom system constructors, none the one of the library. 604 of 741
  docstrings check internals and 103 show `prepare().simulate(...)`. `until` is passed positionally in 52 places. The
  README compares `solver=` with string solvers that `System` does not accept. One-off interactions appear 139 times in
  the docs. The docs prepare spaces directly and drive engine kernels.
- **Minor.** `field` is repeated in 736 classes and equals the package path. 25 elements take extra positional
  parameters. Roles have defaults in 135 cases and none in 677.

### Bugs found by the audits

- Four tumour elements ignore their dose schedule, `FibonacciRabbitsSystem` and `MultiplierAcceleratorSystem` ignore
  `previous`, and `StemCellDifferentiationSystem` accepts any `therapy`.
- `simulate` overwrites the `random_state` and `until` of the user's solver.
- Wrong inherited attributes on the subclasses of the general systems.

## Proposals for the scikit-learn way (task 7.2)

Each proposal names its scope and whether it breaks the API. The rule proposals R1 to R4 come first, since the others
follow from them. The user accepts or rejects each one.

### Rules

- **R1. One validation hook.** Every component, system, solver, backend and observer checks its arguments in a private
  `_check` that `prepare` calls first, with errors that name the owner and the parameter, and no check runs later.
- **R2. One seed.** A system's `random_state` seeds both what it draws when it is built and its dynamics, with
  `None` as the default as in scikit-learn. `simulate` and the solvers stop taking one. Breaks the API.
- **R3. Run settings are parameters.** `until` and `dt` become constructor parameters of systems, read by `simulate`,
  in place of class attributes, so `set_params` and `clone` see them. Observables, initial states and invariants are
  given one way each. Breaks the API.
- **R4. One-off parts.** `Interaction(label, roles=..., laws=...)` and `Element(values=...)` stay beside subclasses,
  as scikit-learn keeps `FunctionTransformer` beside its transformers.

### Bugs

- **B1.** Wire the dose schedules of the four tumour elements and the `previous` of the two systems that ignore it, and
  check `therapy`.
- **B2.** Stop `simulate` from overwriting the user's solver, cloning it before it sets anything.
- **B3.** Give the subclasses of the general systems only their own public attributes.
- **B4.** Check solver, backend and observer options at `prepare`.

### Shapes

- **S1.** Keyword only constructors for every system, solver, backend and observer. Breaks the API.
- **S2.** Learned attributes only in `_prepare`, no class level defaults, public attributes only from the
  constructor, and no part prepared in place, `PhaseSpace` and `CellComplexSpace` included.
- **S3.** Results of plain data with no methods: `ExperimentResult` as a dict of arrays like `cv_results_`, no compiled
  problems or private records in results, `get_graph` and the `StabilityResult` methods as functions, and a frozen
  `Trajectory`. Breaks the API.
- **S4.** Results of union kinds split or trimmed so every field a kind returns is filled. Breaks the API.
- **S5.** Variants as string options with `*_params`: `along`, the requests of `UpdateLaw` and `JumpLaw`, the
  optimizer of training, `stochastic` folded into the reaction option, the solver variant subclasses as a `method`
  option, and the analysis kind settings in `kind_params`. Breaks the API.
- **S6.** Interaction hooks such as `act`, `match`, `react` and `choose` become private, with one way to customise.
  Breaks the API for subclasses.
- **S7.** Model parameters on interactions, not elements. Breaks nested parameter names.

### One way

- **W1.** One API for random draws with scipy names, one vocabulary for reductions, one for schedules, one form of a
  law function, one way to share noise, and one for ties.
- **W2.** One way to compile and one to run inside the library, with `compile_problem` and `run_problem` private and
  `_CompositeSystem` folded into `System`.
- **W3.** Experiments take scoring callables by name like `scoring`, drop `solver=` and `observables=`, share one
  executor helper and one seeding scheme, set no global state, gain `verbose`, and take scikit-learn scorers and
  splitters where they fit. Breaks the API.
- **W4.** Fitting analyses (`sparse_identification`, `mode_decomposition`, `reservoir`) become one identification
  experiment. Breaks the API.
- **W5.** Merge the same-model system pairs into one system with an option, and the duplicate components into their
  `common` packages. Breaks the API.
- **W6.** Import each class from one path, without re-exports of `common` names.

### Names

- **N1.** One name per concept: `random_state` everywhere, `n_*` for counts, `shape` for lattices, `graph` for
  networks, `temperature`, `n_dim`, `max_iter` and `tol`, `alpha` for significance and `confidence_level`, one
  separator in string options, `kind` for what is computed and `method` for the algorithm, `mode` replaced by names
  that say what they choose. Breaks the API.
- **N2.** Spec classes without the suffix renamed or removed, law tags matching the seven law kinds, `field` derived
  from the module, and the clash of `PowerSeriesAutomatonSystem(field=...)` renamed.

### Privacy and errors

- **E1.** No private module imported across packages: re-export what the engine needs or move it. Public names that
  serve only the library become private.
- **E2.** Messages name the owner and the parameter. `ValidationError` derives from `ValueError` and `NotPreparedError`
  from scikit-learn's `NotFittedError`, one error class per failure, and the errors never raised are removed.

### Docs

- **D1.** One shape of a custom system in the guide, docstrings that show `prepare().simulate(...)`, `until` by
  keyword, no parts prepared directly, no engine kernels driven by hand, and the README solver analogy made true.

### Answers of the user on the proposals (2026-11-29)

- R1 accepted: `_check` at `prepare` for every component, system, solver, backend and observer.
- R2 accepted: one constructor `random_state`, default `None`, seeding the build and the run. `simulate` and the
  solvers stop taking one.
- R3 accepted: `until` and `dt` are constructor parameters, and observables, initial states and invariants have one
  way each.
- R4 accepted: one-off `Interaction` and `Element` stay beside subclasses.
- All other proposals accepted: B1 to B4, S1 to S7, W1 to W6, N1, N2, E1, E2 and D1. For D1 the README analogy is
  made true by letting `solver` and `backend` take names beside instances, with `solver_params` and `backend_params`.

- `Trajectory` becomes the frozen `TrajectoryResult`, decided by the user on 2026-11-29, in wave 2 with the other
  results.
- The paths that call `_prepare` directly on a built clone, `BaseSystem._get_composite` and the composite of
  `analysis/_base`, go through `_check` first, in wave 2.

- No spec concept at all, decided by the user on 2026-11-29 ("why we need spec at all? does scikit-learn use
  specs?"): no `BaseSpec` base and no `Spec` suffix anywhere, the engine contract included. Every class that was a
  spec becomes a plain frozen class named for what it is, such as `Observable`, `Tags`, `MatrixGroup`, `Role` and
  `Problem`, checked by its owner. The suffix renames of N2 are undone. The constitution rules on values change to
  match. This runs as its own step right after wave 1 merges, before wave 2.

### Order of the work (task 7.3)

The proposals are applied in waves so that no two agents edit the same files, and each wave builds on the last.

1. Core rules: R1, B4, B2 and E2 in the bases, solvers, backends, observers and errors. W1, the core part of S5 and
   N2 in the components. S3, S4 and W2 in the results, the runtime and the compile path. The core part of R2 and R3
   in `BaseSystem` and `simulate`.
1b. No spec concept: remove `BaseSpec` and the `Spec` suffix everywhere.
2. Analysis and experiments: W3, W4, the analysis part of S5 and N1, and the solver variants of S5.
3. Systems by field, each agent applying every system-level proposal to its fields: R1, R2, R3, S1, S6, S7, B1, B3,
   W5, W6, N1, the `stochastic` fold of S5, and the hidden sizes, seeds and tuned solvers.
4. Privacy and docs: E1, S2 and D1 across the repository.

## Compatibility and core size (task 8.2)

### How scikit-learn states compatibility

One frozen `Tags` per estimator (`sklearn/utils/_tags.py`), with a string `estimator_type`, input and target parts,
and parts per type that are `None` when they do not apply. `get_tags` reads it, the mixins fill their part through
`super()`, the predicates `is_classifier` and `is_regressor` read only tags, and consumers such as `cross_validate`,
scorers, metrics, meta-estimators and `check_estimator` refuse an incompatible estimator before working, with a message
that names what was expected. A common check suite keeps declared tags honest.

### Findings

- Six overlapping mechanisms: `Tags` and `get_tags`, the `law_tag`, `time_tag` and `space_tags` class attributes,
  `law_classes`, `get_requirements` with time and space as classes, `SupportSpec` with `get_supported_tags`, and
  `AnalysisTags` with module `TAGS`, plus four tables from laws to forms (`FORMS`, `STEPWISE_FORMS`, `PROBLEMS`,
  `DEFAULT_SOLVERS`). Time, space and laws are stated as strings in some and classes in others.
- One solver mismatch is checked three times and raises `TagError`, a compile issue raised as `SolverError`, or
  `SolverError` from the form check.
- Only 5 of 52 analysis modules check their tags when called, and `DataKind` is checked only by
  `applicable_analyses`. Experiments declare nothing and check ad hoc. Tags cannot tell the map, lattice and agent
  solvers apart, nor fractional noise. Noise and orders are missing from `Tags`. Backend abilities are name checks
  such as `== 'jax'`. A system without `law_classes` learns its tags by cloning and compiling itself. `LawTag` has an
  eighth kind, `'sampling'`. There is no common suite that checks tags against behaviour.
- The core holds about 420 files and 400 public classes.

### Proposals

- **T1. One tag system.** One frozen `Tags` with a string `kind` (element, interaction, space, time, system, solver,
  backend, analysis, experiment) and parts per kind that are `None` when they do not apply, read through `get_tags`
  and filled by each base through `super()`. Laws declare their kind, time and space as strings. Analyses and
  experiments carry tags and run one entry check like `validate_data`. Predicates such as `is_stochastic` read only
  tags. One `check_compatible` raises one `TagError` that names both sides and lists what fits, at `System.prepare`
  for solvers and backends, and at every analysis and experiment entry. `'auto'` picks the solver from the tags alone.
  It replaces `SupportSpec`, `get_supported_tags`, `AnalysisTags`, module `TAGS`, the time and space of
  `RequirementsResult`, `PROBLEMS`, `_choose_solver`, the backend name checks and the duplicate compile checks. A
  common check suite verifies the declared tags. Breaking.
- **T2. Solver variants as options.** `SDESolver(method=...)`, `SplitSolver(method=...)`, one `FractionalSolver`,
  `RungeKuttaSolver(method=...)`, `SymplecticSolver(order=...)`, `OptimalControlSolver(method=...)`, Monte Carlo as an
  option of `LatticeSolver`, and no intermediate solver base. About 45 solvers become about 25. Breaking.
- **T3. One time class.** The three private time classes become one, or a string option. Breaking internally.
- **T4. Neighbourhoods as options.** The six neighbourhood classes become one class or a `neighborhood=` option with
  `neighborhood_params`. Breaking.
- **T5. Engine laws private.** The law classes in the engine become private in the compile laws module.
- **T6. Fewer compile passes.** Passes that split one step per form become one pass with an option, about 62 modules
  to 40.
- **T7. One search.** The five search classes become one with `method=`.
- **T8. Engine records private.** One-class modules of `engine/problems` become private records in the modules that
  build them, and the problem forms follow `FormKind`.
- **T9. Small modules merged.** The annotation markers into one module, the declared variables into one, the ordered
  laws into their laws, the reductions into one, and the signature result into its analysis.
- **Needs approval, as package moves:** a root module for tags, moving `BilinearLaw`, merging `compile/passes` into
  `compile`, and the viz, translator and composite placement.

## Class attributes (task 8.1)

### What scikit-learn does

Parameters live only in `__init__`, and `get_params` reads only the constructor signature, so a class attribute never
reaches `get_params`, `set_params` or `clone`. Internal configuration is private, `_parameter_constraints` on 224
classes. What an estimator is lives in `Tags` through `__sklearn_tags__`, and `_estimator_type` and
`_required_parameters` were removed in 1.6. Public class attributes are rare and only pin a parameter a subclass drops,
such as `Lars.method`. References sit in the docstring's References section, never on the class.

### Findings

- `topics` and `references` on 736 systems, `until` on 728 and `dt` on 580, `observables` on 138, `invariants` on 9,
  `law_classes` on 489, `visual` on 195, `draws` on 93, `reports` on 29, `law_tag` on 21, `space_tags` and `time_tag`
  on 12, `numeric_options` on 16 viz classes, model constants on three systems, and about 45 class defaults on the
  engine's `Compilation`. Most are not marked `ClassVar` as the constitution asks.
- `set_params(until=...)` fails on every catalog system, since no system takes `until` or `dt` in its constructor, and
  `LotkaVolterraSystem().until` is `None` while a run goes to 50. `BaseSystem.schedule` and `ASEPSystem.backend` are
  dead, and `BaseSystem.__init__` stores `observables` twice.

### Proposals

- **C1. Run settings as parameters.** Each class `until`, `dt`, `observables` and `invariants` becomes the default of a
  constructor parameter, the class fallback goes, and the dead attributes and the duplicate line go. This is R3 in
  wave 3. Breaks class level reads.
- **C2. Internal configuration private.** `law_classes`, `draws`, `reparameterized`, `reports`, `numeric_options` and
  the model constants become private, read by the machinery as `_parameter_constraints` is, with `get_tags` the one
  public surface. Breaks subclass authors.
- **C3. Tag declarations through the tags hook.** `law_tag`, `space_tags` and `time_tag` become private or overrides
  of `_get_tags`, as the mixins of scikit-learn override `__sklearn_tags__`. Joins T1.
- **C4. Catalog metadata off the class.** References move into a `References` section of the docstring, and `topics`
  becomes private. Breaks `System.topics` and `System.references`.
- **C5. `visual` private** behind `_get_visual`, with `RerunObserver(visuals=)` the per run override.
- **C6. Internal.** The analysis module constants join T1, and `Compilation` becomes a private dataclass record.

### Answers of the user on 8.1 and 8.2 (2026-11-30)

- Accepted: C1, C2, C4 and C5 of the class attributes, with C3 and C6 joining the tag system, and T1 to T9 of
  compatibility and core size.
- Approved package moves: the one tag system in a new root module `core/_tags.py`, `BilinearLaw` moved out of
  `engine/problems` into the compile laws, and `compile/passes` merged into `compile`.
- Order, after the spec removal (7.3.5): the tag system (T1, C3, C6) alone, since it touches every package. Then, in
  parallel, the solver options (T2), the components (T3, T4, C2, C5), and the engine merges with the approved moves (T5
  to T9). Then waves 2, 3 and 4, with C1 and C4 in wave 3.
- Public verbs, decided by the user on 2026-11-30: every class has `prepare` plus its one action, as an estimator has
  `fit` plus `predict`. Systems have `prepare` and `simulate`, the engine classes (solvers, backends, observers,
  translators) have `prepare` and `run`, both public, and components have `prepare` only. This replaces an earlier
  plan of the same day to make the engine `run` private and give users functions in its place, which is dropped.
- The action of the engine classes is named `apply` with the private hook `_apply`, decided by the user on 2026-11-30,
  replacing `run` and `_run`. A solver, backend, observer or translator is applied to its input. Extenders write
  `_check`, `_prepare` and `_apply`, and the public `prepare` and `apply` call them, as `prepare` calls `_prepare`.
- Every package holds only its concept, enforced by the user on 2026-11-30 after finding laws, interactions and
  elements full of other classes. `laws` holds `BaseLaw` and the seven laws only, `interactions` holds `BaseInteraction`
  and `Interaction` only, `elements` holds `BaseElement` and `Element` only, `spaces` holds the spaces and
  `Neighborhood`, and the `components` root holds only its bases, its types and its subpackages.
  - Records only the engine reads move into the engine module that reads them, and the engine builds them from public
    fields: the private law forms (`_BoundaryLaw`, `_LinearProgramLaw`, `_LinearObjective`, `_SampleLaw`, `_Move`,
    `_Sampler`, `_SiteObjective`, `_RuleLaw`, `_LocalRuleLaw` and its rule records, the ordered rate and noise laws,
    `FlowTermLaw`), `_Draw`, the reduction records, `_TopologyRequest`, `_WienerProcess`, `Entry`, `TensorEntries` and
    `_FiniteVolumeScheme`.
  - The declaration records `_State`, `_Parameter`, `_DeclaredVariable` and `RoleBinding` become private in
    `components/base.py`, the only code that builds them, and the engine reads them through a public method that
    returns plain data. `RequirementsResult` goes if the tags cover it.
  - The values users write in signatures move to `core/types.py`: the markers `Member`, `Period`, `Quantity` and
    `Tensor`, the state domains `MatrixGroup`, `PowerSeries` and `Subshift`, and `Call` and `Observable`.
  - `TrainingInteraction` becomes settings of `GradientDescentSolver`: the data and the optimizer, with the trained
    parameters still schedulable.
  - Then `engine`, `analysis`, `experiments` and `systems` are checked the same way.
- Answers of the user after 8.3.7 (2026-11-30): components keep the one public `get_declarations()`, which returns
  `{name: Declaration}`, and `get_declared()` goes, since `get_params()` already gives the values. `get_domain_kind`
  becomes private, since only the library uses it. The solver helpers `History`, `EventLocator` and `RenewalClock`
  become private classes of the solver modules that use them, or of `solvers/_solver.py` where several share one, so
  the solvers package holds only solvers. The Mesa solver stops importing the private `_DrawFunction` across packages.
- Answers of the user after 8.3.8 (2026-12-01): `Step`, `StructureState`, `AgentView` and `SystemView` move to
  `core/types.py`, so the solvers package holds only solvers and its bases. The private engine names that analysis,
  experiments and `core/systems` import get public names or public accessors in wave 2, and the private import check
  then covers the whole core.
- Wave 2 runs in two steps: first the engine pieces the others read (`TrajectoryResult`, the moves to `core/types.py`,
  public names for the engine records read across packages), then analysis and experiments in parallel.
- Answers of the user after 7.3.2.1 (2026-12-01): `AgentView` and `SystemView` stay in the Mesa solver, since they read
  its internals and the import layers keep `core/types.py` below the engine. Rules of agents keep typing against
  `AgentViewProtocol` and `SystemViewProtocol`. `TrajectoryResult` keeps its accessors `get_values`, `get_lattice`,
  `get_network` and `get_structure`, as every user call reads through them, and S3 applies to the other results.
- Answers of the user after the experiments of 7.3.2.3 (2026-12-01): W4 is one experiment
  `identify(data, method=..., method_params=..., scoring=...)` with the methods `'sindy'`, `'dmd'` and `'reservoir'`,
  which returns a dict like `cross_validate` holding the identified model as a ready system that simulates, and its
  `score_*` entries. The experiments take `verbose`, which sets the level of the `skcomplex` logger for the call and
  adds a handler to standard error only when none is set, with no `print`. The MCMC demo of the calibration guide
  converges, through more draws or a second chain, and stays short enough for the docs.
- Answers of the user after the shared step of wave 3 (2026-12-01): W5 also merges the same-field pairs
  `BrusselatorSystem` and `BrusselatorODESystem`, `KuramotoSystem` and `DelayedKuramotoSystem`, `SIRSystem` and
  `NetworkSIRSystem`, `RandomWalkSystem` and `NetworkRandomWalkSystem`, and `SchellingSystem` and
  `StochasticSchellingSystem`, and the cross-field pairs `FractionalVanDerPolSystem` into `VanDerPolSystem` and
  `CoupledRosslerSystem` into `RosslerSystem`, in a last step after the field agents. The voter merge folds
  `VoterSystem`, `VoterVariantsSystem` and `CoevolvingVoterSystem` into one system with options. `Element(size=)`
  becomes `n_members`. The generator that rules read on the agent and system views is named `random_state`, not `rng`,
  and every `random_state` takes `None`, an `int` or a NumPy generator, normalised once as `check_random_state` of
  scikit-learn does.
