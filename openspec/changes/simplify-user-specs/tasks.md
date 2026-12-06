## 1. Treatment

- [x] 1.1 Check every public spec outside the engine against the rule and record its final treatment in design.md,
      flagging owners that would take more than about a dozen keywords
- [x] 1.2 Rewrite the constitution rules on public values and variants and raise its version
- [x] 1.3 Ask the user the rows of design.md marked for the user and record each answer there before section 2

## 2. Variants to options

- [x] 2.1 Replace the matching specs with the option `rule` of `MatchingInteraction` in `systems/general/matching`,
      as the user answers in 1.3
- [x] 2.2 Replace the rule specs with an option of the local rules of `UpdateLaw`, or keep them as law operands, as
      the user answers in 1.3
- [x] 2.3 Replace `FiniteVolumeSpec` with keywords of `LatticeSpace`, and `WienerProcessSpec` as the user answers in
      1.3, and remove `ScheduleSpec` and `PhasesScheduleSpec`
- [x] 2.4 Replace the optimiser specs of `computer_science/evolutionary_computation` with the option `algorithm` of
      `OptimizationInteraction` and `EvolutionaryOptimisersSystem`

## 3. Records to plain values

- [x] 3.1 Replace `AxisSpec` and `LayerSpec` with tuples and dicts of the spaces, and drop the `LayerSpec` branch of
      `over` in the reductions
- [x] 3.2 Replace `VisualSpec` with a tuple in the class attribute `visual` of every element and in the visuals of
      `RerunObserver`
- [x] 3.3 Replace `PartnerSpec` and `PartnerMatchingSpec` with keywords of `pairs`, the `partners` argument and
      `MatchingInteraction`, `DatasetSpec` with parameters of `TrainingInteraction`, and `TopologyRequestSpec` as the
      user answers in 1.3
- [x] 3.4 Replace `ScenarioSpec` and `PhaseSpec` with dicts of `compare_scenarios` and of the solvers
- [x] 3.5 Replace the record specs of rewriting, `AffineSpec`, `GeometrySpec`, `ModuleSpec` and `PrototileSpec`,
      with parameters, tuples or dicts
- [x] 3.6 Replace the record specs of the fields, `ClampSpec`, `RadiusSpec`, `RowScoreSpec`, `RegionScoreSpec`,
      `AtomMapSpec`, `FragmentSpec`, `LabelMeasurementSpec`, `TracerSpec`, `ReactionSpec`, `ClauseSpec`,
      `CardinalitySpec`, `SymmetrySpec` and `SectorSpec`, and `HilbertSpec` as the user answers in 1.3
- [x] 3.7 Replace `LammpsFixSpec` and `MatchSpec` with keyword arguments of the callbacks that receive them
- [x] 3.8 Move every check of a removed spec to the `_check` of its owner, with errors that name the owner

## 4. Private and results

- [x] 4.1 Make `DrawSpec`, `MoveSpec`, `ObjectiveSpec`, `SamplerSpec`, `LinearObjectiveSpec`, `HolonomyScoreSpec` and
      `PricingGameSpec` private records of the modules that build them
- [x] 4.2 Turn `NetworkSnapshotSpec`, `AgentSnapshotSpec` and `SignatureSpec` into frozen `*Result` classes, and
      `RequirementSpec` with `_InteractionRequirementSpec` into one public `RequirementsResult`

## 5. Removal and dead code

- [x] 5.1 Remove every spec class that the audit table replaces, with its module, its export, its tests and every
      mention in docs and docstrings, and check with a search that none of their names is left in src, tests, docs
      or the README
- [x] 5.2 Audit every class, method and function of `src/skcomplex` for dead code, with a dead code finder and a
      search for each candidate's callers, including private helpers, unused parameters, unused constants and
      branches that no caller reaches, and remove what nothing uses. Known cases: the parameters `triad` and `extra`
      of `TriadVertexElement`, which nothing reads since Holme-Kim growth uses the `further` edges of `'add-node'`
- [x] 5.4 Clean up the code the change touched and its base classes: base class methods and hooks that no subclass
      or caller uses any more, overrides that repeat their base, helpers duplicated across modules by the rewrites,
      shims and branches kept only for the removed specs, and stale names in docstrings and comments
- [ ] 5.5 Read each duplicate the cleanup kept across packages, the two `FreeFlightInteraction` classes and the field
      copies of the core helpers `_resolve`, `_evaluate` and `_trend`, and report whether one copy can serve all and
      what would move where, without changing code, for the user to decide
- [x] 5.6 Check every constructor parameter stored as an attribute for a reader, and remove the dead ones with their
      tests and docs
- [x] 5.7 Merge the two `FreeFlightInteraction` classes into one in `systems/physics/common/particles`, used by both
      billiard systems, and drop their old exports
- [x] 5.8 Replace the mechanics copy of the core helpers `_resolve` and `_evaluate` with one public core function in
      the scikit-learn way, named by its operation, which `invariants` and `poisson_brackets` both call
- [x] 5.9 Add the kind `'reddening'` to the core `rolling` analysis, and read the reddening trend of `early_warning`
      from it, removing the climate copy of `_trend`
- [x] 5.3 Record in design.md what was removed and anything kept that looks unused, with the reason, such as public
      API or an extension point

## 6. Docs and close

- [x] 6.1 Update every example, guide page and README section that builds a removed spec
- [x] 6.2 Add the tests of public specs and of trajectory results, in the tests that mirror the packages
- [ ] 6.3 Run black, ruff, mypy, pydoclint, interrogate, lint-imports and the convention checks, the test groups of
      every touched package, and the full suite at the end
- [x] 6.4 Add delta specs that rewrite every requirement of the main specs that names a removed spec class, so that
      after the sync no main spec names one, as `isotope-labelling`, `learning-dynamics`, `symbolic-analysis`,
      `constraint-satisfaction`, `rewriting-systems`, `molecular-structures` and `search-processes` do now

- [x] 6.5 Rewrite the main spec requirements that still name removed or renamed classes, such as `MatchLaw`,
      `LocalRuleLaw`, `LinearProgramLaw` and `GreedyMatchingSpec`, with the names the code has now
- [x] 6.6 Rewrite the main spec requirements that name module paths that no longer exist, such as
      `skcomplex.core.components.systems` and `skcomplex.core.specs`, or that place a class in the wrong package

## 7. Audit for the scikit-learn way

- [x] 7.1 Audit the whole repository, the core, the systems, the docs and the README, for departures from the
      scikit-learn way: class and function shapes, constructor rules, fitted attributes, verbs, options and their
      params, results, validation and error messages, naming, module and package layout, and second ways to do one thing
- [x] 7.2 Write the findings in design.md as proposals, each with what it changes, why scikit-learn does it that way,
      the call sites it touches and whether it breaks the API, and ask the user which to accept
- [x] 7.3 Apply the accepted proposals, with their tests and docs, in the waves of design.md
  - [x] 7.3.1 Wave 1, core rules: validation hook, errors, solver cloning, core vocabularies, results, compile and run,
        and the core of one seed and run settings
  - [x] 7.3.5 Remove the spec concept: no `BaseSpec` base and no `Spec` suffix anywhere, every former spec a plain
        frozen class named for what it is and checked by its owner, and the constitution rules to match
  - [x] 7.3.2 Wave 2, analysis and experiments
    - [x] 7.3.2.1 Engine first: `Trajectory` to the frozen `TrajectoryResult`, `Step`, `StructureState`, `AgentView` and
          `SystemView` to `core/types.py`, and public names for the engine records read across packages
    - [x] 7.3.2.2 Analysis: kind settings in `kind_params`, one name per concept, plain results, trimmed union results
    - [x] 7.3.2.3 Experiments: scoring by name, no `solver=` or `observables=`, one executor and seeding, a dict result,
          the identification experiment
  - [x] 7.3.3 Wave 3, systems by field
  - [x] 7.3.4 Wave 4, privacy, attribute rules and docs
    - [x] 7.3.4.1 S7 for one-off parts: give Interaction a params argument read by its laws and by get_params, as
          FunctionTransformer takes kw_args, then move the model parameters of the systems that use one-off
          interactions from their elements onto them
    - [x] 7.3.4.2 Read the parameters of a component through one route, `get_params` or its private engine
          counterpart, in place of every `getattr` by a computed name in the core and the general systems, and add a
          convention check that reports such reads (answer of the user, 2026-12-02)
    - [x] 7.3.4.3 Give the general recipes and the general interactions `params`, so the systems built on them hold
          their model parameters on the interaction, and let observables and agent rules read interaction parameters
    - [x] 7.3.4.4 Move every model parameter still left on an element onto its interaction in every field, with no
          exception for recipe systems, agent models, values observables read, or `BeerGameSystem`, and restore the
          bounds of the moved parameters as checks of the interactions
    - [x] 7.3.4.5 Move every fixed value per member still on an element, such as masses, natural frequencies,
          couplings and values drawn per member, onto its interaction as a `PerMember` parameter, so elements hold
          only states. A value that several interactions read lives on one and the others read
          `s.<interaction>.<name>`
    - [x] 7.3.4.6 Set the learned attributes of a ready-made system only in `_prepare`: each system returns the
          `System` it builds from a private `_build_system`, and `BaseSystem._prepare` prepares it and sets `system_`,
          `states_`, `parameters_` and the rest, so `BaseSystem` writes no `prepare` of its own

## 8. Class attributes and compatibility (asked by the user, 2026-11-29)

- [x] 8.1 Audit every public class attribute in the library against scikit-learn, which keeps only private class
      attributes such as `_parameter_constraints` and states what an estimator is through tags, and propose where each
      kind goes: constructor parameters, tags, private attributes, or removal
- [x] 8.2 Audit how the core states which parts work together, solvers and backends with problems, analyses and
      experiments with systems and data, laws with spaces and times, against the tags of scikit-learn, and audit the
      number of core modules and classes for ones that can merge, and propose one tag system and the merges
- [ ] 8.3 Ask the user which proposals of 8.1 and 8.2 to accept, then apply them with their tests and docs
  - [x] 8.3.1 One tag system in `core/_tags.py` (T1, C3, C6) with one compatibility check and a common check suite
  - [x] 8.3.2 Solver variants as `method` options (T2)
  - [x] 8.3.3 Components: one time class, neighbourhoods as one option, private configuration and `visual` (T3, T4,
        C2, C5)
  - [x] 8.3.4 Engine merges and the approved moves (T5 to T9)
  - [x] 8.3.6 Rename the action of the engine classes `run` to `apply` and its hook `_run` to `_apply`, with every call
        site, test, doc page and the extension guide, after 8.3.2 and 8.3.4
  - [x] 8.3.7 Make every package hold only its concept, with the moves design.md lists, then check the engine,
        analysis, experiments and systems the same way
  - [x] 8.3.8 Keep only `get_declarations()` public, make `get_domain_kind` private, make the solver helpers private in
        the solvers that use them, and stop the Mesa solver importing `_DrawFunction`
  - [x] 8.3.5 Run settings as constructor parameters and catalog metadata off the class, in wave 3 (C1, C4)
