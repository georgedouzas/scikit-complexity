# Tasks

## 1. Rebase

- [x] 1.1 Once `reduce-library-to-core` is archived, rebase every spec delta of this change on the main specs it left,
  drop the deltas of retired specs, write the paths without `core`, and verify
  `openspec validate replace-laws-with-dynamic-and-static --strict` passes

## 2. The two laws beside the seven

- [x] 2.1 Rename the frozen base of the seven classes to `BaseTerm`, add `DynamicLaw` and `StaticLaw` to
  `components/laws` as scikit-learn estimators on a `BaseLaw` that derives from `BaseEstimator`, each with an explicit
  keyword-only constructor that only stores its arguments, with docstrings, runnable examples, and a section of the
  guide page on laws, and verify tests that a positional argument raises `TypeError`, and that `get_params`,
  `set_params`, and `clone` work
- [x] 2.2 Add the checks of their fields to the interaction's `_check`, with an error that names the label, the field,
  and the fix, and verify a test per rule of the `law-kinds` spec: `update` with `rate`, `probability` in continuous
  time, `waiting` with `frequency`, `constraint` with `objective`, an unknown key of `noise_params` or `update_params`
- [ ] 2.3 Rename the seven classes to the private terms `_RateTerm`, `_NoiseTerm`, `_UpdateTerm`, `_JumpTerm`,
  `_EventTerm`, `_ConstraintTerm`, and `_ObjectiveTerm`, keep public aliases for the duration of this change, add
  `LawTermsPass` as the first pass of the compiler, which lowers each public law into one term per field it uses, and
  verify `nox -s fast-3.14` passes with the seven classes and with the two laws
- [ ] 2.4 Add a test that rewrites one system of each form of today with the two laws, ODE, SDE, jump, map, agent,
  lattice, Monte Carlo, renewal, fractional, DAE, linear program, and static, and verify each compiles to the same
  form, picks the same solver, and gives the same trajectory with the same seed

## 3. Run settings in the solvers

- [ ] 3.1 Add `schedules`, `phases`, and `activities` keyed by law label to `IterationSolver`, `LatticeSolver`, and
  `MesaSolver`, and `infeasible` and `duals` to the solvers of linear programs, add the issue `law-unknown`, read them
  in the passes that read the law fields today (`_functions.py`, `_draw_lowering.py`, `_residences.py`,
  `_activities.py`, `_lattices.py`, `_linear_programs.py`), and verify the tests of those passes pass with the settings
  on the solver
- [ ] 3.2 Remove `schedule`, `schedule_params`, `phase`, `activity`, `infeasible`, and `duals` from the terms, and
  verify `nox -s fast-3.14` passes

## 4. Structure as state

- [ ] 4.1 Give every member of a variable group a count, expose `s.edge(a, b)` and `s.hyperedge(...)` to laws, remove
  a member whose count reaches 0 with the edges that end on it, and verify tests on a growing and a shrinking network
  on the NumPy and Numba backends
- [ ] 4.2 Add the binding `'pairs'`, the role `created` with `reset` for start values, and the helpers `move_links`
  and `copy_links`, and verify a test per helper and a test that a created member joins the next draw
- [ ] 4.3 Classify pair frequencies in the compiler, edge factor over the edge list, product of member weights by sum
  trees, shared neighbours by paths of length two, add the issue `pairs-dense` for the rest and `group-variable` for a
  backend that cannot change sizes, and verify a test per class and per issue, and that preparing a pair binding over
  100,000 members takes no longer than the edge group of today
- [ ] 4.4 Rewrite the scenarios of the `adaptive-networks` spec as tests with structural jumps, preferential
  attachment with a tail exponent within 0.3 of 3, the adaptive epidemic threshold, triangles, contraction,
  duplication, replacement, and one drawn member, and verify they pass
- [ ] 4.5 Remove `request`, `request_params`, `REQUEST_PARAMS`, `TopologyKind` and its passes `SplitRequestsPass`,
  `MaskRequestsPass`, `RequestJumpsPass`, and `TowardsPass`, keep the kernel that applies count changes, and verify
  `nox -s fast-3.14` passes

## 5. Run objectives and games

- [ ] 5.1 Add the helpers `integral` and `final`, mark a `StaticLaw` that holds them as a run objective, and pass it
  to `OptimalControlSolver` in place of `controls` and `terminal`, and verify the tests of the `control` spec,
  including the agreement with a Riccati solution, pass with run objectives
- [ ] 5.2 Mark a set of coupled objectives with disjoint `over` as a game with its players, keep uncoupled objectives
  as separate problems, add the issue `game-unsolved`, and verify tests of a duopoly marked as a game and two cells kept
  as two linear programs

## 6. Rewrite with the two laws

- [ ] 6.1 Write a script that rewrites the plain calls of the seven classes, with positional and keyword fields, to the
  two laws, run it on `src`, `tests`, `docs/overview`, `README.md`, and `docs/examples`, rewrite by hand the calls it
  skips, and verify `grep -rnE "\b(Rate|Noise|Jump|Update|Constraint|Event|Objective)Law\(" src tests docs README.md`
  finds nothing outside the private terms
- [ ] 6.2 Lower a `DynamicLaw` on a Hilbert-space target, its `rate` to the generator and its jumps to the
  dissipators, make `GeneratorLaw` and `DissipatorLaw` private terms, add the issue `operator-term`, rewrite the
  gallery's `SubstitutionLaw` and `ProductionLaw` as `DynamicLaw`s with an `update`, and verify
  `pytest tests/engine/solvers/test_operator.py`, `nox -s "gallery-run(field='physics')"`, and the rewriting
  scripts pass
- [ ] 6.3 Remove the public aliases of the seven classes and the re-export of `BaseLaw`, and verify `nox -s tests` and
  `nox -s gallery` pass
- [ ] 6.4 Rewrite the user guide's page on laws around the two laws, with a table from each old field to its new
  place, add a changelog entry with the same table, and verify `nox -s docs` passes

## 7. Constitution and active changes

- [ ] 7.1 Amend `openspec/constitution.md`: the two laws in the Project Profile, written as scikit-learn estimators and
  no longer frozen values, `BaseLaw` private, the law fields and
  their params dicts, the placement rule's law kinds, version 3.0.0, and verify
  `grep -nE "seven|RateLaw|ObjectiveLaw" openspec/constitution.md` finds nothing
- [ ] 7.2 Rewrite the laws of every active change with the two laws, and verify `openspec validate --all --strict`
  passes and the grep of 6.1 finds nothing in `openspec/changes` outside the archive
- [ ] 7.3 Post every edited change again to its issue with `openspec/scripts/change_issues.py post`

## Workflow follow-up

- Archive the change, commit, and close its issue.
