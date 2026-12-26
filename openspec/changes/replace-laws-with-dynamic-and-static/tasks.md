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
- [x] 2.3 Add the hook `_get_terms` to both laws, which lowers a law into one of the seven classes per field it uses,
  call it in the interaction's `_get_stated_terms` and in every reader of `laws_`, and verify `nox -s fast-3.14` passes
  with the seven classes and with the two laws
- [x] 2.4 Add a test that rewrites one system of each form of today with the two laws, ODE, SDE, jump, map, agent,
  lattice, Monte Carlo, renewal, fractional, DAE, linear program, and static, and verify each compiles to the same
  form, picks the same solver, and gives the same trajectory with the same seed

## 3. Run settings in the solvers

- [x] 3.1 Add `schedules` keyed by law label to `IterationSolver` and `LatticeSolver` and the key `laws` to the
  `phases` of `IterationSolver` and `MesaSolver`, add `activity` and `order` to `update_params` and `objective_params`
  with `infeasible` and `duals` to `StaticLaw`, pass the settings by label from the census to the interaction, which
  sets them on the terms it lowers, add the issue `law-unknown`, and verify tests of a schedule and a phase by label, an
  activity, the duals, and an unknown label
- [x] 3.2 Verify that each setting gives the same run on the solver or in the params dicts as on the seven classes,
  that the error of a run setting in a params dict names its new place, and that `nox -s fast-3.14` passes. The fields
  stay on the terms, which leave the surface in 6.3

## 4. Structure as state

- [x] 4.1 Give every member of a variable group a count, add the helpers `node(a)`, `edge(a, b)`, and `hyperedge(...)`
  to `components/laws/utils` and a live `degree` on networks, lower a jump that brings a count to 0 onto the removal of
  the member with the edges that end on it, and verify tests on a shrinking network on the NumPy and Numba backends that
  give the runs of the removal requests
- [x] 4.2 Add `along='pairs'` with the jump key `weight`, the role `created` with `reset` for start values from numbers
  and draws, and the helpers `move_links` and `copy_links`, lower each onto its request, and verify a test per helper, a
  test on a growing network on the NumPy and Numba backends, and a test that a created member joins the next draw
- [x] 4.3 Add the helper `paths(s.i, s.j)` as a factor of a weight drawn over the paths of length two, rewiring along
  edges, and the further edges of a created node that close triangles, lower each onto its request, reject a weight that
  reads a count of an edge, and verify a test per form and per error, and that preparing an interaction along pairs over
  100,000 members takes no longer than one along edges
- [x] 4.4 Rewrite the requirements of the `adaptive-networks` spec that still state a frequency per pair (independent
  ends, candidates, one drawn member, replacement) in terms of `weight` and `draw`, and rewrite its scenarios as tests
  with structural jumps, preferential attachment with a tail exponent within 0.3 of 3, the adaptive epidemic threshold,
  triangles, contraction, duplication, replacement, and one drawn member, and verify they pass
- [x] 4.5 Add the jump forms of the request settings that have none, joining two neighbours of `s.i` with `{edge(s.j,
  s.k): 1}` and the key `otherwise`, hyperedges with `hyperedge(s.i, s.j, size=k)`, marks and the values of new edges
  through `reset`, `parent` of `copy_links`, and edges from an edge, keep the request passes and the kernel that run the
  requests the jumps lower onto, and verify each form runs as its request on NumPy and Numba
- [x] 4.6 Let the `reset` of a created member read the values of the bound members, such as a trait plus a draw, which
  the kernel of today does not take, and verify the scenario Values from a parent

## 5. Run objectives and games

- [x] 5.1 Add the helpers `integral` and `final`, mark a `StaticLaw` that holds them as a run objective, and pass it
  to `OptimalControlSolver` in place of `controls` and `terminal`, and verify the tests of the `control` spec,
  including the agreement with a Riccati solution, pass with run objectives
- [x] 5.2 Mark a set of coupled objectives with disjoint `over` as a game with its players, keep uncoupled objectives
  as separate problems, add the issue `game-unsolved`, and verify tests of a duopoly marked as a game and two cells kept
  as two linear programs

## 6. Rewrite with the two laws

- [x] 6.1 Write a script that rewrites the plain calls of the seven classes, with positional and keyword fields, to the
  two laws, run it on `src`, `tests`, `docs/overview`, `README.md`, and `docs/examples`, rewrite by hand the calls it
  skips, and verify `grep -rnE "\b(Rate|Noise|Jump|Update|Constraint|Event|Objective)Law\(" src tests docs README.md`
  finds nothing outside the private terms
- [x] 6.2 Lower a `DynamicLaw` on a Hilbert-space target, its `rate` to the generator and its jumps to the
  dissipators, add the issue `operator-term`, rewrite the
  gallery's `SubstitutionLaw` and `ProductionLaw` as `DynamicLaw`s with an `update`, and verify
  `pytest tests/engine/solvers/test_operator.py`, `nox -s "gallery-run(field='physics')"`, and the rewriting
  scripts pass
- [x] 6.3 Rename the seven classes to the internal terms `RateTerm`, `NoiseTerm`, `UpdateTerm`, `JumpTerm`,
  `EventTerm`, `ConstraintTerm`, and `ObjectiveTerm`, and `GeneratorLaw` and `DissipatorLaw` to `GeneratorTerm` and
  `DissipatorTerm`, in the internal module `skcomplex.components.laws.terms` that the engine imports and the package
  `laws` does not export, so the engine reads all nine in one way, remove them and `BaseTerm` from the surface, move
  `TopologyKind` and `REQUEST_PARAMS` from `enums` into that module, so `request` and `request_params` live only on
  the terms the jumps lower onto, drop the `_law_classes` declarations of the gallery, and verify `nox -s fast-3.14`,
  the documents, and the changed gallery scripts pass, with the full gallery left to CI
- [x] 6.4 Rewrite the user guide's page on laws around the two laws, with a table from each old field to its new
  place, add a changelog entry with the same table, and verify `nox -s docs` passes

## 7. Constitution and active changes

- [x] 7.1 Amend `openspec/constitution.md`: the two laws in the Project Profile, written as scikit-learn estimators and
  no longer frozen values, `BaseLaw` private, the law fields and
  their params dicts, the placement rule's law kinds, version 3.0.0, and verify
  `grep -nE "seven|RateLaw|ObjectiveLaw" openspec/constitution.md` finds nothing
- [x] 7.2 Rewrite the laws of every active change with the two laws, and verify `openspec validate --all --strict`
  passes and the grep of 6.1 finds nothing in `openspec/changes` outside the archive
- [ ] 7.3 Post every edited change again to its issue with `openspec/scripts/change_issues.py post`

## Workflow follow-up

- Archive the change, commit, and close its issue.
