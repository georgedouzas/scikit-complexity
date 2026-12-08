## 1. Kind `'phase'`

- [x] 1.1 Add `src/skcomplex/core/analysis/_rotation.py` with `KINDS`, `RotationNumberResult`, and
  `rotation_number`, carrying analysis tags for series, and the kind `'phase'` that unwraps around `expected_step`,
  reads the period from the entry, `2π`, or `period`, and fits the slope after `transient`, and verify the
  phase-slips and locked-phase scenarios of `AdlerEquationSystem` with tests in `tests/core/analysis/test_rotation.py`
- [x] 1.2 Read every member of a group as its own series, labelled `name[i]`, and verify the wrapped-phase-of-a-group
  scenario of `KuramotoSystem` with a test, marked `slow` if it takes more than a second
- [x] 1.3 Raise `AnalysisError` for a trajectory with no phase state and no variables, naming the states it holds, and
  verify with a test on `LogisticGrowthSystem`

## 2. Winding numbers

- [x] 2.1 Add the winding numbers, the frequency over the period or over `reference`, and verify the rigid-rotation,
  mode-locking, and ratio-to-a-drive scenarios with tests on `CircleMapSystem` and on an array
- [x] 2.2 Verify with a test that the circle map with `K = 0` and `Omega = 0.6` gives 0.6 with `expected_step=0.6`,
  and `-0.4` without it, as the docstring states

## 3. Kind `'plane'`

- [x] 3.1 Add the kind `'plane'`, with the angle `atan2(-(v - v0), x - x0)` around `center` or the time mean, and the
  derivative `name'` of a state named alone, and verify the harmonic-motion and Van der Pol scenarios with tests
- [x] 3.2 Raise `AnalysisError` for other than a pair or one state with a derivative, and verify the
  wrong-number-of-series scenario with a test

## 4. Surface and documentation

- [x] 4.1 Re-export `rotation_number` and `RotationNumberResult` from `src/skcomplex/core/analysis/__init__.py`, add
  `rotation_number` to the registry of `_discovery.py`, and verify that `applicable_analyses` lists it for a trajectory
  of `KuramotoSystem` in `tests/core/analysis/test_discovery.py`
- [x] 4.2 Write the docstrings of the module, the result, and the function, with a doctest of the circle map, and
  verify the doctest runs
- [x] 4.3 Add a rotation number subsection to Chaos and long-term behaviour in `docs/overview/user_guide/analyse.md`,
  and verify the page's Python blocks run under `pytest-markdown-docs`
- [x] 4.4 Add a section to the gallery example `docs/examples/mathematics/dynamical_systems/plot_circle_map.py`,
  since the gallery keeps one example per system, which plots the winding number of the circle map at `K = 1` against
  `Omega` read by `rotation_number`, and verify the gallery check passes
- [ ] 4.5 Commit the analysis as a conventional `feat(analysis)` commit that references #110, and verify
  `nox -s changelog` lists it

## 5. Verification

- [ ] 5.1 Run `nox -s checks`, the tests of `tests/core/analysis`, the gallery check, and the strict docs build, and
  fix every finding
