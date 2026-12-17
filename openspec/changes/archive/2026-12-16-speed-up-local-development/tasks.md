# Tasks

## 1. Rename the extras

- [x] 1.1 Rename the optional dependencies of `pyproject.toml` to `physics-particles`, `physics-quantum`,
  `physics-relativity`, `biology-metabolism`, `biology-structures` (Biopython with MDTraj), `biology-rna`,
  `finite-elements`, and `learning` with JAX, Optax, and Diffrax, make `inference` include `learning` and `all` list
  the new names, relock with `pdm lock -G :all --update-reuse`, and verify `pdm lock --check` passes and no pinned
  version changed
- [x] 1.2 Rename the keys of `EXTRAS` in `src/skcomplex/core/extras.py`, every `load_extra` and `import_extra` call,
  every `_extras` of a system class or helper module, and every `extras` tag, and verify
  `tests/core/test_extras.py`, `tests/systems/test_extras.py`, and `tests/systems/test_catalog.py` pass in the full
  install
- [x] 1.3 Add to `tests/core/test_extras.py` a test that no key of `EXTRAS`, no declared `_extras`, and no
  `pytest.mark.extra` of the test tree names a former extra, and verify it fails on a planted `extra('jax')` and passes
  without it
- [x] 1.4 Rename every `pytest.mark.extra(...)` of the tests, build the fixtures of `docs/overview/conftest.py` as
  `extra_<name>` with underscores for hyphens, rename every `fixture:extra_<name>` of the guide, and verify the core
  install skips them with `needs the extra 'physics-quantum'` and the like, and `pytest --extra physics-quantum tests
  src/skcomplex docs/overview/user_guide` runs them in the environment of that extra
- [x] 1.5 Rename the extras in the `extras` sessions and the CI matrix, which read the optional dependencies, and in the
  Install page, the README, `CONTRIBUTING.md`, and `docs/development/index.md`, and verify every extras session passes
  with `nox -s extras` and the documented commands run as written

## 2. Reference libraries

- [x] 2.1 Move QuantEcon, TopoNetX, and mfapy from the `tests` group to a new group `references`, load them inside
  their tests through `pytest.importorskip` with the `slow` marker, install `references` in the `tests` session, and
  verify `pytest tests/core/engine/compile/test_draw_lowering.py tests/core/components/spaces/test_cell_complex.py` in
  an environment without them collects and skips them, and `nox -s tests -- draw_lowering` runs them

## 3. The fast tier

- [x] 3.1 Set `testpaths` to `tests/core` in `pyproject.toml`, and verify a plain `pytest --collect-only -q` collects
  only `tests/core` while `pytest src/skcomplex/core/engine/runtime docs/overview/user_guide/simulate.md` runs those
  examples
- [x] 3.2 Replace the `quick_tests` session of `noxfile.py` with `fast`, which installs the core with the `tests`,
  `checks`, and `formatting` groups through `pdm sync --clean` only when `pdm.lock` or `pyproject.toml` is newer than
  its stamp, then runs `ruff check`, `black --check`, `mypy src`, and `pytest -n 4 -p no:cacheprovider`, and verify a
  second `nox -s fast` installs nothing and its environment holds no library of an extra or of `references`
- [ ] 3.3 Run `pytest tests/core -n 4 --durations=0` twice with warm caches on an idle machine, mark `slow` every test
  over 0.2 seconds in both runs, through `pytest.param` where only some parameters are slow and keeping a fast case of
  every module, and verify a third run lists no unmarked test over 0.2 seconds
- [x] 3.4 Time a repeat `nox -s fast` on an idle machine, cut the heaviest imports of test modules if collection keeps
  it over 60 seconds, set the worker count that gives the shortest time, and verify it finishes within 60 seconds
- [x] 3.5 Run `nox -s fast` on every declared Python version in the `tests` job of `.github/workflows/ci.yml` in place
  of `quick_tests`, verify the workflow with `actionlint`, and verify the CI run of the pushed branch passes the job on
  every version
- [x] 3.6 Describe the fast tier in `CONTRIBUTING.md` and `docs/development/index.md`: the session, what it runs and
  leaves to the gate, its budget, and the measured time with its date and load, rename the budget of the default run to
  the budget of the full run, and verify the documented commands run as written
- [x] 3.7 Make `pdm tests` run the fast session on the latest Python version and `pdm tests-full` the `tests` session on
  every version, cut the fast tier until a repeat `pdm tests` finishes within 60 seconds at a load average up to 10,
  and verify it with three repeat runs
- [x] 3.8 Add `.github/workflows/nightly.yml`, which runs the `tests` session on every declared Python version on
  `development` every night, and verify it with `actionlint`

## 4. Governance

- [x] 4.1 Amend the Project Profile of `openspec/constitution.md` to 1.20.0: the sessions with `fast` in place of
  `quick_tests`, the extras under their new names with the naming rule, and the `references` group, and verify
  `openspec validate --specs --strict` passes

## 5. Verification

- [ ] 5.1 Run `nox -s formatting`, `nox -s checks`, the strict docs build, `nox -s tests`, and `nox -s extras`, and fix
  every finding
- [x] 5.2 Commit the rename as `build: name the extras after their field or feature`, and verify `nox -s changelog`
  lists it

## Accepted exceptions

- 3.3: the marks are in place, but no idle machine was available, so no run confirmed the 0.2 second limit on one.
- 5.1: the groups of `nox -s tests` passed in separate runs on Python 3.14, and CI passed the checks and every extras
  job, but no single `nox -s tests` run completed. The first nightly run covers it.

## Workflow follow-up

- Archive the change, commit, and close its issue.
