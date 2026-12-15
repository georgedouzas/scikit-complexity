## Context

See proposal.md for the motivation. The measurements below were taken on 2026-12-14 and 2026-12-15 on the 8-CPU
development machine, with another project's load average between 4 and 37, so the CPU times are more reliable than the
wall times.

- The default run in the core install, `pytest -n 3` with the `testpaths` `tests`, `src/skcomplex`, `README.md`, and
  `docs/overview/user_guide`, takes 8:04 to 9:08 and holds 10088 tests and 1283 s of test time: 815 s in
  `tests/systems`, 273 s in `tests/core`, 129 s in the documentation blocks, and 66 s in the docstring examples.
- Collecting the default run costs 58 s of CPU: `src/skcomplex` 41 s, `tests/core` 20 s, `tests/systems` 20 s, the
  documents 12 s, of which about 12 s is the start-up shared by all of them. Every xdist worker pays the collection
  again.
- The start-up of a worker imports Sage, SciPy, and pandas with pyarrow first, 6 to 9 s of CPU under load, then Mesa,
  scikit-learn, Matplotlib, and Numba.
- `tests/core` holds 3823 tests, and 3590 of them take at most 0.2 s, 56 s of test time together. The 233 others take
  217 s.
- With warm caches `ruff check` takes 0.2 s, `black --check` 1.2 s, and `mypy src` 2.5 s. The rest of the gate is
  slower: `bandit` 15 s, `pydoclint` 10 s, `vulture` 9 s, `interrogate` 3 s, and the conventions check 135 s, and
  `nox -s checks` runs 12 sessions, each with an install.
- The `tests` dependency group holds three reference libraries, each read by one test file: QuantEcon by
  `tests/core/engine/compile/test_draw_lowering.py`, TopoNetX by `tests/core/components/spaces/test_cell_complex.py`,
  and mfapy, installed from a Git commit, by `tests/systems/biology/systems_biology/test_carbon_13_mfa.py`.
- The extras of #164 are merged into `development` and not released, so no published version carries their names.
- Systems that declare an extra today, by extra: `algebra` 11 automata and the perceptron of satisfiability,
  `metabolism` 6, `relativity` 5, `learning` 3, `structures` 2, and `jax`, `fields`, `quantum`, `rna`, `analysis`, and
  `optimization` one each. `particles` serves `LammpsSolver`, `fields` the finite-element spaces and the field
  lowering, `quantum` the operator compiler and the quantum package of physics, and `algebra` the automata of computer
  science, the symmetric groups of rules, and the elementary modes of the core.

## Goals / Non-Goals

**Goals:**

- `nox -s fast` answers within 60 seconds on an idle 8-CPU machine once its environment and caches exist.
- Every extra is named after its field or its feature, and the rename reaches every place that names an extra.

**Non-Goals:**

- Moving a runtime dependency out of the core. The user chose to keep them.
- Speeding up the full suite, the gate, or the extras sessions beyond what the slow marks move out of the fast tier.
- Compatibility aliases for the old extra names, since none was released.

## Decisions

- **The new extras.** The rule of the spec gives this table. An extra whose users are the systems of one field, with
  the core code that only those systems use, takes the field. An extra that a core feature of any field uses keeps the
  feature's name.

  | Former | New | Why |
  | --- | --- | --- |
  | `particles` | `physics-particles` | LAMMPS runs the particle systems of physics |
  | `quantum` | `physics-quantum` | QuTiP serves the operator dynamics of the quantum systems |
  | `relativity` | `physics-relativity` | EinsteinPy serves the spacetimes of physics |
  | `metabolism` | `biology-metabolism` | the metabolic systems of biology |
  | `structures`, `trajectories` | `biology-structures` | MDTraj reads only the trajectories of the protein systems |
  | `rna` | `biology-rna` | ViennaRNA, kept apart for its licence |
  | `fields` | `finite-elements` | scikit-fem assembles the finite-element spaces of any field |
  | `jax` | `learning` | JAX, Optax, and Diffrax train systems by gradient steps, the learning feature |
  | `algebra`, `analysis`, `learning`, `inference`, `optimization`, `exchange` | unchanged | core features |

  Alternatives: a field prefix for every extra, such as `computer-science-algebra`, was rejected because the
  automata, the rules, and the elementary modes of three packages share GAP and polyhedra. Keeping `trajectories`
  apart was rejected because its one reader is the structure module. A `jax` extra kept as a dependency of `learning`
  was rejected because it names a library.

- **One rename, everywhere.** The keys of `EXTRAS` in `skcomplex.core.extras` change, and so does every
  `load_extra(..., '<extra>', ...)` call, every `_extras` of a system class or helper module, every `extras` tag,
  every `pytest.mark.extra(...)`, every `fixture:extra_<name>` of the guide, the optional dependencies and the
  `inference` and `all` self-references of `pyproject.toml`, the matrix of CI, and the docs. The documentation fixture
  of an extra is `extra_<name>` with underscores for hyphens, `extra_physics_quantum`, since a fixture name is a
  Python identifier, and `docs/overview/conftest.py` builds the fixtures from `EXTRAS` with that mapping. The nox
  `extras` session keeps reading its parameters from the optional dependencies. A test of the table checks that no
  key, tag, or mark names a former extra.

- **The fast session.** `nox -s fast` replaces `quick_tests`, on every declared Python version so that CI can run it
  on each, and runs on the latest locally. It installs the core with the `tests`, `checks`, and `formatting` groups
  through `pdm sync --clean`, and only when `pdm.lock` or `pyproject.toml` is newer than a stamp it writes into its
  environment, so a repeat run spends no time installing. It then runs `ruff check src tests docs noxfile.py`,
  `black --check` on the same paths, `mypy src`, and `pytest -n 2 -p no:cacheprovider` with no paths, which takes
  `tests/core` from `testpaths`, without coverage. Alternatives: a pre-commit hook was rejected because it runs on
  staged files and skips the tests; `-n auto` was rejected because each worker pays 20 s of CPU to collect
  `tests/core`, and 8 workers on 8 CPUs leave the checks no room. Two workers take the time of four, 45 s against 43
  to 52 s on 2026-12-15, with about half the CPU, so a busy machine slows them less.

- **The commands.** `pdm tests` runs the fast session on the latest Python version, since it is the command of the
  loop of a change, and `pdm tests-full` runs the `tests` session on every version. A bare `nox -s fast` runs every
  version, so the docs name `pdm tests`. The check of every ready-made system in `test_observables.py` is slow as a
  whole, since it took 12 of the 100 s of test time and all but one of its sampled systems had nothing to compare.

- **The nightly run.** `.github/workflows/nightly.yml` runs the `tests` session on every declared Python version, since
  the push jobs run no slow test that needs no extra. GitHub runs a schedule from the default branch only, so the
  workflow starts once it is on `main`, and it checks out `development`.

- **The plain run.** `testpaths` becomes `["tests/core"]`, and `addopts` keeps `--doctest-modules --markdown-docs`, so
  named source and document paths still run their examples. The `tests` session already passes its three groups of
  paths, and the `extras` session and CI already pass theirs, so they keep running everything.

- **The fast limit of the unit tests.** The measurement task runs `pytest tests/core -n 4 --durations=0
  --junitxml=...` twice with warm caches on an idle machine, and marks `slow` every test over 0.2 s in both runs. Where
  only some parameters of a test are slow, the slow parameters get the mark through `pytest.param`. Where a module
  would lose all of its tests, a representative fast case stays, as the requirement on long modules asks. The first
  call of a Numba kernel compiles it, so a test that is slow only on a cold cache is not marked.

- **References.** A new dependency group `references` holds QuantEcon, TopoNetX, and mfapy, and the `tests` session
  installs it. The three test files import them inside the tests through `pytest.importorskip`, so collection needs
  none of them, and those tests carry `slow`. deptry keeps the libraries as development dependencies.

- **CI.** The `tests` job runs `nox -s fast` on every declared Python version in place of `quick_tests`. The `extras`
  job keeps one job per extra under the new names.

- **The constitution amendment.** The Project Profile lists the sessions with `fast` in place of `quick_tests`, the
  extras under their new names with the naming rule, and the `references` group. A MINOR amendment, 1.19.0 to 1.20.0:
  it renames extras and adds a session, and no rule tightens.

- **Changelog.** The extras were never released, so the rename is a `build:` commit without a breaking trailer, and
  the breaking entry of #164 in the next release names the old purpose-based split only. The changelog had no section
  for `build:` commits, so `CHANGELOG_ARGS` of `noxfile.py` gains `build`, and the rename is listed under "Build".

## Risks / Trade-offs

- [Collection of `tests/core` per worker, 20 s of CPU, takes most of the budget] → The measurement task times the
  collection with `-X importtime` and cuts the heaviest imports of test modules by moving them into the tests that use
  them, and it records the worker count that gives the shortest wall time.
- [A cold first run exceeds the budget, since Numba compiles its kernels and mypy builds its cache] → The budget is for
  a repeat run, as the spec says, and the docs say so.
- [Contributors miss a failing system test or doctest that the fast tier no longer runs] → The `tests` session and CI
  run them; the contributing docs say that the fast tier is for the loop of a change and the gate before a PR.
- [A busy machine, as during the measurements here, makes the 60 s budget look missed] → The docs record the load
  average with the measured time, and the budget holds on an idle machine.
- [The hyphenated extra names in markers and fixtures diverge] → The mapping is one function, and the test of the
  table checks marks, tags, and fixtures against `EXTRAS`.

## Migration Plan

Merge into `development` before the next release, so the release notes name only the new extras. Contributors run
`nox -s fast` once to create its environment.
