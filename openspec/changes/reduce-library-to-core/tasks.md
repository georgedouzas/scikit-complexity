# Tasks

## 1. Build systems inline in the core's docstrings and tests

- [x] 1.1 Add to `tests/conftest.py`, which the tests already import their helpers from, the builders of the small
  systems the tests use most, logistic growth, Lotka-Volterra, an Ising lattice, an SIR process, a logistic map, the
  Lorenz flow, a Poisson process, an ideal gas, and agent populations, each returning a `System` built from `Element`,
  `Interaction`, and laws with the labels and parameters of the ready-made system it replaces, and verify, while the
  ready-made systems still exist, that each builder gives the same trajectory as its ready-made system with the same
  seed
- [x] 1.2 Rewrite the 110 files of `tests/core` that import `skcomplex.systems` to use the builders or a system of
  their own, and verify `grep -rln "skcomplex.systems" tests/core` finds nothing and `nox -s fast-3.14` passes
- [x] 1.3 Rewrite `tests/core/engine/compile/test_observables.py`, which runs every ready-made system, to run the
  builders, remove `_system_params` and the use of `all_systems` from `tests/conftest.py`, and verify the module passes
- [x] 1.4 Rewrite the 194 docstring lines in 146 files of `src/skcomplex/core` that import a ready-made system to
  build the system inline, and verify `pytest src/skcomplex/core --doctest-modules` passes and
  `grep -rn "skcomplex.systems" src/skcomplex/core` finds only `SYSTEMS_PACKAGE` and `STOCK_FLOW_MODULE`

## 2. Move the systems into the gallery

- [x] 2.1 Create `docs/examples/shared` with `checks.py` holding `check_system`, which builds, validates, compiles,
  simulates a few frames, clones, logs to Rerun, repeats with a seed when the prepared system is stochastic, and
  compares the Jacobian with finite differences for an ODE form, and runs the observers it is given beside the
  default `RerunObserver`. Put `docs/examples` on `sys.path` through `GalleryBuild.add_shared_path`, which the runner
  and `docs/gallery_conf.py` call, mark `shared` first party for ruff, keep `shared` out of mkdocs-gallery, which reads
  only the field folders of `examples_dirs`, and verify a script that imports `shared.checks` runs through
  `python -m gallery_tools run --all <name>`
- [x] 2.2 Add the session `gallery-run` to `noxfile.py`, parametrised by field, which runs the scripts of a field and
  their checks with `gallery_tools run --all --no-capture --field <field>`, without screenshots or the site, and
  verify `nox -l` lists it per field
- [x] 2.3 Copy the modules of `systems/general` to `docs/examples/shared/general/<concept>.py` and those of
  `systems/<field>/common` to `docs/examples/shared/<field>/<family>.py`, importing the library by its public names and
  each other as `shared.<...>`, and move their tests into the checks of the scripts that use them. The originals stay
  until task 3.1 deletes the package, so the ready-made systems keep running meanwhile. Verify every script that
  imports them runs
- [x] 2.3a Move `GeneratorLaw` and `DissipatorLaw` to `src/skcomplex/core/components/laws` and `OperatorSolver`,
  `UnitarySolver`, `LindbladSolver`, and `JumpTrajectoriesSolver` to `src/skcomplex/core/engine/solvers`, export them,
  make `OperatorCompiler` add the two laws, make `LindbladSolver` the default solver of the operator form, move their
  tests to `tests/core` on qubits built in `tests/core/engine/conftest.py`, rewrite their docstrings on a plain
  `Element` with a Hilbert space, and verify the Rabi, decay, and seeded jump checks pass with `physics-quantum`
- [x] 2.4 For each field, in its own commit, move each system class into its gallery script, after its prose and
  before its run, call `check_system` on it, and append its former test module as `assert` statements, with
  `expect_error` of `shared.checks` for `pytest.raises`, in a final `# %% Checks` cell. A component that several
  scripts use goes to `docs/examples/shared/<field>/<family>.py`, one that a single script uses stays in it. Leave the
  ready-made package and `tests/systems` for task 3.1, and verify no script of the field imports `skcomplex.systems`
  and `nox -s "gallery-run(field='<field>')"` passes. Fields: biology, chemistry, computer_science, economics,
  engineering, mathematics, physics, social
- [x] 2.5 Write self-contained stock-and-flow modules in the translator, built from `System`, `Interaction`, and rate
  laws with mapping targets, translate `social/organizations/plot_translated_world_population.py` again, and verify
  `pytest tests/core/engine/translators` passes and the written module imports only public names of the library
- [x] 2.6 Move the custom visuals of the systems, `GeometryVisual`, `CayleyVisual`, and `BackboneVisual`, with their
  observers into the scripts that use them or into `docs/examples/shared`, add a gallery script whose custom observer
  records the largest cluster beside the default `RerunObserver`, and verify its page shows both outputs and
  `check_system` fails when a planted observer raises
- [x] 2.7 Show on the gallery page of a script the source link of each shared module it imports, in place of the
  "About the system" block, and verify the built page of a script that imports `shared.physics.quantum` links it

## 3. Remove the systems package and its tooling

- [x] 3.1 Delete `src/skcomplex/systems`, `tests/systems`, `docs/generate_systems.py`, `docs/inventory_checks.py`, and
  `docs/overview/inventory.toml`, remove `BaseSystem.get_field`, `SYSTEMS_PACKAGE`, and the `_topics` reads, and verify
  `nox -s fast-3.14` passes and `src/skcomplex` holds `core` alone
- [x] 3.2 Remove the 13 systems contracts of import-linter and the contract that forbids the core to import the
  systems, the systems paths of ruff, vulture, and deptry, the Systems section and the `generate_systems.py` script of
  `properdocs.yml`, and the catalogue reads of `docs/gallery_tools`, `docs/gallery_hooks.py`, and
  `docs/generate_components.py`, and verify `lint-imports`, `deptry`, `vulture`, and `nox -s docs` pass
- [x] 3.3 Remove the 12 systems rules of `check_conventions.py` and their constants, add a rule that every module of
  `docs/examples/shared` is imported by at least two gallery scripts, and verify `pdm checks conventions` passes and
  fails on a planted shared module that one script imports. Hold a core docstring example to ten lines without its
  imports, and trim the longer ones
- [x] 3.4 Remove the extras `physics-relativity`, `biology-metabolism`, `biology-structures`, `biology-rna`, and
  `optimization` from `pyproject.toml` and `EXTRAS`, add their libraries to the `gallery` group, relock with
  `pdm lock -G :all --update-reuse`, move the `extra('biology-metabolism')` marks of
  `tests/core/engine/solvers/test_split.py` and `tests/core/engine/viz/test_linear_programs.py` to systems that need
  no extra, and verify `pdm lock --check` passes and `nox -s extras` passes for every remaining extra
- [x] 3.5 Remove the reads of system extras from the root `conftest.py`, keep the doctest extras of library modules,
  and verify `pytest src/skcomplex --doctest-modules` passes in the core install
- [x] 3.6 Reduce `TEST_GROUPS` to `core` and `documents`, update `nightly.yml` to run the test groups and one
  `gallery-run` job per field, `ci.yml` to drop the catalogue steps and hash `docs/examples/**` in the gallery cache
  key, and `docs.yml` and `release.yml` to install the `gallery` group in place of the removed extras, and verify
  `actionlint` passes on the four files

## 4. Remove the core level

- [x] 4.1 Move every file of `src/skcomplex/core` up one level with `git mv`, so `skcomplex.core.<name>` becomes
  `skcomplex.<name>`, move the re-exports and the docstring of `skcomplex/core/__init__.py` into
  `skcomplex/__init__.py`, move `tests/core/*` up to `tests/`, and commit the moves alone, and verify `git show --stat`
  lists renames and the two `__init__` files only
- [x] 4.2 Rewrite `skcomplex.core.` to `skcomplex.` and `skcomplex/core/` to `skcomplex/` in the sources, including
  the module strings of `engine/translators/_module_writer.py`, `_expressions.py`, `_system_dynamics.py`,
  `engine/backends/_jax.py`, `engine/solvers/_gradient_descent.py`, and `engine/compile/_learning_compiler.py`, and in
  the tests, the README, the user guide, the gallery, `docs/*.py`, `docs/gallery_tools`, `noxfile.py`, `conftest.py`,
  `pyproject.toml` (with `testpaths` set to `tests`), and the workflows, and verify
  `grep -rn "skcomplex\.core\|skcomplex/core\|tests/core"` finds nothing outside `openspec` and the changelog, since
  groups 5 and 6 and the archive rewrite the constitution, the active changes, and the specs
- [x] 4.3 Rename the four layering contracts of import-linter to the new package names, update the rules of
  `check_conventions.py` that name `core` (`LAYOUT_PACKAGES`, `COMPUTED_READ_FOLDERS`, the placement maps,
  `GENERATED_CLASSES_ALLOWED`), and verify `lint-imports` and `pdm checks conventions` pass
- [x] 4.4 Run `nox -s tests` and `nox -s gallery` once in full, and verify both pass

## 5. Documentation and constitution

- [x] 5.1 Rewrite the README and the user guide without ready-made systems: remove `select_a_ready_made_system.md` and
  `system_classes.md`, move `core_components/general.md` beside its code to `docs/examples/shared/general/README.md`,
  point every example at the gallery, and verify `nox -s docs` passes and `grep -rn "skcomplex\.systems\.[a-z]"
  README.md docs/overview` finds nothing
- [x] 5.2 Add a changelog entry that lists the removed package, the moved paths, and the removed extras, and say on
  the first page of the user guide where the systems went and how to copy one, and verify the built page shows it
- [x] 5.3 Amend `openspec/constitution.md`: the shared-leaf and top-level rules of the body, the placement rule
  without `skcomplex.systems`, the Project Profile without the model library, its extension points of
  `skcomplex.systems.general`, and the removed extras, the new paths throughout, version 2.0.0, and verify
  `grep -n "skcomplex\.core\|skcomplex\.systems\.[a-z]" openspec/constitution.md` finds nothing
- [x] 5.4 Update `CONTRIBUTING.md` and `docs/development/index.md` for the gallery checks and the new paths, and
  verify the commands they name run as written

## 6. Active changes

- [ ] 6.1 Rewrite the 26 active changes that add or edit systems: a system becomes a gallery script with its checks,
  a `model-library` delta becomes a `model-gallery` delta, a module of `systems/general` or `<field>/common` becomes a
  module of `docs/examples/shared`, and verify `openspec validate --all --strict` passes
- [x] 6.2 Rewrite `skcomplex.core.` to `skcomplex.` in every active change, and verify
  `grep -rn "skcomplex\.core" openspec/changes --exclude-dir=archive` finds nothing
- [ ] 6.3 Post every edited change again to its issue with `openspec/scripts/change_issues.py post`, and verify each
  issue body matches its change with `change_issues.py render`

## Workflow follow-up

- Archive the change, commit, and close its issue.
