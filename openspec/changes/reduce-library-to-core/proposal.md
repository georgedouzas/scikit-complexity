## Why

The library ships 726 ready-made systems in `skcomplex.systems`, organised by field, and they can never be complete.
Physics alone has thousands of systems one could write down, so an importable catalogue promises a coverage the library
cannot keep. The systems are also the main cost of the project: most of the nightly time and memory, both crashes of
the nightly runs of 2026-12-18 and 2026-12-19, five extras that only they need, and 13 import contracts, 16 convention
rules, and a catalogue, an inventory, and generated pages that exist only for them. A system is better shown than
shipped: as a gallery script that builds it from the public names of the library, runs it, and checks what it shows.

With the systems gone, the `core` subpackage holds the whole library, so the level `skcomplex.core` names nothing and
can go.

## What Changes

- **BREAKING** `skcomplex.systems` is removed from the package. Each of the 726 ready-made systems becomes a gallery
  script under `docs/examples/<field>/<subfield>/plot_<system>.py` that defines its system inline from the public
  names of the library, runs it, and ends with the checks its tests make today as `assert` statements. The gallery
  scripts already exist, one per system, and import their system today. They now hold it.
- **BREAKING** The shared code of `skcomplex.systems` moves to the gallery too, not into the library: the 50 modules
  of `systems/general`, such as `ReactionInteraction`, `GradientInteraction`, `EulerLagrangeInteraction`, and
  `StockFlowSystem`, and the 139 modules of `systems/<field>/common`, such as the quantum operator laws and their
  compiler, the rewriting laws and their compiler, the spacetimes, the metabolic models, and the particles. They live
  in a gallery package `docs/examples/shared`, which the gallery run puts on the import path and the distribution
  never contains.
- The operator form stays whole in the library: `GeneratorLaw` and `DissipatorLaw` move from
  `skcomplex.systems.physics.common.quantum` into the library's laws and `OperatorSolver`, `UnitarySolver`,
  `LindbladSolver`, and `JumpTrajectoriesSolver` into its solvers. `OperatorCompiler` compiles the two laws, and the
  form runs with `LindbladSolver` by default. The qubits, the modes, and the quantum measures go to the gallery.
- **BREAKING** The `core` level is removed: `skcomplex.core.<name>` becomes `skcomplex.<name>` for the packages
  `components`, `engine`, `systems` (`BaseSystem` and `System`), `analysis`, and `experiments`, and for the root
  modules `base`, `types`, `extras`, `enums`, `errors`, and `_tags`. Every other package keeps its name and content.
  The top-level `skcomplex` re-exports the tags that `skcomplex.core` re-exports today.
- **BREAKING** `all_systems`, `import_extra`, `BaseSystem.get_field`, the `_topics` of system classes, the model
  catalogue, the model inventory (`docs/overview/inventory.toml`), and the generated Systems pages are removed.
- **BREAKING** The extras `physics-relativity`, `biology-metabolism`, `biology-structures`, `biology-rna`, and
  `optimization` are removed, since no module of the library uses them. Their libraries, EinsteinPy, COBRApy,
  StrainDesign, MICOM, Biopython, MDTraj, ViennaRNA, and pymoo, join the `gallery` dependency group.
- The stock-and-flow translator writes a self-contained module built from `System`, `Interaction`, and the laws of
  the library, instead of one that imports `skcomplex.systems.general.dynamics`.
- Every docstring example and test of the library that uses a ready-made system builds a small system inline
  instead: 194 docstring lines in 146 files and 110 test files.
- `tests/systems` is removed. The checks of `test_catalog.py` that every system conforms, builds, compiles, simulates,
  clones, and repeats with a seed become one shared check that every gallery script calls on the systems it defines.
- The `tests` session runs the core and the documents. The gallery session runs every script, and the nightly
  workflow runs it in one job per field in place of the system groups.
- The 26 active OpenSpec changes that add or edit ready-made systems are rewritten to add gallery examples, and every
  active change names the new module paths. Each rewritten change is posted again to its issue.
- The constitution drops the model library from its Project Profile, replaces the placement rule's recipes in
  `skcomplex.systems` with gallery scripts, and lets the root package hold the shared-leaf modules. Version 2.0.0.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `package-layout`: the packages without the `core` level, no `skcomplex.systems`, the root modules, the import
  contracts, and the placement of recipes in the gallery.
- `model-gallery`: the gallery holds the systems and their shared code, every script checks what it shows, and the
  shared gallery package.
- `optional-extras`: the five removed extras and the `gallery` group.
- `test-suite`: no system tests, the test groups, the nightly jobs per gallery field.
- `system-dynamics-import`: the self-contained module the translator writes.
- `user-documentation`: no ready-made systems, the user guide without the catalogue, and the gallery as the place of
  examples.
- `capability-tags`, `base-interfaces`, `system-modeling`, `simulation`, `analysis-interface`, `analysis-adapters`,
  `general-mechanisms`, `constraint-based-models`, `constraint-satisfaction`, `group-cellular-automata`,
  `kinetic-models`, `lattice-dynamics`, `molecular-structures`, `phase-space-fields`, `search-processes`,
  `symbolic-analysis`, `system-data`, `system-validation`: the module paths without `core`, and the requirements that
  name a ready-made system or a shared module of `skcomplex.systems`, which move to the gallery or go.
- Retired, every requirement removed, since all they describe lives in `skcomplex.systems`: `model-library`,
  `model-catalog`, `model-inventory`, `general-realizations`, `general-systems`, `isotope-labelling`,
  `curved-spacetimes`, `hydrodynamic-interactions`, `quantum-systems`, and `rewriting-systems`.

## Impact

- `src/skcomplex`: `systems/` (691 files) is deleted, and `core/` moves up one level. Hard-coded module strings move
  in `engine/translators/_module_writer.py`, `_expressions.py`, `_system_dynamics.py`, `engine/backends/_jax.py`,
  `engine/solvers/_gradient_descent.py`, and `engine/compile/_learning_compiler.py`.
- `docs/examples`: 727 scripts hold their systems and checks, and `docs/examples/shared` holds the shared code.
  `docs/generate_systems.py`, `docs/inventory_checks.py`, and `docs/overview/inventory.toml` are deleted.
  `docs/gallery_tools`, `docs/gallery_hooks.py`, and `docs/generate_components.py` stop reading the catalogue.
  `properdocs.yml` loses the Systems section.
- Tests: `tests/systems` (651 files) is deleted, `tests/core` becomes `tests`, the 110 test files that use a system
  build their own, and the root `conftest.py` loses the system parameters and the system extras.
- `pyproject.toml`: the extras, the `gallery` group, 13 import contracts removed and 4 renamed, the ruff, vulture, and
  deptry settings, `testpaths`. `pdm.lock` is relocked.
- `noxfile.py`, `.github/workflows/ci.yml`, `nightly.yml`, `docs.yml`, `release.yml`.
- `openspec/scripts/check_conventions.py`: 16 rules about systems go, and the rules about the core path read the new
  paths.
- `README.md`, the 52 pages of the user guide, `CONTRIBUTING.md`, and the changelog.
- `openspec/constitution.md` and 31 active changes with their issues.
