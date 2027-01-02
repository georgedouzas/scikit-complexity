## Context

See proposal.md for the motivation. The counts below were taken on 2026-12-20 on `development` at `de91aeb39`.

- `src/skcomplex/systems` holds 691 files: 578 modules, of which 139 sit under `<field>/common` and 50 under
  `general`, and 113 `__init__` files. 726 classes declare `_topics`. Its modules hold 4092 lines that import the core.
- The core never imports `skcomplex.systems`, and an import contract and a convention rule enforce it. Two places
  name it as a string: `BaseSystem.get_field` reads `SYSTEMS_PACKAGE = ('skcomplex', 'systems')` in
  `core/systems/_base.py:90`, and the stock-and-flow translator writes modules that import `FlowInteraction`,
  `StockFlowSystem`, and `FlowTable` from `skcomplex.systems.general.dynamics`
  (`engine/translators/_module_writer.py:156`).
- 194 docstring lines in 146 core files import a ready-made system, 52 distinct classes, most often
  `LogisticGrowthSystem` (39), `LotkaVolterraSystem` (26), `HarmonicOscillatorSystem` (9), `BarabasiAlbertSystem`
  (8), and `BoltzmannWealthSystem` (7). 110 files of `tests/core` import one, most often `LogisticGrowthSystem` (19),
  `LotkaVolterraSystem` (18), `IsingSystem` (15), `SIRSystem` (12), `PopulationElement` (12), and
  `LogisticMapSystem` (10). `tests/core/engine/compile/test_observables.py` runs every system through the root
  `conftest.py`, which builds one parameter per system from `all_systems`.
- `tests/systems` holds 524 test modules, 18 `conftest.py` files with run helpers, `test_catalog.py`, which checks
  that every system conforms, builds, compiles, simulates, logs to Rerun, clones, repeats with a seed, and has a
  Jacobian that matches finite differences, and `test_extras.py`, which checks the imports without extras.
- `docs/examples` holds 727 scripts `plot_<system>.py` in 8 fields and 54 subfields, 726 of which import their system
  from `skcomplex.systems`. They hold 2 `assert` statements in all. `docs/gallery_tools` runs a script with
  `runpy.run_path`, and the gallery pages read the docstring of the system for "About the system" and "References"
  through `library_systems()`.
- Five extras serve systems alone: `physics-relativity`, `biology-metabolism`, `biology-structures`, `biology-rna`,
  and `optimization`. The others serve the core: `physics-particles` the LAMMPS solver, `physics-quantum` the operator
  compiler, `finite-elements` the cell complexes and the field lowering, and `algebra`, `analysis`, `learning`,
  `inference`, and `exchange` their features.
- `pyproject.toml` holds 18 import contracts: 4 for the layering of `skcomplex.core`, 1 that forbids the core to
  import the systems, and 13 for the systems. `check_conventions.py` holds 16 rules about the systems, and 109 of its
  lines name `core`.
- 77 main specs: 6 are about the systems alone, 20 name `skcomplex.core.` paths (98 lines), and 24 name
  `skcomplex.systems` (152 lines). 26 of the 31 active changes add or edit ready-made systems, 20 of them with a
  `model-library` delta.

## Goals / Non-Goals

**Goals:**

- The distribution holds the library alone, under `skcomplex.<package>`, and nothing of a field.
- Every system of today stays shown, run, and checked, as a gallery script.
- No check of today is lost: what a system test asserts, its script asserts.

**Non-Goals:**

- Changing a law, a solver, or any behaviour of the library. Change `replace-laws-with-dynamic-and-static` follows.
- Compatibility aliases for `skcomplex.core` or `skcomplex.systems`. The package is at 0.x and says so.
- Pruning the gallery. Every system of today keeps its script.

## Decisions

- **Systems become their gallery scripts.** A script defines its elements, interactions, and system classes at the
  top, after its prose, runs them as it does today, and ends with the checks of its former test module as `assert`
  statements in a final `# %%` cell titled "Checks". The alternative, a test module beside each script, keeps two
  files per system and a test tree for code that is no longer the library's. The checks are what a reader can trust,
  so they belong in the script the reader sees.
- **Shared code is a gallery package, `docs/examples/shared`.** It mirrors today's layout without the word `systems`:
  `shared/general/<concept>.py` and `shared/<field>/<family>.py`, such as `shared/physics/quantum.py`. The gallery
  runner, the documentation build, and the nox sessions put `docs/examples` on `sys.path`, so a script imports
  `from shared.physics.quantum import QubitElement`. mkdocs-gallery skips the folder by its ignore pattern, and the
  page of a script links the source of each shared module it imports. Copying the shared code into every script that
  uses it was rejected: 139 common modules are used by several scripts each, and copies drift.
- **One shared check for every script.** `shared/checks.py` holds `check_system(system)`, the checks of
  `test_system_conforms`: the system builds, validates, compiles, simulates its default horizon, clones, logs to
  Rerun, and repeats with a seed when it is stochastic. Every script calls it on each system it defines before its own
  checks. The Jacobian check against finite differences joins it for systems with an ODE form.
- **Scripts may add observers of their own.** Every script keeps the default `RerunObserver`, and may define observers
  of its own beside it: a subclass of `BaseObserver` that computes or draws what the system is about, with a
  `BaseVisual` or a Rerun blueprint of its own, such as the `GeometryVisual`, `CayleyVisual`, and `BackboneVisual`
  that systems define today. An observer that one script uses lives in the script, one that several use lives in
  `docs/examples/shared`. `check_system` takes the observers of the script and runs them, so a custom observer is
  checked like the system it watches.
- **The `core` level goes, every other name stays.** `git mv src/skcomplex/core/* src/skcomplex/` and a rewrite of
  `skcomplex.core.` to `skcomplex.` across the sources, tests, documents, gallery, tooling, specs, and active changes.
  `skcomplex.core.systems` becomes `skcomplex.systems`, the name the ready-made package used, which is free once that
  package is gone. The root modules `base`, `types`, `extras`, `enums`, `errors`, and `_tags` sit in the root package
  beside the subpackages. The top-level `__init__` re-exports the names of `skcomplex.core.__init__` today, the tags,
  and keeps its docstring as the front page.
- **The constitution's body changes with it.** Two body rules assume a `core` subpackage: "The shared leaves ... MUST
  live in a `core` subpackage" and "The top level of a package MUST hold subpackages and its `__init__` only". They
  become "The shared leaves MUST live in the root modules of the package, which import no subpackage" and "The top
  level of a package MUST hold its subpackages, its shared-leaf modules, and its `__init__`". The placement rule's
  step 3 places a recipe in the gallery, and step 5 goes. The Project Profile loses its model library, its extension
  points of `skcomplex.systems.general`, and the field extras. A removal of principles is MAJOR, so the version is
  2.0.0.
- **The operator form stays whole in the library: its laws, its compiler, and its solvers.** The core keeps
  `OperatorCompiler`, `OperatorProblem`, and the `physics-quantum` extra, so it keeps what makes the form usable:
  `GeneratorLaw` and `DissipatorLaw` move to `skcomplex.core.components.laws`, and `OperatorSolver`, `UnitarySolver`,
  `LindbladSolver`, and `JumpTrajectoriesSolver` move to `skcomplex.core.engine.solvers`. `OperatorCompiler` adds
  generator and dissipator laws itself, which `QuantumCompiler` did, and the operator form runs with `LindbladSolver`
  by default. The two laws pass the test of a general mechanism: neither names a qubit, a spin, or a particle. A
  generator law adds a Hermitian operator to the generator of a linear evolution on any Hilbert space, and a
  dissipator law adds a jump operator and its rate, as `RateLaw` does for an ODE. The form serves quantum walks on
  graphs, spin dynamics in chemistry, exciton transfer in biology, and quantum models of decision. The qubits, the
  bosonic modes, the spin chains, `QuantumCompiler`, and the measures of entanglement are domain code and go to
  `shared.physics.quantum`. Moving the laws or the solvers out too was rejected: the library would compile a form
  that can express nothing, or that cannot run.
- **The translator writes self-contained modules.** A written module builds its stocks and constants as one element,
  and its flows as one `Interaction` labelled `flows` that returns a rate law per flow, labelled by the flow, whose
  mapping target `{source: -1, sink: +1}` the rate law already accepts. It needs `System`, `Interaction`, and the laws
  alone. The flow table stays a value of the written module, `FLOWS`. Every file now has this one shape: the special
  `StockFlowSystem` subclass for files of flows only goes, and with it the auxiliaries recorded at the root, so they are
  recorded under the element as for every other file.
- **Docstrings and tests build their own systems.** A docstring example builds the smallest system that shows its
  subject, such as logistic growth in four lines with `Element`, `Interaction`, and a rate law. Tests share small
  builders in their nearest `conftest.py`, one per kind of dynamics the tests need: logistic growth, Lotka-Volterra,
  an Ising lattice, an SIR jump process, a logistic map, an ideal gas, and an agent population. The builders return
  `System` instances, not classes, so no test keeps a ready-made system alive under another name. Building a system takes
  more room than importing one, so an example may hold ten lines instead of six, and its import lines do not count.
- **The removed extras become the `gallery` group.** Their libraries are what the gallery scripts need, and the
  `gallery` group is what the documentation build installs. The remaining extras keep their names.
- **The test groups.** `TEST_GROUPS` keeps `core` and `documents`. `catalog`, `catalog-runs`, and the `systems-<field>`
  groups go. The nightly workflow runs `tests` per group and the gallery in one job per field, through a session
  `gallery-run` parametrised by field that runs the scripts and their checks without building the site.
- **The active changes are rewritten in this change.** For each of the 26 changes that touches systems, a system it
  adds becomes a gallery script, a `model-library` delta becomes a `model-gallery` delta, and a module under
  `skcomplex.systems.general` or `<field>.common` becomes a module of `docs/examples/shared`. Every active change gets
  the new paths. Each is posted again to its issue.

## Risks / Trade-offs

- [A user of 0.12 loses `skcomplex.systems` and the `core` paths at once] → The changelog lists the moves, and the
  user guide's first page says where the systems went and how to copy one.
- [The gallery run becomes the only check of 726 systems and is long] → The nightly workflow runs it per field, and a
  change that edits a script runs that script locally through `python -m gallery_tools run --only <name>`.
- [A shared module breaks several scripts at once] → Each script runs on its own, and the per-field jobs show which.
- [The move touches nearly every file, and the active changes conflict with it] → The move lands in one commit per
  step, and the move of `core` up one level lands in a commit of renames alone, so a rebase sees a pure rename.
- [A docstring that built a system in one line now needs four] → Accepted. A docstring that cannot show its subject in
  a few lines points to the user guide page that does.

## Migration Plan

1. Rewrite the docstrings and tests of the core that use a system, so the core stands alone.
2. Move each system and its tests into its gallery script, field by field, and the shared code into
   `docs/examples/shared`.
3. Delete the ready-made `skcomplex.systems`, `tests/systems`, the catalogue, and the inventory, and update the
   tooling, the extras, and the workflows.
4. Move `core` up one level and rewrite the paths. This comes last because `skcomplex.core.systems` takes the name
   `skcomplex.systems`, which the ready-made package holds until step 3.
5. Rewrite the active changes and the documentation, and amend the constitution.

Rollback is a revert of the merge: nothing outside the repository depends on the new layout before a release.
