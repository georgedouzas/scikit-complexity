## 1. The exchange extra

- [ ] 1.1 Once `split-dependencies-into-extras` is applied, add `import_libsbml(owner, extra)` to
  `src/skcomplex/core/extras.py`, which loads libSBML through `load_extra` under `RTLD_DEEPBIND` on Linux, and verify
  with tests in `tests/core/test_extras.py` that a missing libSBML raises `MissingExtraError` with the owner, the extra,
  and the install command, and that libSBML loads after a GAP computation on Linux
- [ ] 1.2 Make `load_extra` of `src/skcomplex/systems/biology/common/metabolism/_cobra_io.py` call
  `import_libsbml(owner, 'metabolism')`, and verify `tests/systems/biology/common/metabolism` passes after a Sage
  computation on Linux
- [ ] 1.3 Add `python-libsbml>=5.22.0` and `fmpy>=0.3.32` to the `exchange` extra of `pyproject.toml` and their modules
  `libsbml` and `fmpy` to `exchange` in the table of `skcomplex.core.extras`, list them under `exchange` in the
  Optional extras of the Project Profile of `openspec/constitution.md`, and verify the metadata test of the extras
  table, `nox -s checks -- dependencies` with `deptry`, and `nox -s "extras(extra='exchange')"` pass

## 2. Shared translator base

- [ ] 2.1 Add `BaseTranslator` in `src/skcomplex/core/engine/translators/_base.py` with the checks of `path` and `name`,
  the hook `_read`, and the one error of all problems, and derive `SystemDynamicsTranslator` from it, and verify
  `tests/core/engine/translators/test_system_dynamics.py` passes unchanged
- [ ] 2.2 Move the helpers of `_ModuleWriter` that read no PySD structure and `RESERVED_NAMES` to `BaseModuleWriter`,
  rename `_ModuleWriter` to `_SystemDynamicsWriter`, and verify `tests/core/engine/translators/test_module_writer.py`
  passes

## 3. SBML translator

- [ ] 3.1 Add the fixtures in `tests/fixtures/sbml`: the small files of the scenarios, the chosen cases of the semantic
  SBML Test Suite with their results, settings, and licence notice, and BIOMD0000000012 with its CC0 notice, and the
  fixtures `sbml_folder` and `translate_sbml` in `tests/core/engine/translators/conftest.py`, and verify every file
  reads without errors in libSBML
- [ ] 3.2 Add `SbmlTranslator` in `src/skcomplex/core/engine/translators/_sbml.py` with `_read`, which loads libSBML
  through `import_libsbml(owner, 'exchange')`, lists the errors of the document, and expands function definitions,
  with tags that name `exchange`, export it from the package, and verify the invalid file, unknown path, missing extra,
  and one extra for every file format scenarios with tests marked `exchange`
- [ ] 3.3 Add `_MathWriter`, which writes the `ASTNode` tree of a formula as Sage source with `where`, `delayed`, and
  `t`, and collects what it cannot write, and verify with tests a formula of every supported operator and the problem of
  `rateOf`
- [ ] 3.4 Add the private record of the sorted variables of a model and `_SbmlWriter`, which writes the element class,
  the system class, the reactions as `ReactionInteraction`s, and the observables, and verify the decay, `set_params`,
  local parameter, reserved id, transport, boundary species, Michaelis and Menten, and jump scenarios with tests
- [ ] 3.5 Add rate rules, assignment rules, algebraic rules, initial assignments, and events, and verify their scenarios
  with tests
- [ ] 3.6 Add the report of every untranslatable construct, and verify the scenarios of events, reactions and formulas,
  rules, and packages without a counterpart with tests
- [ ] 3.7 Verify the cases of the test suite and the repressilator with tests against their references
- [ ] 3.8 Write the docstring of `SbmlTranslator` with a doctest that translates a decay written to a temporary file,
  and verify the doctest runs
- [ ] 3.9 Add the SBML section of the new page
  `docs/overview/user_guide/build_a_custom_system/systems_from_other_tools.md`, with the shape of a translated module,
  amounts and concentrations, and the constructs that do not translate, add the page to the navigation of
  `properdocs.yml`, list the translator under `translators` in `extend_the_library.md`, and verify the page builds and
  its Python blocks run
- [ ] 3.10 Add the gallery example `docs/examples/biology/systems_biology/plot_translated_mapk_cascade.py`, which
  translates BIOMD0000000010 from `docs/assets/sbml` and plots the oscillation of the doubly phosphorylated MAPK, and
  verify the gallery check passes

## 4. FMU co-simulation

- [ ] 4.1 Add the Reference FMUs `Dahlquist` of FMI 2.0 and 3.0 and `Feedthrough` of FMI 3.0, of release 0.0.42, with
  their licence to `tests/fixtures/fmi`, and the fixture `fmi_folder` in the nearest `conftest.py`, and verify fmpy
  reads each model description
- [ ] 4.2 Add `FormKind.FMU` with the value `'functional mock-up unit'`, and verify the enum tests pass
- [ ] 4.3 Add `FmuElement` in `src/skcomplex/core/components/elements/_fmu.py` with `path`, `values`, `inputs`, and
  `outputs`, whose `_prepare` reads the model description through `load_extra('fmpy', 'exchange', 'FmuElement')` and
  sets `variables_`, and whose tags name `exchange`, export it, and verify the variables, colliding names, string
  output, and missing extra scenarios with tests marked `exchange`
- [ ] 4.4 Add `FmuCompiler` in `src/skcomplex/core/engine/compile/_fmu_compiler.py`, which compiles the element to a
  `Problem` of the form `FMU`, and return it from `PassCompiler._get_named_compiler` and
  `Simulation._get_named_compiler` for a system that holds an `FmuElement`, and verify with a test that a system of one
  element compiles to that form
- [ ] 4.5 Add `FmuSolver(ExternalSolver)` in `src/skcomplex/core/engine/solvers/_fmu.py` with `step_size`, its tags
  with the extra `exchange`,
  `_get_unsupported`, `_build`, `_advance`, and `_release`, as the default solver of the form, and verify the Dahlquist,
  fmpy, `set_params`, model exchange, and missing binary scenarios with tests
- [ ] 4.6 Apply tunable parameters before the next step and raise `SolverError` for a changed fixed parameter, and
  verify both scenarios with tests
- [ ] 4.7 Give steppers of partitions with their own layout the values of the whole layout in `CoSimulationSolver`, and
  add held elements for states of such partitions that laws of other partitions read in `PassCompiler`, and verify the
  feedthrough, native law, unknown state, and held output scenarios and both schemes with tests in
  `tests/core/engine/solvers/test_cosimulation.py`
- [ ] 4.8 Write the docstrings of `FmuElement`, `FmuCompiler`, and `FmuSolver` with doctests on a committed FMU, and
  verify the doctests run
- [ ] 4.9 Add the FMI section of `systems_from_other_tools.md`, with FMI versions, the mapping of variables, inputs and
  outputs in a co-simulation, the export of Modelica models to FMUs, and that an FMU is code to take from a trusted
  source, and list the solver in the solver guide, and verify the page builds and its Python blocks run
- [ ] 4.10 Add the gallery example `docs/examples/engineering/circuits/plot_van_der_pol_unit.py`, which couples the
  Reference FMU `VanDerPol` from `docs/assets/fmi` with a native filter and compares it with the native oscillator, and
  verify the gallery check passes
- [ ] 4.11 Add the rows of `SbmlTranslator`, `FmuElement`, and `FmuSolver` to the `exchange` row of the table of
  `docs/overview/user_guide/install.md`, commit the translator and the FMU support as `feat` commits, and verify the
  strict docs build and that `nox -s changelog` lists them

## 5. Verification

- [ ] 5.1 Run `nox -s formatting`, `nox -s checks`, the strict docs build, and the tests of the touched modules with the
  `exchange` extra installed and without it, and fix every finding
