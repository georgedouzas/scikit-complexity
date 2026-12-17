## Why

Most published kinetic models live in SBML files, such as the curated models of BioModels, and most engineering models
of plants, engines, and buildings leave their tools as Functional Mock-up Units (FMUs) of the FMI standard. The library
reads system dynamics files of Vensim and XMILE, but no other format, so a user who wants to analyse or couple such a
model writes it again by hand. Two importers close the gap: an SBML file becomes a system module like a translated
Vensim file, and an FMU becomes a partner of a co-simulation that runs its own compiled code.

## What Changes

- New translator `SbmlTranslator(path)` in `skcomplex.core.engine.translators`, beside `SystemDynamicsTranslator`. It
  reads an SBML file of Level 2 or 3 with libSBML and writes the source of a system module that uses only public names
  of the library. Species, compartments, and parameters become the states and parameters of one element, reactions
  become `ReactionInteraction`s whose propensity is the kinetic law, rate rules become `RateLaw`s, assignment rules
  become functions and observables, algebraic rules become `ConstraintLaw`s, and events become `EventLaw`s. Every
  construct without a counterpart is reported in one error.
- New element `FmuElement(label, path=...)` in `skcomplex.core.components.elements`, a compiler `FmuCompiler`, and a
  solver `FmuSolver(ExternalSolver)`. An FMU for co-simulation of FMI 2.0 or 3.0 runs as a system of its own or as one
  partition of `CoSimulationSolver`. Its outputs are the states of the element, its parameters are parameters of the
  element, and its inputs read states of other partitions by dotted name. A Modelica model enters by exporting it to
  such an FMU.
- `CoSimulationSolver` exchanges values with partitions that a compiler of their own builds, so a partition reads the
  states of the others through its inputs, and laws of other partitions read its states, both held from the last
  synchronisation point.
- The parsers join the `exchange` extra of `split-dependencies-into-extras`, beside PySD: `python-libsbml` 5.22.0, of
  2026-12-02, and `fmpy` 0.3.32, of 2026-09-09. The translator and the FMU code load them through `load_extra` of
  `skcomplex.core.extras` and raise `MissingExtraError` naming `exchange` without them.
- `skcomplex.core.extras` gains `import_libsbml(owner, extra)`, which holds the loading of libSBML beside GAP that
  `skcomplex.systems.biology.common.metabolism` already needs on Linux, so the metabolism family and the translator
  share it.

## Capabilities

### New Capabilities

- `sbml-import`: translation of SBML kinetic models into system modules built on the core and the general reactions,
  with every untranslatable construct reported together.
- `fmu-cosimulation`: FMUs for co-simulation of FMI 2.0 and 3.0 run as elements of a system, alone or as partitions of a
  co-simulation, with their outputs as states, their parameters as parameters, and their inputs bound to states.

### Modified Capabilities

- `co-simulation`: partitions that a compiler of their own builds exchange values with the other partitions.

## Impact

- Depends on `split-dependencies-into-extras`, which defines the `exchange` extra, the root module
  `skcomplex.core.extras` with `load_extra`, and the field `extras` of the tags. Its tasks land first.
- Code: new modules `src/skcomplex/core/engine/translators/_sbml.py` with its reader and writers,
  `src/skcomplex/core/components/elements/_fmu.py`, `src/skcomplex/core/engine/compile/_fmu_compiler.py`, and
  `src/skcomplex/core/engine/solvers/_fmu.py`. The shared parts of `_system_dynamics.py` and `_module_writer.py` move to
  bases in `translators`. `_cosimulation.py` and `_pass_compiler.py` gain the exchange with partitions of their own
  compiler. `FormKind` gains `FMU`. `src/skcomplex/core/extras.py` gains `import_libsbml`, and `load_extra` of
  `src/skcomplex/systems/biology/common/metabolism/_cobra_io.py` calls it.
- Dependencies: `python-libsbml` and `fmpy` join the `exchange` extra in `pyproject.toml` and its modules in the table
  of `skcomplex.core.extras`, so `all` brings them and the CI job of `exchange` tests them. `python-libsbml` is under
  the LGPL and ships compiled wheels for every supported platform. `fmpy` is under the BSD 2-clause licence and is pure
  Python. The Project Profile lists them under the `exchange` extra, with no change of its rules.
- Test data: small SBML files written for the tests, a few cases of the SBML Test Suite under its LGPL 2.1 notice, one
  curated BioModels file under CC0, and three Reference FMUs of the Modelica Association under the BSD 2-clause licence,
  each with its licence file.
- Docs: a new user guide page, Systems from other tools, two gallery examples, the rows of the translator and the FMU
  classes in the table of the Install page, and the changelog.
- Not breaking. No public name moves, and `skcomplex.systems.import_extra` stays.
