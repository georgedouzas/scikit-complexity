## Context

`SystemDynamicsTranslator` in `src/skcomplex/core/engine/translators/_system_dynamics.py` is a `BaseConfig[None, None]`.
Its `_prepare` checks the suffix and the existence of `path` and that `name` is an identifier, then reads the abstract
model of PySD into `system_`. Its `_apply` sorts the variables into the private record `_SystemVariables`, writes
expressions with `_ExpressionWriter`, writes the module with `_ModuleWriter`, collects every construct without a
counterpart into one list of problems, and raises one `ValidationError` that lists them. The written module imports
`FlowInteraction` and `StockFlowSystem` of `skcomplex.systems.general.dynamics` by name in its source, so the core never
imports the systems. `_ModuleWriter` holds helpers that read no PySD structure, `_write_return`, `_write_function`, and
`_write_import`, and `_system_dynamics.py` holds `RESERVED_NAMES`.

`ReactionInteraction` of `skcomplex.systems.general.reactions` takes a `target`, reactants, products, and modifiers by
the state names of the target, a `propensity` function of the namespace, `params` read as `s.<name>` and listed as
`<label>__<name>`, and the `mode` `'rate'`, `'jump'`, or `'langevin'`. `RateLaw`, `EventLaw` (a guard crossing zero in a
direction, with a reset), and `ConstraintLaw` (an equation on a target, whose target becomes an algebraic state) are the
laws the rest of an SBML file needs. The law utilities give `where`, `delayed`, and `step`.

A system that holds an element naming another compiler is compiled by that compiler. `PassCompiler._get_named_compiler`
and `Simulation._get_named_compiler` read `BaseElement._get_compiler`, and `PassCompiler` also checks
`OperatorCompiler._contains_operator` by type. `PassCompiler._get_nested_problem` gives every nested system compiled
this way a `Partition` of a `COUPLED` problem with the indices `states` and `parameters` of its own layout, and
`CoSimulationSolver._advance_partition` advances it on its own slice of the state vector. Such a partition reads no
state of another partition today. Solvers tagged `reads_inputs`, such as `MesaSolver`, receive `inputs_` from the
co-simulation, and observables and reductions read across partitions are held elements that the co-simulation writes at
every synchronisation point. `ExternalSolver` checks the form and every unsupported part of a problem in `_prepare` and
calls `_build`.

`load_extra` of `src/skcomplex/systems/biology/common/metabolism/_cobra_io.py` imports libSBML with `RTLD_DEEPBIND` on
Linux, since libSBML loaded after GAP binds to a library of GAP and its parser crashes. It goes through `import_extra`
of `skcomplex.systems`, which the core cannot import. `split-dependencies-into-extras`, on which this change depends,
adds the root module `skcomplex.core.extras` with `load_extra(module, extra, owner)`, which every layer can import,
keeps `skcomplex.systems.import_extra` as a wrapper of it, puts PySD in the extra `exchange`, and gives `Tags` the field
`extras`.

## Goals / Non-Goals

**Goals:**
- One translator shape for every file format: path and name checks, one report of every problem, `source_`, and
  `system_`.
- SBML files that the SBML Test Suite and BioModels use, of reactions, rules, events, compartments, and initial
  assignments, translated into modules that run within the tolerances of their reference results.
- FMUs that run alone or beside native partitions, with live tunable parameters, and frames and trajectories named as
  for any element.

**Non-Goals:**
- NetLogo and CellML import, and translation of Modelica source. A Modelica model is exported to an FMU by its tool.
- Export to SBML or FMI. It needs a writer of MathML and a C code generator, and the library has no user for it yet.
- FMUs for model exchange, scheduled execution, and FMI 1.0.
- SED-ML run settings, SBML units and their conversion, and the SBML packages `comp`, `fbc`, `distrib`, `arrays`,
  `multi`, `qual`, and `spatial`. The metabolic networks of `fbc` already load through `load_network` of the metabolism
  family.

## Decisions

- **A base of the translators.** `BaseTranslator(BaseConfig[None, None])` in `translators/_base.py` holds `path` and
  `name`, the checks of `_prepare` that both formats share, a private hook `_read` for the reading of a format, and the
  raising of one `ValidationError` from the list of problems. It is not re-exported. The helpers of `_ModuleWriter` that
  read no PySD structure, and `RESERVED_NAMES`, move to `BaseModuleWriter` in `translators/_module_writer.py`, from
  which the writer of each format derives. `_ModuleWriter` becomes `_SystemDynamicsWriter`. The system dynamics tests
  pass unchanged.
- **libSBML reads, the translator writes.** `SbmlTranslator` takes files ending in `.xml` or `.sbml`. Its `_read` loads
  libSBML through `import_libsbml`, reads the document, lists its errors of severity error or fatal as problems, and
  expands function definitions with the converter of libSBML. The library writes Sage source from the `ASTNode` tree of
  every formula in `_MathWriter`, beside `_ExpressionWriter`, since no library maps MathML to Sage and SymPy is banned.
  `piecewise` becomes `where`, the `time` symbol `t`, and `delay` becomes `delayed`. `rateOf`, the functions of
  `distrib`, and every operator without a Sage counterpart are problems.
- **Amounts are the states.** Every species is a state that holds its amount, and a formula that reads a species in
  concentration reads the amount divided by the size of its compartment. The kinetic law of SBML gives an amount per
  time, so it is the propensity of a `ReactionInteraction` whose species sit in different compartments, and the same
  reaction runs as a jump of the mode `'jump'` when the species count items. The module records the concentration of
  every species that SBML gives in concentration as the observable `<species>_concentration`. A species with
  `boundaryCondition` is a modifier of its reactions, and a constant species is a parameter.
- **One module shape.** The written module holds one element class of the species, of the compartments and parameters
  that rules change, and of the constants, one system class named after the model id or `name`, one function per kinetic
  law and per assignment rule, and one function that returns the observables. The system class takes every constant
  parameter, every constant compartment size, and every local parameter as `<reaction>_<parameter>`, with the values of
  the file as defaults, and the `mode` of the reactions. Start values are the defaults of the element, which
  `prepare(data)` overrides as for every system. An initial assignment is written in `_build_system` as an expression of
  the constructor arguments, so `set_params` of a parameter moves the start values it derives. SBML ids stay as they
  are, since they are identifiers already, and an id that clashes with the reserved names or with a keyword is a
  problem. SBML holds no run settings, so the module sets no horizon and `simulate` takes one.
- **Rules and events.** A rate rule is an `Interaction` with a `RateLaw` on its variable. An assignment rule is a
  function that the laws read and an observable under its id. An algebraic rule is a `ConstraintLaw` whose target is the
  variable that no reaction, rule, or constant fixes, and a file whose undetermined variables do not match its algebraic
  rules one to one is a problem. An event whose trigger is one relation becomes an `EventLaw` whose guard is the
  difference of the two sides, with the direction `1` for `>` and `>=` and `-1` for `<` and `<=`, and whose reset holds
  the event assignments. Delays and priorities of events, triggers of `and`, `or`, `not`, `==`, or `!=`, triggers with
  `initialValue` false, fast reactions, reactions without a kinetic law, variable stoichiometry, conversion factors, and
  required packages are problems.
- **The FMU is an element with a compiler of its own.** `FmuElement(Element)` takes `label`, `path`, `values`, the start
  values of its parameters and inputs by FMI name, `inputs`, a mapping from FMI input name to the dotted name of a state
  of the system, and `outputs`, the FMI names it records, or `None` for every output. Its `_prepare` reads the model
  description with fmpy and sets `variables_`. Its numeric outputs are its states, as floats, its parameters are its
  parameters, and string, binary, and clock variables stay out unless named, which raises. A name of FMI becomes a state
  name by replacing every character that no identifier holds with an underscore, and two names that become one raise.
  The element cannot name the compiler of the engine, since components import no engine, so the two lookups of a named
  compiler return `FmuCompiler` for a system that holds an `FmuElement`, by type, as `PassCompiler` already checks
  `OperatorCompiler._contains_operator`. `FmuCompiler` compiles the element to a `Problem` of the new form
  `FormKind.FMU`, `'functional mock-up unit'`, whose layout holds the outputs, and names `FmuSolver` as its solver, also
  its default solver in `DEFAULT_SOLVERS`.
- **The FMU runs in its own code.** `FmuSolver(ExternalSolver)` takes `step_size`, the communication step, or `None` for
  the step of the default experiment of the FMU or the frame. Its `_get_unsupported` lists an FMU without an interface
  for co-simulation, an FMI version other than 2.0 and 3.0, and the platform when the FMU holds no binary for it.
  `_build` instantiates the FMU with `FMU2Slave` or `FMU3Slave` of fmpy, sets the start values, initializes it, and
  reads the outputs into the initial state. `_advance` sets the inputs held over the step, calls `doStep` until the end,
  and reads the outputs. The time of the FMU is the time of the run plus the start time of its default experiment. A
  changed tunable parameter is set before the next step, and a changed fixed parameter raises `SolverError` naming it.
  `_release` terminates and frees the instance. Its tags name the form `FMU`, `stepwise`, and `reads_inputs`.
- **Exchange with partitions of their own compiler.** For a partition with its own layout, `CoSimulationSolver` gives a
  stepper that `reads_inputs` the values of the whole layout, so the FMU reads the states its `inputs` name. A law of
  another partition that reads a state of such a partition reads it through a held element, which `PassCompiler` adds as
  it adds held observables and which the co-simulation writes at every synchronisation point. Values change only at
  synchronisation points, so the error of the split is of the order of `sync_dt`, as for every co-simulation.
- **FMI 2.0 and 3.0 for co-simulation only.** Both standards are in use, and fmpy runs both with one interface. An FMU
  for co-simulation carries its own integrator, so the library only steps it. An FMU for model exchange needs a master
  that integrates its derivatives and iterates its events, which is a later change that lowers them to a rate law.
- **The parsers join the extra `exchange`.** libSBML and fmpy read file formats of other tools, the purpose of the
  `exchange` extra that holds PySD, so they join it instead of extras of their own, which the rule of dependency
  placement of the Project Profile forbids for the libraries of one change. One extra also gives one CI job and one row
  of the Install page for every format. The translator and the FMU code load fmpy with `load_extra('fmpy', 'exchange',
  owner)` and libSBML with `import_libsbml`, and `SbmlTranslator`, `FmuElement`, `FmuCompiler`, and `FmuSolver` name
  `exchange` in their tags, so their tests and doctests run in the job of the extra.
- **The workaround of libSBML is shared in the core.** `import_libsbml(owner, extra)` joins `load_extra` in
  `skcomplex.core.extras`. It loads libSBML with `RTLD_DEEPBIND` on Linux through `load_extra`, so it raises the same
  `MissingExtraError`. `load_extra` of the metabolism family calls `import_libsbml(owner, 'metabolism')`, since cobra
  brings libSBML there, and the translator calls it with `'exchange'`. No public name moves, so nothing breaks.
- **Libraries surveyed.** For SBML, libSBML reads, validates, and converts every level. `libroadrunner` 2.12.0, of
  2026-12-08, and `tellurium` simulate SBML in their own engine, so the model never becomes a system of the library.
  `sbmltoodepy` 1.0.4, of 2019-10-14, is stale and writes plain ODE code. For FMI, fmpy reads and runs FMI 1.0 to 3.0.
  `PyFMI` 2.5 on PyPI, of 2018-12-16, is stale there and needs Assimulo from conda-forge. `OMSimulator` brings
  OpenModelica. So libSBML and fmpy are the readers, and the library holds the adapters.
- **Test data.** The SBML tests use small files written for them, with analytic solutions, cases of the semantic SBML
  Test Suite chosen by their tags, with the expected results and tolerances of each case, and BIOMD0000000012, the
  repressilator of Elowitz and Leibler, compared with SciPy's `solve_ivp` of its six equations written in the test. The
  FMI tests use the Reference FMUs 0.0.42: `Dahlquist` of FMI 2.0 and 3.0, whose forward Euler step of 0.1 gives `(1 -
  0.1 k)^n` exactly, and `Feedthrough` of FMI 3.0, whose outputs equal its inputs and which has a fixed and a tunable
  parameter. They hold binaries for Linux on x86_64 and aarch64 and for macOS on aarch64, every supported platform, so
  they are committed in `tests/fixtures/fmi` and need no network.
- **Placement.** The translator is step 2, a translator of the engine, as the system dynamics translator. `FmuElement`
  is step 1, a structural element of the core whose values a unit of other code advances, named by the engineering
  standard it follows. `FmuCompiler` and `FmuSolver` are step 2, a compiler and a solver the engine keys by type.
  Domains: pharmacology, cell biology, epidemiology, and ecology for SBML, and mechanical, electrical, thermal, and
  automotive engineering for FMI.

## Risks / Trade-offs

- [An FMU runs native code in the process] → The user guide states once that an FMU is code and should come from a
  trusted source. The library loads an FMU only when a user gives its path.
- [Held exchange through a new path of the compiler] → The scenarios check that a native law follows the output of the
  FMU held over every interval, under both schemes, and the existing co-simulation tests guard the native partitions.
- [Amounts as states differ from the variables of other SBML tools] → The concentration observables carry the values
  SBML users expect, and the guide names both.
- [Initial assignments of non-constant values] → An initial assignment that reads a rule or a reaction result is a
  problem, since `_build_system` evaluates only constants.

## Migration Plan

Nothing changes for existing users. The change lands after `split-dependencies-into-extras`. Users who read SBML files
or run FMUs install `scikit-complexity[exchange]`, or `scikit-complexity[all]`.

## Open Questions

- The gallery examples. The SBML example translates the MAPK cascade of Kholodenko (BIOMD0000000010) and plots its
  oscillation. The FMI example couples the Reference FMU `VanDerPol` with a native filter and compares it with the
  native oscillator. Either may change to a model that renders better in Rerun.
