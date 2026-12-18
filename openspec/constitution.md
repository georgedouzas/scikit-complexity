# scikit-complexity Constitution

This file is seeded from a template. Refine it as the project develops. Run `openspec init` to add the OpenSpec
workflow alongside it, and `openspec/config.yaml` names this file as binding.

- A typed Python library MUST follow the engineering principles and code conventions stated here.
- The body MUST stay repo-agnostic, so it can be reused across projects.
- A repository that adopts the constitution MUST instantiate it in a single Project Profile at the end, naming the
  concrete framework contract, toolchain, dependencies, and delivery surfaces.
- A project MUST extend the constitution by growing its Project Profile, and MUST amend the body only where a new rule
  is genuinely general.
- Every rule MUST be stated with MUST or MUST NOT, and every rule binds equally.

## Engineering

This section states the principles the code obeys, the style it and its documentation are written in, the conventions
it follows, the tools it is built with, and the gate it passes before merge. Every rule here is binding, not advisory.
The conventions are generic Python and hold in any project. The automated gate checks the mechanical parts, and the
conventions are the taste it cannot check.

### Contracts & Types

- Public objects MUST conform to the contract of the framework they plug into, and MUST NOT invent a parallel
  convention that silently breaks downstream code. The concrete contract a project conforms to MUST be named in its
  Project Profile.
- Class initialization parameters MUST be stored unmodified under their own names, and state the object learns at
  runtime MUST be exposed only through the framework's convention for derived state.
- Behavior MUST be configured through explicit parameters, and MUST NOT depend on hidden global or ambient state, so
  an object is deterministic and testable in isolation.
- All code, public and internal, MUST carry complete type annotations, and MUST pass the static type checker with no
  new ignored errors.
- A name MUST be typed correctly rather than silenced, and a `# type: ignore` MUST be a last resort governed by the
  suppression rules in Documentation.
- Data that crosses a public boundary MUST be validated against an explicit, declared schema, and data-shape
  assumptions MUST NOT be enforced by ad-hoc runtime checks scattered through the code.

### Design

- The package MUST stay a library, and an application concern such as an interactive loop, a long-lived session, a
  choice of model or policy, or a credential MUST stay with the caller.
- A capability that needs a credential or performs a real-world side effect MUST live behind an optional extra, and
  MUST NOT ship in the default install.
- Where a project exposes several delivery surfaces, the surfaces MUST expose the same underlying capabilities, none
  MUST hold logic the others cannot reach, and a parity test MUST assert this.
- Functions MUST be small and do one thing, and a function that needs a paragraph of docstring body to explain its
  branches MUST be two functions.
- A function MUST return early with guard clauses, deep nesting MUST be avoided, and a helper MUST be extracted
  before the third level of indentation.
- An error message MUST be built in a variable and then raised, and it MUST tell the reader what to do, the variable
  that was missing, or the value that did not match.
- A specific named exception MUST be raised, and a bare `Exception` or `ValueError` MUST NOT stand where a named one
  carries meaning. Every named exception MUST be defined in one errors module of the shared-leaves package and
  re-exported from that package alone.
- An exception MUST NOT be caught and swallowed, and MUST be caught narrowly or left to propagate.
- A fact, a definition, or a derivation MUST live in exactly one place, and the same thing expressed twice MUST be
  collapsed to one. What can be derived from what is already kept MUST NOT be stored.
- A capability the codebase already has MUST be reused rather than reimplemented or copied into another module.
- A capability that a popular, mature, or performant library already provides MUST be taken from that library as a
  dependency rather than implemented in the codebase, and the codebase MUST hold only the adapter that lowers its own
  abstractions to the library. A capability MUST NOT be implemented in house unless no such library fits, and the
  change that adds it MUST record the libraries it surveyed and why each was rejected.
- A class MUST define every method its children share on their common parent, as a public method written once that
  calls a private hook the children override, and the parent MUST give a trivial hook where a child has nothing to do.
- A constructor MUST only store each argument unmodified under its own name. Every other attribute MUST end in an
  underscore and MUST be set by a named method, and checks MUST run in a named method, not at construction.
- A class MUST NOT define magic methods other than `__init__`, except the arithmetic operators of a type the user writes
  as mathematics. A collection MUST be read through named methods and properties, a callable object MUST expose a
  named method, and a value MUST be a frozen dataclass compared by its fields.
- A constant that two modules define the same way MUST be treated as one fact and lifted to the shared leaves. Two
  constants that share a value but not a meaning MUST stay apart, and the same holds for behavior, so only the
  fragment that is identical at every call site MUST be collapsed.

### Modules & Surface

- A module MUST read top to bottom in one order: a one-line imperative module docstring, the licence header, the
  imports grouped standard library, third party, first party, the module constants and type aliases, and then the
  functions. The linter sorts the imports, so they MUST NOT be sorted by hand.
- A module MUST add `from __future__ import annotations` only where a forward reference needs it, and MUST NOT guard
  an import with `if TYPE_CHECKING:`, which papers over a cycle the way an import inside a function body does. The
  cycle MUST be fixed instead.
- Functions MUST come in dependency order, so a name is defined before it is used, the small helpers first and the
  function the module exists for last.
- A module MUST order its definitions by kind first and privacy second, the private functions, the public functions,
  the private classes, then the public classes, and a class MUST order its private methods before its public ones.
  Where that order and dependency order disagree, dependency order MUST win.
- A module constant MUST be `UPPER_CASE`, MUST live in the constants block near the top of the module, and MUST NOT
  carry a leading underscore, whatever its reach.
- Every Python file of the sources, the tests, and the documentation MUST read in one order: the docstring, the
  licence header, the imports, the constants block, the type aliases, the other module statements, and then the
  definitions. A statement that must run before an import belongs to the imports. The constants block MUST hold one
  constant per statement with no blank line, comment, or string between two constants or inside a value, and no
  comment right above it. What an attribute docstring of a constant would say MUST go into the docstring of the
  module or of the definition that reads the constant. A constant annotation MUST NOT name a type alias of its own
  module.
- A module value built by calling a class or a function of its own module is a derived value. It MUST keep an
  `UPPER_CASE` name and MUST sit in one block, with no gap, right after the last definition it reads. A plain
  function that only a derived value reads MAY stay a private module function beside it.
- A symbolic function the library defines MUST be a private `BuiltinFunction` subclass named `_<Name>Function`, whose
  hooks are the methods Sage reads, such as `_eval_`, `_evalf_`, `_print_`, and `_derivative_`. Functions that share
  their hooks MUST share one subclass that takes the name, built once per name. Sage's `function` factory MUST only
  declare an unknown function by its name inside a function.
- A function that a class reads MUST be a method of that class. When several classes of a module read it, their
  closest common base in the module MUST own it, or else the first reading class, which the others call by its name.
  When classes of other modules read it, the class its module exists for MUST own it, or the package `_utils` module
  when no class serves its concept or an owner would close an import cycle. A method MUST be an instance method when
  it reads the instance, a static method when it reads no state, and a class method only when it needs the class.
- Three kinds of module functions MUST stay functions: the kernels that Numba compiles, which sit after the type
  aliases and before the classes, the helpers that only public functions or derived values read, and the small
  general helpers of a `_utils` module. A public function of a private module MUST be re-exported by its package,
  live in a `_utils` module, or be compiled.
- A base class MUST NOT carry a leading underscore, and MUST be kept out of the surface by not being re-exported,
  never by its name. A base a client is expected to subclass MUST be re-exported.
- Inheritance MUST mean *is* and membership *has*: a class MUST derive only from a class it is, and MUST hold what it
  merely has. A class MUST be named after what it is, so its name ends with the concept of the base it derives from,
  such as `RateLaw` of `BaseLaw`, and no base MUST derive from another base, except that the bases of the components of a
  domain model MAY derive from one base of components that defines what every component does. A value MUST be a plain
  frozen class named for what it is, with no base but the base of values of its kind, and no class MUST carry a suffix,
  such as `Spec`, that names no concept of its own.
- One module MUST be one concern, a file that grows two MUST be split, and small general helpers MUST share a
  `_utils` module. A base package MUST import no other package of the project, and its modules MUST import one
  another downward.
- The top level of a package MUST hold subpackages and its `__init__` only. The shared leaves, the type vocabulary,
  the shared constants, and the shared building primitives, MUST live in a `core` subpackage, and every import MUST
  run downward, from `core` to domain packages to surfaces, so no cycle can form.
- The only lazy import MUST defer an optional dependency, and MUST go through `importlib`, as
  `skcomplex.core.extras.load_extra` does, so it needs no suppression.
- Implementation modules, classes, and helpers MUST be private, named `_name`.
- The package `__init__` MUST re-export the public surface with an explicit `__all__`, MUST carry only its docstring
  and those re-exports, and MUST be the only place a public name leaves a private module. A name MUST be re-exported
  once, where it lives, and a parent package MUST NOT re-export a subpackage's surface a second time.
- A public name used outside the module that defines it MUST be imported from the surface that re-exports it, and a
  module MUST NOT import another package's private name. A package and its subpackages are one package for this rule.
- A name its own package never re-exports MUST be private, a package MUST re-export only names something outside it
  uses, and a name nothing uses at all MUST be removed. The tests and the documentation are client code, so a name
  either of them reaches MUST stay re-exported.
- A surface package, one that exists to serve a runner rather than an importer, MUST re-export its entry point alone.
  The Project Profile names which packages these are.

### Placement

Every component and law MUST be placed by one ordered test, the placement rule, which `openspec/scripts/check_conventions.py` checks mechanically.

1. A structural base, such as a `Base` class, `Element`, `Interaction`, `System`, a space, or a neighbourhood, goes to
   the core.
2. A law kind, an operator generated from one function, such as `laplacian` or `relax`, and numerics the engine handles
   by type, through a compile pass, a kernel, a solver, a backend lowering, or an analysis, go to the core. They are
   named by their mathematics and must be cross-domain in principle. The engine keys only on the seven law kinds and
   never names a class of `skcomplex.systems`.
3. Everything else is a recipe, written with core components and laws, and a law of one field is first written as a
   recipe of the seven law kinds and the core operators. Its users place it. Several fields:
   `skcomplex.systems.general.<concept>`. One field with several systems: `systems/<field>/common/<family>`. One
   system: that system's module. A field with its own term names it, and `general` uses neutral names.
4. A recipe that needs something the core cannot express reveals a missing core primitive, which enters by step 2.
   Numerics that serve one field alone, such as the Lindblad equation or rewriting, come as a solver or a compiler
   built on the public engine bases, in the package of that field, and its elements name it.
5. The core never imports `skcomplex.systems`.

Analyses follow the rule by their users too. An analysis that measures what systems of several fields share goes to
`skcomplex.core.analysis`, and an analysis of one field goes to `systems/<field>/common/<family>`.

### Style & Naming

- Every document, docstring, and example MUST follow one style, written for a reader who wants to understand, not to
  be impressed.
- Sentences MUST be of a natural length, in the normal order, subject then verb then object. Word order MUST NOT be
  inverted for effect, and the passive voice MUST NOT be used unless the doer is unknown or does not matter.
- Words MUST be plain, and an idiom, a metaphor, or a literary flourish MUST NOT appear.
- A real risk MUST be stated once, in the right place, plainly, with no hedging and no repeated warning.
- A document MUST carry headings and subsections so a reader can scan it, and a section that is a set of rules MUST
  be written as a bullet list with one rule per bullet.
- A line MUST be at most 120 characters, and a sentence MUST NOT use a semicolon or a dash as punctuation.
- A function name MUST begin with a verb and name what the function actually does or returns. The verb MUST be
  honest, so a function that loads or resolves an object is `load_` or `resolve_`, not `build_`, and an empty verb
  such as `process`, `handle`, or `manage` with no object MUST NOT be used.
- A name an outside contract fixes MUST keep the spelling that contract fixes, and the verb-first rule MUST NOT
  reach it.
- A method MUST be an action and begin with a verb, and a property MUST name a value as a noun phrase. A method that
  returns a value it names MUST begin with `get_`, and one that acts in another word MUST take that verb, such as
  `build_`, `count_`, or `draw_`. The verbs MUST come from the vocabulary of the source tests, and a new verb MUST
  join it with the code that first uses it. Magic methods, the hooks a library calls by a fixed name such as
  `_eval_`, properties, and the names a base class of another library defines are exempt.
- State an instance derives at runtime MUST carry the framework's derived-state marker, in this ecosystem a trailing
  underscore. A public instance name MUST be a constructor parameter stored unmodified under its own name, or a
  derivation carrying the marker, and anything else an instance exposes MUST be private. A class-level constant that
  declares what a class is MUST be a `ClassVar`.
- A module MUST be named for the concern it owns, with a descriptive noun, and MUST NOT be named for the data it
  consumes or the surface that happens to call it. Names MUST come from the domain, used consistently, and MUST NOT
  collide with a dependency's concept.
- A constant MUST be named for what it holds, not for a role it happens to play, and every constant name MUST be
  read again and checked that it still describes its value.

### Documentation

- A user-facing behavioral change MUST update the affected documentation, and MUST add or amend a changelog entry
  where it changes public behavior.
- Every code example in the documentation and the docstrings MUST run, and the build MUST prove it. An example MUST
  NOT be a fragment, pseudo-code, or a demo that cannot run, and MUST exercise the thing it documents.
- Every module, class, and function, public or private, MUST carry a docstring. The summary line MUST be one line,
  imperative, saying what the thing does, and MUST NOT be meta narration such as `Implements the ...` or
  `This function ...`.
- A public function and a public class MUST carry an `Args` block documenting every parameter, a `Returns` block,
  and a `Raises` block naming every exception raised, omitting a block that would stand empty. A private function
  and a private class MUST carry the one-line summary alone.
- An abstract method MUST carry the complete docstring, and a method that overrides it MUST repeat it, changing only
  the summary line where the implementation is worth a word of its own.
- A command or a tool in a surface package MUST carry the one-line summary alone, since the runner shows that line
  and documents the parameters itself.
- A constructor parameter or a dataclass field MUST be documented under `Args`, and an `Attributes` block MUST hold
  learned state only.
- A docstring MUST describe what the thing is and what it holds, plainly. It MUST NOT state its virtues, give the
  rationale for its shape, say what downstream code builds from it, describe what the code does not do, or restate a
  self-evident name, and each point MUST be its own sentence.
- Public API MUST carry a runnable example checked by the doctest run, and a network-touching class MUST NOT. The
  top-level package `__init__` is the one exception to brevity, carrying a tagline and a short overview as the
  library's front page.
- Source MUST carry almost no comments, since the names say what and the docstring says why. An inline comment that
  explains the next line MUST be removed by fixing the line or its names. The only comments in source MUST be the
  licence header and, rarely, a suppression.
- A suppression, a `# noqa` or a `# type: ignore`, MUST be a last resort for a genuine one-off, and MUST carry the
  rule code and the reason. A suppression that recurs across the repository MUST be configured once in the project
  configuration as a scoped ignore instead of repeated inline.

### Tests & Gates

- Every behavioral change MUST ship with tests, a bug fix MUST include a regression test that fails before the fix,
  and new logic MUST NOT reduce the coverage of the module it touches.
- The suite MUST run with branch coverage, randomized ordering, and executable docstrings, so every code example in
  a docstring MUST be correct and runnable.
- The test tree MUST mirror the source tree, a test MUST be named `test_<function>_<behavior>`, and its docstring
  MUST be a single line.
- A test MUST use the public API the way a user does, and MUST NOT import a private name from a private module.
  Where it needs an internal, the internal wants to be public.
- A test MUST NOT reach the network, and MUST use a recorded payload, a fake, or a locally served page instead.
  Fixtures MUST be typed, small, and live in the nearest `conftest.py`.
- Code MUST pass the full automated gate before merge, covering formatting, linting, static type checking, docstring
  coverage, a security scan, and a dependency audit.
- The gate MUST run locally through pre-commit and again in CI, a red run MUST block merge, and failures MUST be
  fixed at the source.
- Work MUST happen on feature branches, and the release branch MUST stay green.
- Before opening a PR, a contributor MUST run the full gate in order, formatting, then checks, then the
  documentation build, then tests, and MUST resolve all findings. The documentation build MUST NOT be skipped, since
  it is what runs the examples.
- A release MUST follow semantic versioning, and MUST update the changelog before tagging.

### Toolchain & Credentials

- The project MUST declare its supported language versions, and MUST remain compatible across all of them.
- A new runtime dependency MUST be justified and declared in the project manifest, and MUST NOT be vendored ad hoc.
- A runtime dependency MUST have a release on the package index within the last 24 months, or the Project Profile MUST
  record why it may stay and when the exception is next reviewed. A proposal for a new one MUST state its last release
  date, and the limit MUST be checked before each release.
- The build MUST use a `src`-based layout with SCM-derived versioning, and generated version metadata MUST NOT be
  hand-edited.
- Canonical task-runner sessions for tests, checks, formatting, docs, and release MUST be the entry points the gate
  runs through.
- The style constants, the line length, the docstring convention, and the formatter options, MUST be set once in the
  project configuration, and MUST NOT be overridden by hand. The concrete versions, tools, and dependency list MUST
  live in the Project Profile.
- A credential MUST be named, and MUST NOT be passed. A function, command flag, or tool argument MUST take the name
  of the variable holding the secret, and MUST read it where it is used.
- A secret MUST NOT become an argument value, a log line, or a pickle.

## Governance

- This constitution supersedes ad-hoc conventions and prior undocumented practice, and applies to all code,
  documentation, and tooling changes in the repository that adopts it.
- An amendment MUST be proposed through a PR that edits this file, states the rationale, and updates the version. An
  amendment that adds or removes a principle or governance rule MUST carry the maintainer's approval.
- The constitution MUST carry its own semantic version. MAJOR MUST mark a backward-incompatible removal or
  redefinition of a principle or a structural rewrite, MINOR a new principle or materially expanded guidance, and
  PATCH a clarification or a non-semantic wording fix.
- Every PR and code review MUST verify adherence to this constitution, not just correctness. Every PR MUST state
  which principles it touches and MUST confirm the gates pass.
- A deviation MUST be justified in the PR, and an unjustified violation MUST block merge.
- Contributor-facing operational guidance MUST live alongside the code, in a `CONTRIBUTING.md` and developer docs,
  and MUST stay consistent with this constitution.
## Project Profile: scikit-complexity

This section instantiates the body above for this repository. It is the repo-specific part, and it is a starting point
to fill in as the project takes shape.

- Ecosystem contract: the scikit-learn estimator contract. Every configurable base derives from `BaseConfig` in
  `skcomplex.core.base`, a child of `sklearn.base.BaseEstimator`, and speaks two verbs: `prepare(context)` validates the
  stored arguments and derives every attribute ending in an underscore, and `apply(inputs, final=False)`
  performs the family's one action and, when `final` is true, releases what `prepare` acquired. Every verb returns the
  object, and a run keeps what it produces in attributes ending in an underscore, one name per family, such as
  `laws_` for interactions, `problem_` for compilers, `state_` for solvers,
  and `values_` for kernels. The verbs call the private hooks `_check`, `_prepare`, and `_apply`, which `BaseConfig`
  declares abstract and every class MUST implement, returning `None`; `_release` is optional and does nothing by
  default. No family MUST add a verb of its own. Domains, problems, terms, laws, law operands, which stand in a field
  of a law where a symbol or an expression goes, such as `Call`, and the values with behaviour of their own, such as
  a matrix group, are values: plain frozen dataclasses named for what they are, such as `RoleBinding`,
  `MatrixGroup`, and `Problem`, which derive from no base, or only from a base of values of their kind, such as
  `BaseLaw` or `BaseProblem`, itself a frozen dataclass with no base. The library MUST have no spec: no `BaseSpec`,
  and no class or type alias whose name ends in `Spec`, as scikit-learn has estimators, plain values, and a few plainly
  named helpers such as `Tags` and `Interval`, never specs. The owner that reads a value MUST check it, calling the
  private method `_check` of the value when the value has one, from its own validation hook.
  Any other value a user passes MUST NOT be a class of its own, in the way of scikit-learn. A variant MUST be a string
  option of its owner, named after what it chooses, such as `rule='stable'`, with the settings of the variant in a
  dict named after the option, such as `rule_params`, as scikit-learn pairs `metric` with `metric_params`. A group of values MUST be plain keywords of its owner, or a list of tuples or a dict
  keyed by name when the owner takes many, as `ColumnTransformer` takes its transformers. The owner MUST check them in
  `_check` when it is prepared, with an error that names the owner and the parameter. A function the user passes MUST
  receive plain arguments, not a record, and a value a public function or method returns to users MUST be a frozen
  dataclass named with the suffix `Result` whose docstring lists its fields.
  A record that only the library builds and reads is a private frozen dataclass with no base and no
  `_check`, defined in the module that builds or reads it, and a record of three fields or fewer with no methods and
  one reader MUST be plain arguments or a tuple. Only the problem forms a solver receives, what a solver, a backend,
  or an observer is run with or hands back, and the records they hold as fields are public. A system is
  defined by its components, which are elements, groups, interactions, spaces, and nested systems, and which derive from
  `BaseComponent`. A law is no component but a frozen value with its fields, with no `prepare`, component label, or
  cloning, and the interactions hold their laws in `laws_`. Elements and groups derive from
  `BaseElement`, and interactions from `BaseInteraction`, which both take the label and the values of the declared
  states, parameters, and roles in one explicit constructor and list them in `get_params`, through the declaration
  helpers they share. A system holds its elements, interactions, and nested systems, and is none of them. A
  system takes each value in one place, as an estimator takes its parameters, `fit(X, y)`, and `predict(X)`. Its
  constructor holds the model and how it is computed, the model parameters, `solver`, `solver_params`, `backend`,
  `backend_params`, `random_state`, `observables`, `invariants`, `bindings`, `learning`, and `learning_params`, so
  `set_params` and `clone` see them. `prepare(data)` takes the history, such as start values, drivers, observations,
  and training data. `simulate(horizon, data)` takes the query, the frame times and the drivers over them. A ready-made
  system keeps its tuned horizon in the private class attribute `_horizon`, which `simulate` reads when it is given
  none. An element or interaction
  type declares its fields with `state`, `parameter`, and `role`, and a constructor setting
  that is not a declaration is taken by an explicit keyword-only `__init__` of the type. No element class is turned
  into a dataclass or given generated attributes. Every law derives from `BaseLaw` in `skcomplex.core.components.laws`
  and declares its kind, form, time and space through its private hook `_get_tags`, read by `get_tags`, and `label` is a field only of the
  concrete laws that take one, such as a jump whose firings a trajectory records. The only magic methods beyond `__init__` are the arithmetic of the
  local operators.
- Language: Python >=3.12, <3.15.
- Platforms: Linux and macOS 13 or later on Apple silicon. Windows is not supported because passagemath publishes no
  Windows wheels, and Windows users run the package in WSL. macOS on Intel is not supported because `jaxlib` publishes
  no wheels for it.
- Build and tooling: PDM with SCM-derived versioning and a `src` layout. The `nox` sessions are `formatting`, `checks`,
  `fast`, `tests`, `suite`, `extras`, `docs`, `gallery`, `changelog`, and `release`. `fast` is the tier of a change:
  the linter, the formatter check, the type checker, and the tests under `tests/core` without `slow`, within 60
  seconds, whose tests a plain `pytest` also runs. `pdm tests` runs `fast` on the latest Python version, and `pdm
  tests-full` runs `tests` on every version, as a nightly workflow does in a job per group of tests. The `references`
  dependency group holds QuantEcon, TopoNetX, and mfapy, which only slow tests compare against, and the `tests` session
  installs it. The gate covers `ruff`, `mypy`, `bandit`, `pip-audit`, `deptry`, `pydoclint`, `interrogate`, and
  `import-linter`, whose contracts in `pyproject.toml` enforce the import rules of the layout, with `pytest` under
  branch coverage and randomized ordering. The test session runs the docstring examples through pytest's doctest
  collection and the Python blocks of the README and the user guide through `pytest-markdown-docs`. The documentation
  build checks the model inventory.
- Runtime dependencies: `numpy` 2.1 or later, `scipy` for numeric integration, `passagemath-symbolics` as the Sage
  symbolic layer every law is written in and lowered from, `passagemath-maxima` for exact solutions, `cysignals` at a
  version the passagemath wheels need, `numba` for the compiled backend, `scikit-learn` for the estimator contract,
  `networkx` for networks, which Mesa 3.5 imports without declaring it, `pandas` and `xarray` for the labelled data
  that systems take and trajectories convert to, `rerun-sdk` for visualization, the default visual backend, `mesa` for
  agent-based models, `xgi` for hypergraphs and simplicial complexes, `shapely` 2.2 or later for the geometry of
  rewriting systems and the regions of agent spaces, and `highspy` for linear programs. Rerun is a core dependency,
  and spawning a local viewer happens only on request, so it is not a real-world side effect.
- Exceptions to the 24-month limit on runtime dependencies: none. `pysd` 3.14.3, of 2025-03-23, is its last release and
  passes the limit until 2027-03-23, so its next review is due by 2027-03-23.
- Model gallery: the `gallery` dependency group holds `pillow` 11.0 or later for encoding the screenshots and
  `playwright` 1.50 or later for the web capture backend in headless Chromium, next to `mkdocs-gallery` in the `docs`
  group. The gallery tooling lives in `docs/gallery_tools`, and `nox -s gallery` runs the examples, captures their
  screenshots, and builds the documentation with them.
- Optional extras, each named after the field of the systems it serves as `<field>-<subfield>`, such as
  `physics-quantum`, or after the feature it adds, such as `analysis`, never after a library:
  - `physics-particles` holds `lammps` and `mpich` for the LAMMPS solver.
  - `physics-quantum` holds `qutip` for operator dynamics.
  - `physics-relativity` holds `einsteinpy` for the relativity models.
  - `biology-metabolism` holds `cobra`, `straindesign`, and `micom` for the metabolic models.
  - `biology-structures` holds `biopython` for the structures of the protein models and `mdtraj`, under the LGPL, for
    molecular dynamics trajectories.
  - `biology-rna` holds `ViennaRNA`, whose licence is not OSI approved, for RNA folds.
  - `finite-elements` holds `scikit-fem` for finite-element assembly on unstructured meshes.
  - `algebra` holds `passagemath-gap`, `passagemath-groups`, and `passagemath-polyhedra` for groups and the exact
    enumeration of the generators of a cone, and `python-sat` for incremental satisfiability.
  - `analysis` holds `antropy` for regularity entropies and Lempel-Ziv complexity, `ordpy` for ordinal patterns,
    `nolds` for fluctuation analyses and Rosenstein's exponent, `powerlaw` for power-law fits, `ennemi` for
    nearest-neighbour transfer entropy, `mrestimator` for branching ratios, `pydtmc` for Markov state models, `dit` for
    discrete multivariate information and partial information decomposition, `igraph` for network motif counts, and
    `kedm` 0.10.1, of 2026-01-14, for simplex prediction and convergent cross mapping, required with the marker
    `platform_machine != 'aarch64' or sys_platform != 'linux'` since it publishes no Linux aarch64 wheel.
  - `learning` holds `jax`, `optax`, and `diffrax` for the JAX backend, automatic differentiation, and the learning
    solver, `pysindy` for sparse identification of nonlinear dynamics, `pydmd` for dynamic mode decomposition, and
    `reservoirpy` for reservoir computing.
  - `inference` holds `SALib` for sensitivity analysis, `optuna` for global point fits of calibration, `pyabc` for
    ABC-SMC calibration, `numpyro` for MCMC and variational calibration, and `pypesto` for profile likelihoods of
    identifiability, and includes `learning`.
  - `optimization` holds `pymoo` for population optimisers.
  - `exchange` holds `pysd`, which reads Vensim and XMILE files for the translators of the engine.
  - `all` holds every extra.
- Dependency placement: a library that a module of `skcomplex.core` imports at its top MUST be a runtime dependency,
  whatever its licence, including copyleft licences such as that of `passagemath-symbolics`. Every other library MUST
  sit in an optional extra named by its purpose, such as `physics-quantum` or `analysis`, which holds a whole feature
  group, never the library of one change, and a new library joins the extra of its purpose. A core or system module
  MUST load a library of an extra only through `skcomplex.core.extras.load_extra` or the helpers that delegate to it,
  when a feature runs, and every feature and ready-made system that needs an extra MUST name it in its tags and raise
  `MissingExtraError` naming it. `all` MUST hold every extra.
- Symbolic layer: Sage is imported only through `sage.all__sagemath_symbolics`, `sage.all__sagemath_polyhedra`, and the
  modules they load, and the
  framework prints expressions to NumPy, Numba, and Lepton code itself. SymPy is installed as a dependency of
  passagemath, but importing it is banned by a `ruff` rule, and laws reject SymPy values.
- LAMMPS: the `particles` extra holds `lammps` with `mpich`, because the LAMMPS wheel links an MPI library it does not
  bundle.
- Layout: library. The importable package under `src/skcomplex` is distributed to others and holds `skcomplex.core` and
  `skcomplex.systems`. `skcomplex.core.components` holds what a system is made of, in the order `base`, `spaces`,
  `laws`, and `elements` and `interactions`, and nothing about how it runs. `skcomplex.core.engine` holds what runs a
  system, in the order `types` and `enums`, `problems`, `backends`, `compile`, `solvers`, `runtime`, `viz`, and
  `translators`. `skcomplex.core.systems` holds `BaseSystem` and `System` and builds on the engine,
  `skcomplex.core.analysis` builds on the systems, and `skcomplex.core.experiments` on the analysis. What every package
  shares lives in the root modules `skcomplex.core.base` (`BaseConfig`, the root of every configurable class),
  `skcomplex.core.types`, `skcomplex.core.extras`, `skcomplex.core.enums`, and `skcomplex.core.errors`, which import no
  package. A public value lives beside the classes that read it, such as `RoleBinding` in the components package, and
  engine records are private. Within `components` and within `engine`, a package imports only the packages listed before
  it. Every kind of dynamics, such as agents, lattices, fields, kinetics, operators, or particles, is no package of its
  own: its elements and spaces are components of the core, its laws are values of the core, and its passes, solvers, and
  visuals belong to the engine. Every name of `core` and `engine` is a mathematical, modelling, or engineering term, and
  none of them imports `skcomplex.systems`. The test tree mirrors the source tree with no exceptions, so every test
  module tests one module of `skcomplex`, and no test module checks repository conventions, documentation tooling, or
  documentation data.
- General core: a core element or interaction class names a mathematical operation, configured by the roles it binds,
  the names of the states it reads and writes, and functions the user passes, and MUST NOT name a field quantity such
  as a force, a position, a price, an infection, or a harvest. A class enters the core only when it is a fundamental
  paradigm, such as a variational principle, a conservation law, a Markov jump process, a reaction network, or
  imitation dynamics, that applies in principle to other domains than the one that first needs it. Laws are values
  that interactions state, of seven kinds, `RateLaw`, `NoiseLaw`, `JumpLaw`, `UpdateLaw`, `ConstraintLaw`,
  `EventLaw`, and `ObjectiveLaw`, and a variant of an operation is a string option of its owner, not a class of its
  own.
- Model library: `skcomplex.systems` is organised by scientific field and subfield, as
  `skcomplex.systems.<field>.<subfield>`, and every model registers under the field path `<field>/<subfield>`. Models
  are examples built only from the public names of `core`, `engine`, `analysis`, and `experiments`. Realizations
  that several fields share live in `skcomplex.systems.general.<concept>` and import no field package. Every model
  package is self-contained, so no model package imports another, except that the packages of one field may import
  the code they share from `skcomplex.systems.<field>.common.<family>`, such as `physics.common.particles` or
  `biology.common.populations`, which never lives in the core. A case of one field of a general core class is a thin
  subclass of it, even a pure renaming, which lives with the one model package that uses it, or in the `common`
  family of its field when several packages of the field use it. A model the core cannot express MUST be recorded as
  blocked by an OpenSpec change for the missing general capability, never worked around inside the model package.
  Models exist first to probe the core: a survey MUST record the primitives each model exercises and MUST implement
  models that exercise new primitives or combinations before models that repeat covered patterns. The import
  contracts enforce the import rules.
- Surface: the top-level package, `skcomplex.core.components`, and `skcomplex.core.engine` re-export nothing, so every public name is
  imported from the subpackage that owns it.
- Extension points: classes users subclass are the bases `BaseElement`, `Element`, `BaseInteraction`, `Interaction`,
  and `BaseSpace` of the components, and `BaseSystem` and `System` of `skcomplex.core.systems`; the general
  realizations of `skcomplex.systems.general`, such as `ReactionNetworkSystem`, `ReactionInteraction`,
  `GradientInteraction`, `EulerLagrangeInteraction`, `ChoiceInteraction`, `ImitationInteraction`,
  `EvolutionInteraction`, `MovementInteraction`, and `MatchingInteraction`, whose field cases override a private hook;
  and in the engine `BaseBackend`, `BaseSolver`, `Solver`, `ExternalSolver`, `BaseCompiler`, `BaseClock`,
  `BaseObserver`, and `BaseVisual`. Forms, space kinds, and traits are open vocabularies, and the law kinds are the
  seven above.

**Version**: 1.20.0 | **Ratified**: 2023-01-01 | **Last Amended**: 2026-12-15
