## ADDED Requirements

### Requirement: Every ready-made system is a gallery script
Every ready-made system SHALL be a gallery script at `docs/examples/<field>/<subfield>/plot_<system>.py`, in the format
of `mkdocs-gallery`. The script SHALL define its elements, interactions, and system classes inline after its prose,
from public names of `skcomplex` and modules of `shared`, run them, stream them to Rerun with a blueprint, state in its
docstring a caption of what the screenshot shows, and end with a `# %%` cell titled "Checks" of `assert` statements.

#### Scenario: Example of a system
- **WHEN** a user opens `docs/examples/biology/ecology/plot_lotka_volterra.py`
- **THEN** it defines `LotkaVolterraSystem`, runs it with a `RerunObserver` and a blueprint, its docstring says that
  the prey and predator populations cycle out of phase, and its last cell "Checks" asserts what its test module
  asserted before

#### Scenario: A failing check
- **WHEN** an `assert` statement of the "Checks" cell of a script fails
- **THEN** the gallery run fails and names the script and the line

### Requirement: Shared gallery code lives in the gallery package
The code that several gallery scripts share SHALL live in the gallery package `docs/examples/shared`, as
`shared/general/<concept>.py` and `shared/<field>/<family>.py`, and a script SHALL import it as `shared.<...>`. The
gallery runner, the documentation build, and the nox sessions SHALL put `docs/examples` on `sys.path`. The distribution
SHALL NOT contain `shared`, and `mkdocs-gallery` SHALL NOT run its modules as examples.

#### Scenario: A shared import
- **WHEN** a gallery script runs `from shared.physics.quantum import QubitElement` in the gallery run
- **THEN** the import succeeds

#### Scenario: Not distributed
- **WHEN** a reviewer lists the modules of the built wheel
- **THEN** none of them is a module of `shared`

#### Scenario: Not an example
- **WHEN** the documentation builds
- **THEN** no gallery page is made from a module of `docs/examples/shared`

### Requirement: Every script checks its systems with one shared check
Every gallery script SHALL call `check_system` from `shared.checks` on each system it defines, before its own checks.
`check_system` SHALL assert that the system builds, validates, compiles, simulates its default horizon, clones, logs to
Rerun, and repeats with a seed when it is stochastic, and for a system with an ODE form that its Jacobian matches
finite differences.

#### Scenario: A system that does not clone
- **WHEN** a script defines a system whose clone differs from it and calls `check_system` on it
- **THEN** the gallery run fails and names the script and the failed check

#### Scenario: A stochastic system
- **WHEN** `check_system` runs a stochastic system twice with the same seed
- **THEN** the two trajectories are equal

#### Scenario: An ODE system
- **WHEN** `check_system` runs on a system with an ODE form
- **THEN** it compares the Jacobian of the compiled problem with finite differences and fails when they disagree

### Requirement: Scripts add observers of their own
A gallery script SHALL run its system with the default `RerunObserver` and MAY define observers of its own beside it,
subclasses of `BaseObserver` with their visuals, such as a `BaseVisual` or a Rerun blueprint, defined in the script or
in `docs/examples/shared` when several scripts use them. The script SHALL pass every observer it defines to its runs,
and `check_system` SHALL run them too.

#### Scenario: A custom observer
- **WHEN** a script defines an observer that records the largest cluster at every frame and passes it with the
  default `RerunObserver`
- **THEN** the run feeds both observers every frame, and the page shows the default recording and the custom output

#### Scenario: Checked with its observers
- **WHEN** `check_system` runs a system whose script defines an observer that raises on a frame
- **THEN** the check fails and names the observer

## MODIFIED Requirements

### Requirement: Examples show analysis plots from the simulation
Every curated example SHALL show at least one Matplotlib figure computed from its own run, from the trajectory, the
observables, or the agents of the simulation, that exhibits the behaviour its system is known for. Each figure SHALL
have labelled axes and a title, and the text before it SHALL state the agreement the reader should see. The analysis
SHALL use the functions of `skcomplex.analysis` where they fit, and NumPy or SciPy otherwise.

#### Scenario: Ideal gas speeds
- **WHEN** a user opens the ideal gas example page
- **THEN** below the Rerun screenshot it shows the histogram of the simulated molecular speeds at the end of the run
  against the Maxwell-Boltzmann speed distribution, in the dimension of the system, at the temperature measured from the
  kinetic energy of the simulated molecules

#### Scenario: Thumbnail stays the Rerun screenshot
- **WHEN** an example draws analysis figures
- **THEN** its gallery thumbnail is still its Rerun screenshot, and the figures follow the screenshot on its page

### Requirement: Screenshots are cached
The gallery SHALL cache each screenshot under a key computed from the example source, the source of the modules of
`shared` it imports, the installed Rerun version, the backend, and the capture settings. It SHALL capture only the
examples whose key changed. Screenshots SHALL NOT be committed to the repository.

#### Scenario: Warm build
- **WHEN** the gallery is built twice with no change in between
- **THEN** the second build runs no example and captures no screenshot

#### Scenario: Changed system
- **WHEN** the source of `docs/examples/shared/physics/quantum.py` changes
- **THEN** the next build recaptures the examples that import it only

### Requirement: The gallery pages show examples and systems
The documentation build SHALL show every example with its code, its caption, and its screenshot in a gallery grouped by
field and subfield. The page of an example SHALL show the description and the references of its system from the
docstring of the system class the script defines, and SHALL link the source of each module of `shared` it imports.
No system SHALL have a page apart from the page of its example.

#### Scenario: System page
- **WHEN** a user opens the gallery page of an example
- **THEN** the page shows its screenshot, its code, and the classes of the system the script defines

#### Scenario: System page without an example in the build
- **WHEN** a sample build leaves out the example of a system
- **THEN** the documentation holds no page of that system

#### Scenario: Example references
- **WHEN** a user opens the gallery page of the `WolfSheepSystem` example
- **THEN** the page shows the description and the references the docstring of `WolfSheepSystem` gives

#### Scenario: Shared sources
- **WHEN** a user opens the gallery page of an example that imports `shared.physics.quantum`
- **THEN** the page links the source of `docs/examples/shared/physics/quantum.py`

### Requirement: Gallery builds run a sample or every example
A default documentation build SHALL run a sample of three fast systems per field, and a build of every example,
`SKCOMPLEX_GALLERY=all`, SHALL run them all. A strict build of every example SHALL fail when an example has
no screenshot.

#### Scenario: Strict build without a screenshot
- **WHEN** the strict documentation build of every example finds an example without a cached or captured screenshot
- **THEN** the build fails and names the example

### Requirement: Stale examples run in parallel worker processes
A documentation build SHALL run its stale examples in a pool of `SKCOMPLEX_GALLERY_JOBS` worker processes, half the
CPUs by default, each worker running examples one after the other, before the galleries are
assembled, and SHALL produce the same pages as a serial build. An example that fails in a worker SHALL run again in the build, which reports its error.

#### Scenario: Change to the core
- **WHEN** the library package changes and every example of a full build is stale
- **THEN** the examples run on the worker processes, and the build writes the same pages as one run with a single
  worker

#### Scenario: Failing example
- **WHEN** an example raises an error in its worker
- **THEN** the build runs it again and reports the error as a serial build does

## REMOVED Requirements

### Requirement: Every registered system has one example
**Reason**: The registry of systems, the catalogue, is removed, and a gallery script now holds its system instead of
naming one.
**Migration**: See "Every ready-made system is a gallery script".
