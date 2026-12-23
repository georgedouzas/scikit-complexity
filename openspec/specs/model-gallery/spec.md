# system-gallery Specification

## Purpose
Gives every registered system a runnable example and a Rerun screenshot of its known behaviour, captured
reproducibly, checked automatically, cached between builds, and shown in the documentation.

## Requirements

### Requirement: Examples run within a budget
Every example SHALL run its system with gallery settings that record at most 300 frames and a recording of at most
20 MB, and SHALL finish within 60 seconds on the reference machine, so the capture can load the whole recording.

#### Scenario: Recording budget
- **WHEN** the gallery runs every example
- **THEN** each recording has at most 300 frames on its time line and at most 20 MB, and the run report lists the
  slowest examples with their times

#### Scenario: Over budget
- **WHEN** an example records more frames or a larger recording than the budget
- **THEN** the gallery build fails and names the example and the exceeded limit

### Requirement: Screenshots are the gallery thumbnails
Every example SHALL produce exactly one Rerun screenshot, which its Rerun scraper returns as the first image of the
example, before any analysis figure, so that `mkdocs-gallery` makes it the example's thumbnail in the gallery grid. The
screenshot SHALL show the system's primary view alone, at the aspect ratio of the gallery's `thumbnail_size`, and read
at the size the gallery displays it.

#### Scenario: Thumbnail in the gallery grid
- **WHEN** a user opens the gallery index of `chemistry/pattern_formation`
- **THEN** the Gray-Scott thumbnail is the Rerun image of its `v` field at the last frame, with spots, filling the
  thumbnail at the 10:7 ratio of the configured `thumbnail_size` of 400x280

#### Scenario: Primary view of a time series system
- **WHEN** the `LotkaVolterraSystem` thumbnail is captured
- **THEN** it shows one time series view of the prey and predator populations, with no parameter views and no panels

#### Scenario: No placeholder thumbnails
- **WHEN** the gallery is built
- **THEN** no example's thumbnail is the `mkdocs-gallery` placeholder image, and the build fails and names any example
  whose scraper returned no image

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

### Requirement: Screenshots are captured from Rerun
The capture SHALL turn an example's recording and blueprint into an image of the Rerun views at the last frame. It SHALL
wait until the recording has loaded and the views have rendered, and SHALL crop to the viewport, without the side
panels, the time panel, or notifications.

#### Scenario: Field at its last frame
- **WHEN** the Gray-Scott example is captured
- **THEN** the screenshot shows the `v` field at the last recorded frame, with spots, and no empty view

#### Scenario: Overlays excluded
- **WHEN** the viewer shows a notification during capture
- **THEN** the notification is not in the screenshot

### Requirement: Screenshots are checked
Every screenshot SHALL pass automatic checks before it is kept. It SHALL be a PNG of the gallery size. No view in it
SHALL be uniform. It SHALL hold no viewer notification, and it SHALL be at most 300 KB. A failed check SHALL retry the
capture once with a longer wait, and then fail the build, naming the example and the check.

#### Scenario: Blank view
- **WHEN** a capture shows a view with a single colour, such as an image not yet uploaded
- **THEN** the capture retries once, and if the view is still blank the build fails and names the example and the view

#### Scenario: Format and size
- **WHEN** a screenshot is encoded
- **THEN** it is an optimised PNG, a format `mkdocs-gallery` turns into thumbnails, of the gallery size and at most
  300 KB

#### Scenario: Sparse content
- **WHEN** a view shows points or a network with empty margins, or a lattice whose background colour reaches its edges
- **THEN** the capture keeps the whole view, and the band check passes, since only an image drawn inside bands of the
  grey view background is letterboxed

#### Scenario: Grey content
- **WHEN** a view draws content of the grey of a notification, such as a thin grey strip
- **THEN** the notification check passes, since a notification is a filled panel at least a quarter as wide as the
  top right of the view

### Requirement: Captures use a chosen backend with a fallback
The capture SHALL support two backends: the native Rerun viewer in headless mode, driven by Rerun's viewer client, and
the Rerun web viewer in headless Chromium through Playwright. The design SHALL name the default chosen by a measured comparison, and the other
SHALL remain selectable. Both SHALL produce images that pass the same checks.

#### Scenario: Backend comparison
- **WHEN** the spike captures the reference set of examples with both backends
- **THEN** the design records, per backend, the share of captures that pass the checks, the time per capture, and the
  platforms where it runs headless, and names the default

#### Scenario: Selecting a backend
- **WHEN** a contributor runs `nox -s gallery -- --backend native` or `--backend web`
- **THEN** the gallery is captured with that backend

### Requirement: Captures are reproducible
A screenshot SHALL depend only on the example, the system's code, the Rerun version, and the capture settings. Seeded
systems SHALL use a fixed seed in their example, the window size and pixel density SHALL be fixed, and two captures of
an unchanged example SHALL pass the same checks and differ by at most a small pixel tolerance.

#### Scenario: Repeated capture
- **WHEN** an unchanged example is captured twice on the same backend
- **THEN** both images pass the checks and their mean absolute pixel difference is below 2%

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

### Requirement: Recordings open interactively
Each example page SHALL offer the example's recording in an embedded Rerun web viewer, loaded only when the user asks
for it. The recording SHALL be published with the documentation within the recording budget.

#### Scenario: Open the recording
- **WHEN** a user clicks the interactive view on the Lorenz example page
- **THEN** the Rerun web viewer loads the example's recording with its blueprint, and the page loads no viewer before
  the click

### Requirement: Screenshots are reviewed
Every screenshot SHALL be reviewed once by a contributor against the behaviour its system is known for, and the
example's caption SHALL state that behaviour. A screenshot whose caption the image does not show SHALL be fixed by
changing the example's settings or blueprint, not by editing the image.

#### Scenario: Review record
- **WHEN** a contributor finishes a field's batch of examples
- **THEN** every example of the field has a caption, and the review list of the batch marks each screenshot as checked
  against its caption

### Requirement: The native capture survives a viewer that exits early
The native capture SHALL restart a headless viewer that exits before it answers, on a new free port, up to three
attempts, and SHALL wait up to 60 seconds for each to answer. When no attempt answers, the error SHALL give the exit code
or the timeout, the number of attempts, and the last lines of the viewer's log.

#### Scenario: A viewer that loses its port
- **WHEN** the first viewer exits at once because another process took its port
- **THEN** the capture starts a viewer on a new port and the example gets its screenshot

#### Scenario: A viewer that never starts
- **WHEN** every attempt exits with an error
- **THEN** the capture raises a `GalleryError` that gives the exit code, the three attempts, and the end of the log

### Requirement: Gallery examples run at the spacing they assume
Every gallery example SHALL run its systems at the frame spacing that its text, its figures, and its recording assume,
by stating its grid whenever that spacing differs from the default spacing of a bare horizon.

#### Scenario: An example that needs a fine step
- **WHEN** an example plots a quantity that needs frames 0.05 apart over 300 time units
- **THEN** it passes an explicit grid of that spacing, not the bare horizon 300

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
