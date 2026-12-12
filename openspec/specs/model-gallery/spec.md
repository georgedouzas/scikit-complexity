# system-gallery Specification

## Purpose
Gives every registered system a runnable example and a Rerun screenshot of its known behaviour, captured
reproducibly, checked automatically, cached between builds, and shown in the documentation.

## Requirements

### Requirement: Every registered system has one example
The documentation SHALL hold exactly one example script per registered system, at
`docs/examples/<field>/<subfield>/plot_<name>.py`, in the format of `mkdocs-gallery`. Each script SHALL name its system
in a module constant, use only public names of `skcomplex`, run the system, stream it to Rerun with a blueprint, and
state in its docstring a caption of what the screenshot shows.

#### Scenario: Example of a system
- **WHEN** a user opens `docs/examples/biology/ecology/plot_lotka_volterra.py`
- **THEN** it creates `LotkaVolterraSystem` by name, runs it with a `RerunObserver` and a blueprint, and its docstring says
  that the prey and predator populations cycle out of phase

#### Scenario: Missing example
- **WHEN** a system is registered and no example names it
- **THEN** the gallery coverage check fails and names the system

#### Scenario: Orphan example
- **WHEN** an example names a system that is not registered, or two examples name the same system
- **THEN** the gallery coverage check fails and names the example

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
SHALL use the functions of `skcomplex.core.analysis` where they fit, and NumPy or SciPy otherwise.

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
The gallery SHALL cache each screenshot under a key computed from the example source, the source of the system's
subfield package, the installed Rerun version, the backend, and the capture settings. It SHALL capture only the
examples whose key changed. Screenshots SHALL NOT be committed to the repository.

#### Scenario: Warm build
- **WHEN** the gallery is built twice with no change in between
- **THEN** the second build runs no example and captures no screenshot

#### Scenario: Changed system
- **WHEN** the source of `biology/ecology` changes
- **THEN** the next build recaptures the ecology examples only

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
field and subfield. Every registered system SHALL have a page with its pattern, whichever examples the build runs, and
the page of a system with an example SHALL show its screenshot above its pattern and link to the example. The page of
an example SHALL show the description and the references of its system from the catalog.

#### Scenario: System page
- **WHEN** a user opens the documentation page of a system with an example
- **THEN** the page shows its screenshot and a link to its example above its class and equations

#### Scenario: System page without an example in the build
- **WHEN** a sample build leaves out the example of a system and a user opens the page of the system
- **THEN** the page shows its class and equations, without a screenshot or a link to an example

#### Scenario: Example references
- **WHEN** a user opens the gallery page of the `WolfSheepSystem` example
- **THEN** the page shows the description and the references the catalog gives for `WolfSheepSystem`

### Requirement: Gallery builds run a sample or every example
A default documentation build SHALL run a sample of three fast systems per field, and a build of every example,
`SKCOMPLEX_GALLERY=all`, SHALL run them all. A strict build of every example SHALL fail when an implemented system has
no screenshot.

#### Scenario: Strict build without a screenshot
- **WHEN** the strict documentation build of every example finds a registered system without a cached or captured screenshot
- **THEN** the build fails and names the system

### Requirement: Stale examples run in parallel worker processes
A documentation build SHALL run its stale examples in a pool of `SKCOMPLEX_GALLERY_JOBS` worker processes, half the
CPUs by default, each worker running examples one after the other, before the galleries are
assembled, and SHALL produce the same pages as a serial build. An example that fails in a worker SHALL run again in the build, which reports its error.

#### Scenario: Change to the core
- **WHEN** the core package changes and every example of a full build is stale
- **THEN** the examples run on the worker processes, and the build writes the same pages as one run with a single
  worker

#### Scenario: Failing example
- **WHEN** an example raises an error in its worker
- **THEN** the build runs it again and reports the error as a serial build does
