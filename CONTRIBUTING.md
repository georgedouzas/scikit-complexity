# Contributing

Contributions are welcome. The tasks of the project, the gallery of systems, and the pull requests each have a section
below.

## Tasks

The project runs the development tasks with [nox](https://nox.thea.codes/en/stable/), and the file `noxfile.py` at the
root of the project defines each session. PDM names the common ones as scripts.

### Documentation

- `pdm docs serve` or `pdm docs`: serve the documentation.
- `pdm docs build`: build the documentation.

### Formatting

- `pdm formatting all` or `pdm formatting`: format the code and the docstrings.
  - `pdm formatting code`: format only the code.
  - `pdm formatting docstrings`: format only the docstrings.

The formatting never wraps a docstring summary. A summary stays on one line, and one that is too long fails the checks
with its file and line. Shorten it by hand to one line under 80 characters.

### Checks

- `pdm checks all` or `pdm checks`: run all checks.
  - `pdm checks quality`: check only the quality of the code, with ruff and the import contracts, and
    dead code with vulture.
  - `pdm checks types`: check only the type annotations, with mypy.
  - `pdm checks dependencies`: check only the dependencies for vulnerabilities and for unused or missing ones.
  - `pdm checks security`: run only the security checks, with bandit.
  - `pdm checks docs`: check only the coverage and the format of the docstrings, with interrogate and pydoclint.
  - `pdm checks conventions`: check only the conventions of the sources, the tests, and the documentation, with
    `openspec/scripts/check_conventions.py`.

vulture reads `src` and `tests` together, so a name that only a test uses is not reported. A name that is used only
dynamically, such as a function a framework calls by convention, is reported as unused. Declare it in the
`ignore_names` list of `[tool.vulture]` in `pyproject.toml`, or the decorator that registers it in
`ignore_decorators`, rather than suppressing it inline.

### Tests

- `pdm tests`: run the fast tier on the latest Python version, the loop of a change.
- `pdm tests-full`: run the whole suite in the core install with coverage on every Python version, including the slow
  tests, the docstring examples, the README, and the user guide. The tests of the extras report as skipped. It takes
  hours, and a nightly workflow runs it on `development`, one group of tests per job.
- `nox -s "suite-3.14(group='documents')"`: run one group of the full run, as a job of the nightly workflow does. The
  groups are `core`, the tests of the library, and `documents`, the docstring examples, the README, and the user guide.
- `nox -s "gallery-run(field='physics')"`: run every gallery script of one field with its checks, without screenshots.
  The nightly workflow does this in one job per field.
- `nox -s tests -- <expression>`: run only the tests whose names match the expression.
- `nox -s fast`: run the fast tier on every Python version, as CI does on every push.
- `nox -s extras`: run the tests of every extra, each in the core install with that extra alone, as CI does in one job
  per extra.
  - `nox -s "extras(extra='physics-quantum')"`: run only the tests of the extra `physics-quantum`.

A test that needs an extra carries the marker `pytest.mark.extra('<name>')`, and it is skipped, naming the extra, where
the extra is not installed. `pytest --extra <name>` runs only the tests of that extra, and the option may be repeated.

The tests of a module `src/skcomplex/<package>/_<module>.py` live in `tests/<package>/test_<module>.py`, and every test
file mirrors a module this way. `pdm checks conventions` checks it.

The fast tier, `pdm tests`, installs the core with the test, check, and format tools alone, again only when
`pdm.lock` or `pyproject.toml` changed, then runs `ruff check`, `black --check`, `mypy src`, and a plain `pytest`. A
plain `pytest` runs the tests under `tests` without those marked `slow`, `benchmark`, or `network`, with no
docstring examples, documentation blocks, gallery scripts, or coverage, which the gate leaves to `pdm tests-full`,
`pdm checks`, and CI. Its budget is 60 seconds on a machine with 8 CPUs in everyday use, at a load average up
to 10, with 2 test workers once its environment and caches exist. The first run after a change of `pdm.lock` or
`pyproject.toml` also syncs the environment.

- Mark a test under `tests` that takes more than 0.2 seconds `slow`, through `pytest.param` when only some of its
  parameters are slow, and keep a fast case in every module.
- A test that compares against a reference library, QuantEcon, TopoNetX, or mfapy of the group `references`, imports
  it with `pytest.importorskip` and is marked `slow`. `pdm tests-full` installs the group.

The full run, `pytest -n 3 tests src/skcomplex README.md docs/overview/user_guide`, runs every test except those marked
`slow`, `benchmark`, or `network`, plus the docstring examples, the README, and the user guide. In the core install,
where the tests of the extras are skipped, its budget is 9 minutes on a machine with 8 CPUs and 3 workers. Keep it
within the budget:

- Mark a test that takes more than 10 seconds `slow`. `--slow` runs it, and so does `pdm tests-full`.
- A test asserts no wall-clock limit unless it is marked `benchmark`, which runs only with `--benchmarks` on an idle
  machine. A pacing test reads the `wall_clock` fixture, and a guard against a run that never ends takes a
  `pytest.mark.timeout`. `pdm checks conventions` rejects a timing assertion elsewhere.

### Changelog

- `pdm changelog`: preview the changelog. It prints the unreleased commits under "Unreleased", with the breaking
  changes first, and changes no file, so it is the way to verify that a commit appears.
- `nox -s changelog -- --write`: write the preview to `CHANGELOG.md`, for the rare case the file itself is wanted.

Only `pdm release` gives the unreleased commits a version.

### Release

Before a release, name the runtime dependencies without a release in the last 24 months. Replace each one, or record an
exception in the Project Profile of `openspec/constitution.md`. The script below prints each such dependency with the
date of its last release.

```bash
python - <<'EOF'
import json, re, tomllib, urllib.request
from datetime import UTC, datetime, timedelta

limit = datetime.now(UTC) - timedelta(days=730)
for requirement in tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']:
    name = re.match(r'[\w.-]+', requirement).group()
    with urllib.request.urlopen(f'https://pypi.org/pypi/{name}/json') as response:
        releases = json.load(response)['releases'].values()
    last = max(datetime.fromisoformat(file['upload_time_iso_8601']) for files in releases for file in files)
    if last < limit:
        print(name, last.date())
EOF
```

- `pdm release`: release a new version of the package. It writes `CHANGELOG.md` with the bumped version, merges a
  release branch into `main`, and pushes the tag that starts the release pipeline.

## Development

A change goes through these steps.

1. `git checkout -b new-branch-name` creates a branch for the change.
2. `pdm formatting` formats the code and the docstrings.
3. `pdm checks` runs all checks.
4. `pdm tests` runs the fast tier while you work, and `pdm tests-full` runs every test before a release.
5. `pdm docs serve` shows the documentation, when the change touches it or the dependencies of the project.

### Where a component goes

One ordered test, the placement rule, decides where any component goes, and `openspec/scripts/check_conventions.py`
checks it mechanically. The page [Extend the
library](https://georgedouzas.github.io/scikit-complexity/overview/user_guide/extend_the_library/#where-a-new-component-goes)
of the user guide states the rule, with an example of each step.

### Module layout

Every Python file holds, in this order, the docstring, the licence header, the imports, the constants block, the type
aliases, the other module statements, and the definitions. The constitution in
`openspec/constitution.md` states the rules, and `openspec/scripts/check_conventions.py` checks them. The checks cover
the constants block and the values derived from it, the symbolic functions written as `BuiltinFunction` subclasses, the
class that owns each helper, the action word that begins the name of every method, such as `get` or `check`, and the
three kinds of module functions that stay functions.

## Adding a system to the gallery

The library holds no system of a field. Every system is one script of the gallery, which
defines it, runs it, streams it to Rerun, draws an analysis figure, and checks its results. The checks take the place of
tests. The page [Share a system](https://georgedouzas.github.io/scikit-complexity/overview/user_guide/share/) of the
user guide writes one script step by step, and `docs/examples/biology/ecology/plot_lotka_volterra.py` shows the finished
form.

### Where the scripts live

- A script is in the format of `mkdocs-gallery` and lives in `docs/examples/<field>/<subfield>/plot_<system>.py`.
- Code that one script needs lives in it. Code that two scripts or more need lives in the gallery package
  `docs/examples/shared`, imported as `shared`: `shared/<field>/<family>` for one field and `shared/general/<concept>`
  for several, as the placement rule says. `pdm checks conventions` rejects a shared module that a single script uses.
- A script imports only public names of `skcomplex`, names of `shared`, and libraries. A library that only the gallery
  uses goes to the dependency group `gallery`, not to an extra.
- The tooling is the package `gallery_tools` in `docs`. It needs `pdm install -dG docs -dG gallery -G all`.

### Writing a script

1. Write the docstring of the script: a title, and a caption of the behaviour the system is known for, which the
   thumbnail must show.
2. Define the system as a subclass of `BaseSystem` whose name ends in `System`. Its `__init__` takes the params of
   the model, such as its start values and constants, and stores each under its own name, and its hook
   `_build_system` returns the `System` of its components. Its docstring has a References section with the works the
   model comes from.
3. Set `SYSTEM` to the name of the script without `plot_`, and run the system with
   `RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')`. A script may define an observer of its own
   beside it. Give a stochastic system a `random_state`.
4. Choose the primary view. Use `blueprint='default'`, with `primary='<origin>'` to put the most telling view first. A
   custom `rrb.Blueprint` is fine when no default view shows the behaviour, with a comment on why. A custom time series
   view must show the whole run, or the view follows the latest frames and cuts the curve off.

   ```python
   import rerun.blueprint as rrb

   # The view shows the whole run, not the default window that follows the latest frame.
   whole_run = rrb.TimeAxis(
       view_range=rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite()),
   )
   view = rrb.TimeSeriesView(origin='/<element>/<state>', name='<name>', axis_x=whole_run)
   view
   ```

5. Add one analysis figure computed from the trajectory, with labelled axes, a title, and a sentence in the comment
   above it on the agreement to expect, such as a law, a conserved quantity, or a theoretical curve. Prefer the
   functions of `skcomplex.analysis`.
6. End with a cell titled Checks. It calls `check_system` of `shared.checks`, which runs the system briefly, requires a
   logged frame for every simulated frame, and clones it. Then it asserts the results the model is known for, against an
   exact value, a published number, or another way to compute it.
7. Run the script and its checks with `cd docs && python -m gallery_tools run --all --no-capture <system>`, then
   without `--no-capture` to take the thumbnail, and open the file the command prints.
8. Run `ruff check` and `black --check` on the script.

### How the examples are captured

The tooling runs from the folder `docs`, as `python -m gallery_tools run --all <system> ...`. It runs the named
scripts, or all selected ones, and captures their screenshots into the cache. Without `--all` it selects from the sample
of three fast systems per field alone. `--field` selects the scripts of one field, and `--no-capture` runs the scripts
and their checks alone.

`nox -s gallery` runs the scripts, captures their screenshots, and builds the documentation with them. It takes
`--backend native`, the default, or `--backend web`, `--jobs` for parallel captures, and `--sample` to run only three
fast systems per field, which is what `nox -s docs` and CI build.

The run of every example, the whole script with its analysis, must stay within the budget: at most 300 frames on the
timeline of the recording, a recording of at most 20 MB, and at most 60 s. An example over budget fails.

The capture opens the recording with its blueprint in the Rerun viewer at the last frame, crops to the views, and checks
the image for blank views, notifications, and its size. The first view of the blueprint, the primary view, becomes the
thumbnail. Screenshots are cached under `docs/generated/gallery/_cache`, keyed by the source of the script, the modules
of `shared` it imports, the library, the Rerun version, and the capture settings. Each entry holds `thumbnail.png` and a
`metadata.json` with the frames, the size of the recording, and the run time. The cache is not committed, and the
documentation build captures only the stale screenshots.

### Reviewing the screenshots

Every screenshot is reviewed against its caption. At the size of the gallery grid, the thumbnail must show the behaviour
the caption states. A screenshot that does not is fixed in the example, by its run, its primary view, or its caption,
never by editing the image. Each review is one row of the list of its field, with the system, what the thumbnail shows,
what the analysis checks, and the budget of the run. The lists of the first gallery are in
`openspec/changes/archive/2026-10-21-add-model-gallery/reviews/<field>.md`.

## Commit message convention

Commit messages follow conventions based on the
[Angular style](https://gist.github.com/stephenparish/9941e89d80e2bc58a153#format-of-the-commit-message).

### Structure

```text
<type>(<scope>): <subject>

<body>

<footer>
```

### Example

```text
feat(directive): A new feature of code

A description of the new feature.
It contains **important** information.

Issue #10: https://github.com/namespace/project/issues/10
Related to PR namespace/other-project#15: https://github.com/namespace/other-project/pull/15
```

#### Guidelines

- The scope and the body are optional.
- The subject and the body must be valid Markdown.
- The body ends with trailers, such as references to issues and pull requests, or co-authors.
- The subject starts with an uppercase letter.
- The subject has no full stop at the end and no punctuation.
- The type is one of these:
  - `feat`: a new feature.
  - `fix`: a bug fix.
  - `docs`: a change of the documentation.
  - `style`: a change of the style or the format of the code.
  - `refactor`: a change that is neither a feature nor a bug fix.
  - `tests`: tests added or corrected.
  - `chore`: maintenance of the code.

## Pull request guidelines

Link every related issue in the message of the pull request. Fixup commits
keep the history readable during review.

```bash
git commit --fixup=SHA
```

Once all the changes are approved, squash the commits.

```bash
git rebase -i --autosquash main
```

Then force the push.

```bash
git push -f
```
