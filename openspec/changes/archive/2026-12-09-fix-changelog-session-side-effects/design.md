## Context

`CHANGELOG_ARGS` in `noxfile.py` ends with `--bump auto`, and both `changelog` and `release` pass `--output
CHANGELOG.md`. Both sessions first run `pdm install -dG changelog --no-default`.

The cause, found by running the install and the `git-changelog` call apart: `git-changelog` changes only
`CHANGELOG.md`, through `--bump auto` and `--output`. A single install on a clean tree changes nothing. PDM is set to
install with uv, and its uv installer renames `pyproject.toml` aside, writes a generated uv file in its place, and
renames the original back when it ends. When two PDM commands overlap in one checkout, the second backs up the generated
file of the first and restores it, so the generated file stays. Two concurrent installs reproduce the 2026-12-08 diff,
with `requires-python = "==3.14.10"`, the authors as `[[project.authors]]`, and the keywords on one line. The two changed
lines of `pdm.lock` did not reproduce, and most likely come from a later PDM command that read the generated file.

## Decisions

- **The preview prints.** `nox -s changelog` runs `git-changelog` without `--bump` and without `--output`, so it prints
  the "Unreleased" section to the terminal. It accepts `-- --write` for the rare case where the file itself is wanted.
- **The release writes.** `release` keeps `--bump auto` and `--output CHANGELOG.md`, as today.
- **No tracked file changes on install.** If `pdm install` rewrites `pyproject.toml` or `pdm.lock`, the session installs
  the group with flags that leave them alone, such as `--frozen-lockfile`, or with `session.install` from the lock.

## Risks / Trade-offs

- A preview that differs from the release output would mislead. Both use the same template and sections, so only the
  version heading differs.
