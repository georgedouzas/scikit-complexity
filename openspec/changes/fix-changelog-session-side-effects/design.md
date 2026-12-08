## Context

`CHANGELOG_ARGS` in `noxfile.py` ends with `--bump auto`, and both `changelog` and `release` pass `--output
CHANGELOG.md`. Both sessions first run `pdm install -dG changelog --no-default`.

## Decisions

- **The preview prints.** `nox -s changelog` runs `git-changelog` without `--bump` and without `--output`, so it prints
  the "Unreleased" section to the terminal. It accepts `-- --write` for the rare case where the file itself is wanted.
- **The release writes.** `release` keeps `--bump auto` and `--output CHANGELOG.md`, as today.
- **No tracked file changes on install.** If `pdm install` rewrites `pyproject.toml` or `pdm.lock`, the session installs
  the group with flags that leave them alone, such as `--frozen-lockfile`, or with `session.install` from the lock.

## Risks / Trade-offs

- A preview that differs from the release output would mislead. Both use the same template and sections, so only the
  version heading differs.
