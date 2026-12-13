## Why

Running `nox -s changelog` on 2026-12-08, only to check that new commits appear, changed three tracked files. It wrote
`CHANGELOG.md` with the unreleased commits as a dated release 0.10.0, since its arguments carry `--bump auto`. It also
rewrote `pyproject.toml` (637 lines, dropping fields such as `authors` and `keywords`) and changed two lines of
`pdm.lock`, most likely through its `pdm install -dG changelog --no-default` step. The three files had to be restored by
hand. Many tasks of the changes ask to "verify `nox -s changelog` lists" a commit, so every such check risks the same.

## What Changes

- Find which step rewrites `pyproject.toml` and `pdm.lock`, and stop it, so the session installs its tools without
  touching tracked files.
- Split checking from releasing: `nox -s changelog` prints the changelog of the unreleased commits, under "Unreleased",
  and writes nothing. The `release` session alone writes `CHANGELOG.md` with the bumped version.
- Reword the contributing docs and the task convention, so a change verifies its commits with the preview.

## Capabilities

### Modified Capabilities

- `api-stability`: the changelog can be previewed without changing the repository, and only a release writes it.

## Impact

`noxfile.py`, the contributing docs, and possibly the `changelog` dependency group in `pyproject.toml`. No library code
changes.
