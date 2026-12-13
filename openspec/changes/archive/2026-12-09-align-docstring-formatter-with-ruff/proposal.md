## Why

The formatting session and the checks disagree on long docstring summaries. `pydocstringformatter`, configured with
`linewrap-full-docstring = true` and `split-summary-body = false` in `pyproject.toml`, wraps a summary longer than the
line onto a second line. Ruff's rule D205 then rejects the docstring, since a summary line must be followed by a blank
line, and the convention check requires one summary line under 80 characters. On 2026-12-08 a formatting run rewrapped
20 files this way, and the rewrap had to be reverted by hand. Formatting must never produce what the checks reject.

## What Changes

- Configure `pydocstringformatter` so it never wraps a summary onto a second line, or drop the wrapping of summaries
  from it, and leave a long summary for the checks to report.
- Add a test of the tooling: formatting a module whose summary is too long leaves the summary on one line, and the
  checks name it.
- Record in the contributing docs that a long summary is shortened by hand.

## Capabilities

### Modified Capabilities

- `user-documentation`: formatting keeps every docstring summary on one line, so formatting and the checks agree.

## Impact

The `[tool.pydocstringformatter]` table of `pyproject.toml`, possibly `noxfile.py`, and the contributing docs. No
library code changes.
