## Context

The summaries of the library are one line under 80 characters, which `check_docstring_summaries_are_short` enforces.
A summary over the limit is a fault to fix by hand, not something a formatter can repair by wrapping.

## Decisions

- **The formatter leaves summaries alone.** The option that wraps the full docstring is set so it no longer touches
  the summary, or turned off if `pydocstringformatter` offers no such split. Wrapping of the body stays.
- **The checks report.** A long summary then fails ruff or the convention check with its file and line, as it should.
