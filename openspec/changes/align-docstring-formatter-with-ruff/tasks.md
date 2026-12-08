## 1. Work

- [ ] 1.1 Reproduce the conflict: plant a module with a summary of 130 characters, run the formatting session, and
      record what `pydocstringformatter` writes and what ruff reports
- [ ] 1.2 Change the `[tool.pydocstringformatter]` options so a summary is never wrapped, keeping the wrapping of the
      body, and verify the planted module keeps its summary on one line
- [ ] 1.3 Run the formatting session on the whole repository and verify it changes no file
- [ ] 1.4 Say in the contributing docs that a long summary is shortened by hand

## 2. Verification

- [ ] 2.1 Run `nox -s checks` and the convention check, and fix every finding
- [ ] 2.2 Commit as a conventional `chore` commit
