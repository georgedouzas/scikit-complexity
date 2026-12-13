## 1. Record

- [x] 1.1 Add a temporary hook to `_get_horizon` that records the file, line, class, and value of every call that falls
      back on `_horizon`, and run the full suite with `--slow`, the doctests, and the gallery to collect them

## 2. Work

- [x] 2.1 Add `horizon=` to every recorded call that used one class, written as the source of its `_horizon`, and fix
      by hand every call that ran several classes
- [x] 2.2 Remove `_horizon` from `BaseSystem`, from `_get_horizon`, from `replicate`, and from every ready-made system,
      and remove every docstring sentence that states a default run
- [x] 2.3 Make the module writer of the translators write `HORIZON` beside `START`, `UNTIL`, and `SAVE_EVERY`
      instead of `_horizon`
- [x] 2.4 Make `scaffold_example` write and count a horizon of its own instead of reading `until` and `dt`
- [x] 2.5 Add the convention check for a class that sets `_horizon` in the source or the gallery, with a planted
      self-check, and replace the spacing check of #151, which reads `_horizon`

## 3. Verification

- [x] 3.1 Run `nox -s checks`, the full suite, the convention check, and the strict docs build, and fix every finding
- [x] 3.2 Commit as a conventional `feat!` commit
