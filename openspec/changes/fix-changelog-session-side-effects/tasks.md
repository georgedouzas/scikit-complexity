## 1. Cause

- [x] 1.1 Run `nox -s changelog` on a clean tree and record which tracked files change and which step changes each,
      by running the install and the `git-changelog` call apart

## 2. Work

- [x] 2.1 Make the install step of the `changelog` and `release` sessions leave `pyproject.toml` and `pdm.lock` alone,
      and verify `git status` is clean after it
- [x] 2.2 Make `nox -s changelog` print the unreleased entries without `--bump` and without `--output`, with
      `-- --write` to write the file, and verify the breaking changes come first
- [x] 2.3 Keep `nox -s release` writing `CHANGELOG.md` with the bumped version
- [x] 2.4 Say in the contributing docs that `nox -s changelog` previews and `nox -s release` writes

## 3. Verification

- [x] 3.1 Run `nox -s changelog` on a clean tree and verify `git status` shows no change
- [ ] 3.2 Commit as a conventional `fix` commit and verify the preview lists it
