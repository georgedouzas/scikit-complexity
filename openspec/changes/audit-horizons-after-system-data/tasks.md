## 1. Gallery

- [x] 1.1 Write a script that pairs every `simulate` call of the gallery with its form at `a08feab7a`, and lists the
      calls that lost a `dt`
- [x] 1.2 Restore the spacing of each listed call with an explicit grid, and check that its stated numbers and
      figures still hold
- [x] 1.3 Add the convention check of 1.1 with a planted self-check, and verify it finds nothing

## 2. Tests

- [x] 2.1 Replace the hand-written grids `np.arange(n) * dt` that run to an end time with the shared helper, keeping
      the grids that serve another purpose, and verify the touched tests pass

## 3. Verification

- [ ] 3.1 Run `nox -s checks`, the full suite, the convention check, and the strict docs build, and fix every finding
- [x] 3.2 Commit the gallery as a `docs` commit and the tests as a `test` commit
