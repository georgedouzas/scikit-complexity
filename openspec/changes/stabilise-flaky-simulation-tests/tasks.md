## 1. Causes

- [ ] 1.1 Run each of the five tests 50 times alone and 50 times with the rest of its folder under `-n 6`, and record
      the failure rate and the asserted value of every failing run
- [ ] 1.2 For each test, record whether its runs are seeded, and the spread of the asserted value over 20 seeds

## 2. Work

- [ ] 2.1 Seed every stochastic run of the five tests, and set any tolerance from the spread of 1.2 with the spread
      stated in the docstring, and verify each passes 50 times under `-n 6`
- [ ] 2.2 Fix in the library any system whose runs differ between processes for one seed, with a test
- [ ] 2.3 Add the convention check for unseeded stochastic tests, with a planted self-check, and fix what it finds

## 3. Verification

- [ ] 3.1 Run the full suite with `-n 6` three times and verify none of the five fails
- [ ] 3.2 Run `nox -s checks` and the convention check, and fix every finding
- [ ] 3.3 Commit as a conventional `test` commit
