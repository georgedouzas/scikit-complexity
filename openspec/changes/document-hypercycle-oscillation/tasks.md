## 1. Docstring and test

- [ ] 1.1 Rewrite the cyclic paragraph of the `HypercyclesSystem` docstring in
  `src/skcomplex/systems/biology/evolution/_prebiotic.py` as in design.md: stable interior fixed point up to four
  members; from five, with `alpha = 0` a saddle with leading real part `omega cos(2 pi / n) / n` and all members on a
  stable limit cycle, and with `alpha > 0` some members dying out and the others at a fixed point; verify the doctest
  of the class still passes
- [ ] 1.2 Add a test to `tests/systems/biology/evolution/test_prebiotic.py` that simulates
  `HypercyclesSystem(molecules=5, alpha=0.0, omega=1.0, until=3000)` from `x0 = [0.22, 0.18, 0.2, 0.2, 0.2]` and
  asserts that over the second half every member's minimum stays above `1e-4` and its range exceeds `0.5`, and that
  with `alpha = 0.1` some member ends below `1e-3` and every member's range over the last tenth is below `1e-6`;
  verify it passes
- [ ] 1.3 Check the text of `docs/examples/biology/evolution/plot_hypercycles.py` for the old claim about five or more
  members and correct it to name both regimes; verify the gallery check passes
- [ ] 1.4 Commit as a conventional `docs` commit that references #138, and verify `nox -s changelog` lists it

## 2. Verification

- [ ] 2.1 Run `nox -s checks`, the tests of `tests/systems/biology/evolution/`, and the strict docs build, and fix every
  finding
