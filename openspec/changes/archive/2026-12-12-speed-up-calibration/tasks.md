## 1. Work

- [x] 1.1 Make `_fit_local` search in units of the box for every loss
- [x] 1.2 Make the predictive check of a posterior result a cached property computed on its first read, and test that
      it runs once
- [x] 1.3 Run the candidates of ABC-SMC on the executor with seeds of their own, and test it on threads
- [x] 1.4 Make `SourceLoader` register a module only after its code has run, with a temporary file per thread
- [x] 1.5 Drop the ABC section of the off-lattice tumour example, which does not fit the gallery budget on one core
- [x] 1.6 Reuse the run of a candidate asked for again with the same values and seed, and test it

## 2. Verification

- [x] 2.1 Run `nox -s checks`, the experiment tests and doctests, and the gallery checks of the calibration examples
- [x] 2.2 Commit as a conventional `perf` commit
