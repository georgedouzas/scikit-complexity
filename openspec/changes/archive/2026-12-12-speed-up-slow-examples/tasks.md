## 1. Work

- [x] 1.1 Cache the member parameter reads of the Mesa solver per run, read one law argument without `get_params`, and
      speed up the Schelling rules and grid with identical results
- [x] 1.2 Key the subexpressions of the expression printer once per run, and check each distinct subexpression once
      for the imaginary unit, with identical generated code
- [x] 1.3 Validate a growing run once per growth, keep the declarations of interactions until an attribute is replaced,
      and read signatures once per class, with identical trajectories
- [x] 1.4 Run a metric neighbour search of the Numba reductions once per call, reusing it for every later reduction
      over the same members and neighbourhood
- [x] 1.5 Test the single law argument read, the imaginary check, the printer keys, and the declarations of an
      interaction after `set_params`, and the single search of the components of a vector

## 2. Verification

- [x] 2.1 Run the full test suite, `nox -s checks`, and the full gallery build
- [x] 2.2 Commit as a conventional `perf` commit
