## Context

The failures appeared only in full runs with six workers. Running one test 50 times alone and 50 times beside the rest
of its folder separates a seed problem from an order problem.

## Decisions

- **Seed, do not loosen.** A test passes a fixed `random_state` to every stochastic run it asserts on. A tolerance is
  loosened only when the spread over 20 seeds shows the asserted value lies at its edge, and the new value is stated
  with that spread in the test's docstring.
- **A cause in the library is fixed there.** If a run differs between processes for the same seed, as when a system
  draws from a global generator, the system is fixed and the test stays strict.
