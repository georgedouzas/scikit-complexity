## Context

`HypercyclesSystem` in `src/skcomplex/systems/biology/evolution/_prebiotic.py` builds one group `soup` of `molecules`
members and one `CatalysisInteraction` with growth rates `lambda_i = alpha i`, `i = 1 ... n`, and a cyclic or complete
catalysis matrix. Its docstring says that up to four molecules the cycle keeps all of them at a fixed point and that
from five some die out and the others settle at a fixed point. The second claim holds only for `alpha > 0` (see
proposal.md - Why, with the reproduction).

## Goals / Non-Goals

**Goals:**
- A docstring that is correct for `alpha = 0` and for `alpha > 0`, with the eigenvalue that makes the interior fixed
  point unstable.
- A test that checks the two regimes the docstring now names.

**Non-Goals:**
- Changing the dynamics, the defaults (`alpha = 0.1`), or the complete topology's description.
- A general theory of which members die out for `alpha > 0`. The docstring says that some can, not which.

## Decisions

- **Docstring wording.** The cyclic paragraph becomes, in the house style: "In a `'cycle'`, every molecule catalyses
  the next one. Up to four molecules the interior fixed point is stable. From five, with equal rates (`alpha = 0`), the
  interior fixed point `x_i = 1 / n` is a saddle whose leading eigenvalue has real part `omega cos(2 pi / n) / n`, and
  all molecules oscillate on a stable limit cycle without dying out. Rates that differ (`alpha > 0`) can break the
  cycle: with `alpha = 0.1` five molecules lose one member and the others settle at a fixed point, while six with
  `alpha = 0.01` keep oscillating." The complete-network sentence stays. A run during implementation showed that
  `alpha > 0` alone does not decide the outcome: six molecules with `alpha = 0.01`, the gallery's setting, still
  oscillate at `t = 20000`, every member returning to above `0.84`, so the docstring says that differing rates can
  break the cycle and gives one case of each, instead of saying that they always do.
- **The eigenvalue is stated, not derived.** For `alpha = 0` the Jacobian of the cyclic hypercycle at `1 / n`
  restricted to the simplex is a circulant matrix with eigenvalues `(omega / n) exp(2 pi i k / n)`, `k = 1 ... n - 1`.
  The docstring gives the result, the test checks its sign through the behaviour, and Eigen and Schuster 1977 stays the
  reference.
- **Test by simulation, not by linearization.** The test simulates five members from the slightly perturbed uniform
  state of the issue until 3000 and reads the second half. A test of the eigenvalue through `stability` would test the
  analysis, not the documented claim, and the oscillation is the claim. Alternative considered: checking the Jacobian
  numerically, rejected as it does not show that no member dies out.

## Risks / Trade-offs

- [The run until 3000 is slow] → The trajectory has 6000 frames of five members, a fraction of a second. If it is
  slow on the Numba backend's first compile, the test reuses the module's existing fixtures.
- [For `alpha > 0` the members that die out depend on `alpha` and `n`] → The test checks only that some member falls
  below `1e-3` and the rest are stationary, not which member.

## Migration Plan

None. Documentation and a test only.
