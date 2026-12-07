## ADDED Requirements

### Requirement: Cyclic hypercycles document their long-time behaviour
The documentation of `HypercyclesSystem` SHALL state that in the cyclic topology the interior fixed point is stable up
to four members, and that from five members it is a saddle when the growth rates are equal (`alpha = 0`), with all
members oscillating on a stable limit cycle without dying out, while with growth rates that differ (`alpha > 0`) some
members can die out and the others settle at a fixed point.

#### Scenario: Equal rates oscillate
- **WHEN** `HypercyclesSystem` runs with 5 molecules, `alpha = 0`, and `omega = 1` from the uniform state perturbed by
  `+0.02` on the first and `-0.02` on the second member until 3000
- **THEN** over the second half of the run every member stays above 1e-4 and oscillates with a range above 0.5

#### Scenario: Unequal rates settle
- **WHEN** the same run uses `alpha = 0.1`
- **THEN** some member falls below 1e-3 and every member is stationary within 1e-6 over the last tenth of the run

#### Scenario: Docstring names both regimes
- **WHEN** a user reads the docstring of `HypercyclesSystem`
- **THEN** it states the saddle with leading real part `omega cos(2 pi / n) / n` and the limit cycle for `alpha = 0`,
  and the extinction of some members for `alpha > 0`
