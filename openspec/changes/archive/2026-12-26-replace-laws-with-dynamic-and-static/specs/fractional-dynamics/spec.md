## MODIFIED Requirements

### Requirement: States take fractional orders
A state SHALL accept an order `0 < α < 1`, and the `rate` of the `DynamicLaw`s that target it SHALL declare that its
Caputo derivative of order `α` equals the sum of their expressions. Order 1 SHALL give the ordinary rate of change,
and no law SHALL be specific to fractional states.

#### Scenario: Order one
- **WHEN** a fractional relaxation runs with order 1
- **THEN** its trajectory matches the exponential decay within the solver tolerance

#### Scenario: Rate law on a fractional state
- **WHEN** an element declares `x` with `state(order=0.6)` and the law `DynamicLaw(target=x, rate=-x)`
- **THEN** the system compiles to the fractional form without any fractional law
