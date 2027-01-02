## MODIFIED Requirements

### Requirement: Relaxation towards the maximum-entropy equilibrium conserves moments
`maximum_entropy` SHALL return the density on the class axes with the largest entropy whose discrete moments up to its
order equal those of the expression at every position, so an `Interaction` with the `DynamicLaw` of
`rate=(equilibrium - f) / time` towards it conserves those moments to round-off.

#### Scenario: Conservation under BGK
- **WHEN** a spatially uniform field starting from two separated Maxwellians relaxes towards its maximum-entropy
  equilibrium for 50 relaxation times
- **THEN** the density, momentum, and energy stay constant within 1e-12 relative error, the field converges to the
  Maxwellian with those moments, and the discrete entropy `-Σ f log f` never decreases
