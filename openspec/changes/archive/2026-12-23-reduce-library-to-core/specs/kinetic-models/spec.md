## MODIFIED Requirements

### Requirement: Moments are reductions
The core SHALL provide the density, mean, variance, and higher moments of a distribution as reduction expressions,
readable inside laws and usable as observables of simulations.

#### Scenario: Mean activity
- **WHEN** a simulation records the mean activity moment of a distribution
- **THEN** it returns the activity-weighted sum divided by the density at every frame
