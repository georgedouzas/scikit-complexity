## ADDED Requirements

### Requirement: Ready-made systems are public classes of their subfield
Every ready-made system SHALL be a public class of its subfield package, imported as
`from skcomplex.systems.<field>.<subfield> import <Name>System`, SHALL carry its field, topics, and references, and
SHALL take its observables and invariants as the defaults of its parameters `observables` and `invariants`. It SHALL
keep no default horizon.

#### Scenario: Direct use
- **WHEN** a user runs `SIRSystem().prepare().simulate(horizon=100)` after
  `from skcomplex.systems.biology.epidemiology import SIRSystem`
- **THEN** the run ends at time 100 and uses the class's solver and observables

#### Scenario: No default run
- **WHEN** a reader opens the docstring of a ready-made system
- **THEN** it states no end time or frame spacing that `simulate` uses by default

## REMOVED Requirements

### Requirement: Ready-made systems are imported from their subfield
**Reason**: Replaced by "Ready-made systems are public classes of their subfield", which keeps no tuned horizon.
**Migration**: Pass `horizon` to `simulate`.
