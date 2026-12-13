## ADDED Requirements

### Requirement: Gallery examples run at the spacing they assume
Every gallery example SHALL run its systems at the frame spacing that its text, its figures, and its recording assume,
by stating its grid whenever that spacing differs from the default spacing of a bare horizon.

#### Scenario: An example that needs a fine step
- **WHEN** an example plots a quantity that needs frames 0.05 apart over 300 time units
- **THEN** it passes an explicit grid of that spacing, not the bare horizon 300
