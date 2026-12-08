## ADDED Requirements

### Requirement: Tests build plain grids with one helper
A test that runs a system to an end time at a fixed step SHALL build that grid with the shared helper of the test
suite, so the number of frames and the last time are computed in one place.

#### Scenario: A run to an end time
- **WHEN** a test runs a system to the time 30 at the step 0.1
- **THEN** it passes the grid that the helper builds from 30 and 0.1, which ends at 30
