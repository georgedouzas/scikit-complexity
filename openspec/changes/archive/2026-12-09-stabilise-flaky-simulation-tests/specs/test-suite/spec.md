## ADDED Requirements

### Requirement: Tests of stochastic outcomes are seeded
A test that asserts the outcome of a stochastic run SHALL fix the seed of that run, and SHALL pass on every run of the
suite, in any order and under any number of workers.

#### Scenario: A full run under workers
- **WHEN** the suite runs with `-n 6` ten times in a row
- **THEN** none of the stochastic tests fails

#### Scenario: An unseeded stochastic test
- **WHEN** a test simulates a stochastic system without a `random_state`
- **THEN** the convention check names the test and the line
