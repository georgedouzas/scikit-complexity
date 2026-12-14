## MODIFIED Requirements

### Requirement: Every analysis works in the default install
Every analysis SHALL be listed and importable in the core install, those backed by a copyleft library included. An
analysis kind whose library sits in the `analysis` extra, or in another extra, SHALL run when that extra is installed
and SHALL raise `MissingExtraError` naming the analysis and the extra when it is not. Every kind backed only by the
core libraries SHALL run in the core install.

#### Scenario: Default install
- **WHEN** a user lists the analyses of a jump path in the core install
- **THEN** the Markov state model is listed under the path kind

#### Scenario: Analysis extra installed
- **WHEN** a user with the `analysis` extra estimates a Markov state model from a jump path
- **THEN** the model is estimated from the path

#### Scenario: Analysis extra missing
- **WHEN** a user without the `analysis` extra estimates a Markov state model from a jump path
- **THEN** `MissingExtraError` names the analysis and the extra `analysis`
