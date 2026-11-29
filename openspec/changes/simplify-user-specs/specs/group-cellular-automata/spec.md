## MODIFIED Requirements

### Requirement: Linear automata are decided algebraically
A linear automaton SHALL be a `LocalRuleLaw` whose rule is linear, an `UpdateLaw` with `rule='linear'` whose
coefficients are a group-ring element whose invertibility and surjectivity `automaton` decides algebraically, with its matrix and its Laurent polynomial as the kinds `'matrix'` and
`'polynomial'`.

#### Scenario: Laplacian over a finite field
- **WHEN** a user checks the discrete Laplacian on the cycle of length 5 over the field with 2 elements
- **THEN** the answer matches the invertibility of the corresponding circulant matrix
