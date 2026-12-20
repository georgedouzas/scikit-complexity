## MODIFIED Requirements

### Requirement: Injectivity and surjectivity are decided on finite universes
`automaton` SHALL take a `System` with an `Interaction` whose `DynamicLaw` has a `neighborhood` in its `update_params`
as its source, and SHALL decide injectivity, surjectivity, and pre-injectivity of the automaton on finite quotients and
windows, find Garden of Eden patterns, and find the inverse of a reversible automaton.

#### Scenario: Life has a Garden of Eden
- **WHEN** a user checks the Game of Life on a 6 × 6 torus
- **THEN** it is reported not surjective, with a configuration that has no preimage

#### Scenario: Reversible rule
- **WHEN** a user asks for the inverse of the elementary shift automaton
- **THEN** the result is the shift in the opposite direction, and their composition is the identity

### Requirement: Linear automata are decided algebraically
A linear automaton SHALL be a `DynamicLaw` with a `neighborhood` and `rule='linear'` in its `update_params`, whose
coefficients are a group-ring element whose invertibility and surjectivity `automaton` decides algebraically, with its
matrix and its Laurent polynomial as the kinds `'matrix'` and `'polynomial'`.

#### Scenario: Laplacian over a finite field
- **WHEN** a user checks the discrete Laplacian on the cycle of length 5 over the field with 2 elements
- **THEN** the answer matches the invertibility of the corresponding circulant matrix

### Requirement: A cellular automaton is a system
A cellular automaton SHALL be a `System` with an `Interaction` whose `DynamicLaw` has a `neighborhood` in its
`update_params`, and no class SHALL duplicate it. A `simulate` run of the system until 1 SHALL be one step of the map on
configurations, and several steps SHALL be a loop over such runs or one `simulate` run of the system.

#### Scenario: A step and a run agree
- **WHEN** a user simulates the system of a shift until 1 twice, the second run from the last frame of the first, and
  simulates the system of the same rule from that configuration until 2
- **THEN** the last frame of the simulation equals the result of the loop

#### Scenario: No class for an automaton
- **WHEN** a user lists the public names of `skcomplex`
- **THEN** none is a class of an automaton, of a linear automaton, or of a subshift
