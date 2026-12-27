## RENAMED Requirements

- FROM: `### Requirement: State and parameters are addressed by path`
- TO: `### Requirement: State and constants are addressed by path`

- FROM: `### Requirement: Parameters stay symbolic until run time`
- TO: `### Requirement: Constants stay symbolic until run time`

## MODIFIED Requirements

### Requirement: State and constants are addressed by path
The compiled problem SHALL give every state variable and constant a unique dotted name built from its element or
interaction path, and SHALL map each name to its position in the flat state or constant vector.

#### Scenario: Name of a nested state
- **WHEN** the element `rabbits` inside the subsystem `meadow` has the state `n`
- **THEN** the problem names that state `meadow/rabbits.n`

### Requirement: Constants stay symbolic until run time
The compiled numeric functions SHALL take the constant vector as an argument, so changing a constant value does not
require compiling again.

#### Scenario: Same problem with new parameters
- **WHEN** the drift function of a compiled problem is evaluated twice with two constant vectors
- **THEN** the two results reflect the two constant values
