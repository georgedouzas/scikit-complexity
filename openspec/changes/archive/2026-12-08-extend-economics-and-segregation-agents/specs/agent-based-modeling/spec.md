## ADDED Requirements

### Requirement: Rules set a parameter per member of one agent
The system view SHALL set the value of one agent of a parameter per member during a run, given the agent, as it reads
that value given the agent, and the trajectory SHALL record the changed value. Setting a value per member for an agent
created during the run SHALL raise a named simulation error.

#### Scenario: New trait of a renewed agent
- **WHEN** a rule renews a dying forager in place and sets `foraging.vision` of that forager to 4
- **THEN** the forager reads its vision as 4 from the next step, and the other foragers keep theirs

#### Scenario: Agent created during the run
- **WHEN** a rule sets a parameter per member of an agent created during the run
- **THEN** a `SimulationError` states that the agent has no entry among the starting members of its group
