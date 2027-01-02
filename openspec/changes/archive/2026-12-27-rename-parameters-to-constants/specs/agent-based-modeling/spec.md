## RENAMED Requirements

- FROM: `### Requirement: Rules read their owner's parameters and roles`
- TO: `### Requirement: Rules read their owner's constants and roles`

- FROM: `### Requirement: Rules set a parameter per member of one agent`
- TO: `### Requirement: Rules set a constant per member of one agent`

## MODIFIED Requirements

### Requirement: Agent names avoid the names Mesa reads
The states and constants of agents SHALL NOT take the names of the agent view or of the attributes Mesa reads from
agents, and compiling a system SHALL report any that do.

#### Scenario: Reserved names
- **WHEN** an agent element declares a state named like an attribute Mesa reads from agents, such as `unique_id`
- **THEN** compiling the system raises an error that names the state and the reserved name

### Requirement: Rules read their owner's constants and roles
A rule SHALL receive a system view scoped to the interaction or agent group that owns it, from which it reads the
owner's constants by name and the agents of a group by role or by relative path, so the rule works unchanged when its
system is nested in another, and an agent view SHALL report its group's label as well as its path.

#### Scenario: Parameter of a nested interaction
- **WHEN** an interaction with the constant `threshold` sits in the subsystem `farm` and its rule reads
  `system.constant('threshold')`
- **THEN** the rule gets the value of `farm/herding.threshold`, also after a live update of that constant

#### Scenario: Group by role
- **WHEN** an interaction binds its role `pasture` to the group `farm/patches` and its rule reads
  `system.agents('pasture')`
- **THEN** the rule gets the agents of `farm/patches`

#### Scenario: Unknown name
- **WHEN** a rule reads `system.agents('meadow')` and no role, relative group, or absolute group has that name
- **THEN** a named simulation error is raised that lists the owner's roles and the available groups

#### Scenario: Group label
- **WHEN** a rule reads `group_label` of an agent of the group `farm/cows`
- **THEN** it gets `cows`, and `group` still gives `farm/cows`

### Requirement: Rules set a constant per member of one agent
The system view SHALL set the value of one agent of a constant per member during a run, given the agent, as it reads
that value given the agent, and the trajectory SHALL record the changed value. Setting a value per member for an agent
created during the run SHALL raise a named simulation error.

#### Scenario: New trait of a renewed agent
- **WHEN** a rule renews a dying forager in place and sets `foraging.vision` of that forager to 4
- **THEN** the forager reads its vision as 4 from the next step, and the other foragers keep theirs

#### Scenario: Agent created during the run
- **WHEN** a rule sets a constant per member of an agent created during the run
- **THEN** a `SimulationError` states that the agent has no entry among the starting members of its group
