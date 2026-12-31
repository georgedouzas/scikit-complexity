# agent-based-modeling Specification

## Purpose

Lets a user describe agent-based systems, whose agents follow rules written as code on grids, networks, or continuous
spaces and are born and die during a run, and run them or any existing Mesa system with the framework's runtime.

## Requirements

### Requirement: Rules describe agent behaviour
An agent type SHALL describe its behaviour with rule laws, Python functions that update one agent with access to its
own state, its neighbours, and the system, and a system with rule laws SHALL compile to the agent-based form.

#### Scenario: Agent form inferred
- **WHEN** a system contains only agent groups with rule laws
- **THEN** the compiled problem has the agent-based form

#### Scenario: Rules mixed with rates
- **WHEN** a system contains rule laws and rate laws
- **THEN** compiling raises the existing named error that lists the law kinds and the supported combinations

### Requirement: Agents are born and removed during a run
A rule SHALL be able to create agents of any agent type and remove agents, and frames SHALL report the agents alive at
that frame.

#### Scenario: Population grows
- **WHEN** a rule creates one offspring per agent per step for three steps starting from 10 agents
- **THEN** the frames report 10, 20, 40, and 80 agents

### Requirement: Agents live on grids, networks, and continuous spaces
Agent groups SHALL be placed on a grid with Moore or von Neumann neighbourhoods, on a network, or in a continuous
space, and rules SHALL query the neighbours of an agent in its space.

#### Scenario: Grid neighbours
- **WHEN** an agent in the middle of a 10 by 10 Moore grid asks for its neighbouring cells
- **THEN** it receives the 8 surrounding cells

### Requirement: Agent systems run on Mesa
An agent system SHALL be an ordinary system: elements with rule laws, in fixed or variable groups, under discrete time,
on a space. Mesa SHALL be the backend that executes discrete-time systems with rule laws, selected and validated like
any other backend. It SHALL advance one Mesa step per unit of time, activate agents by the schedule of the system's
time with a seed that makes runs reproducible, and advance Mesa's clock so that rules read the time `k` during the
step that produces frame `k`.

#### Scenario: Reproducible run
- **WHEN** the same agent system is simulated twice on the Mesa backend with random state 0
- **THEN** the two trajectories are equal

#### Scenario: Rules read the system time
- **WHEN** a rule stores `system.time` in a state of its agent at every step of a run until time 3
- **THEN** the state is 1, 2, and 3 in the frames at times 1, 2, and 3, not 0

#### Scenario: No agent-specific system class
- **WHEN** a user builds an agent system
- **THEN** they use `System` with update laws, which step in discrete time, and the core has no class of a Mesa
  system or of an agent type

### Requirement: Agents are the members that run or receive rules
The agents SHALL be the members of variable groups and of the elements and groups whose own laws include rules. In a
system with rules, a group whose element type has no laws of its own SHALL be a passive agent that rules read and
change, unless an interaction whose laws are not rules binds it. Single elements and groups on the parts of a space
SHALL never be passive agents.

#### Scenario: Passive agents
- **WHEN** a group of stalls without laws shares a system with shoppers whose rules buy from the stalls
- **THEN** the stalls are agents that the shoppers' rules read and change

### Requirement: Agent names avoid the names Mesa reads
The states and constants of agents SHALL NOT take the names of the agent view or of the attributes Mesa reads from
agents, and compiling a system SHALL report any that do.

#### Scenario: Reserved names
- **WHEN** an agent element declares a state named like an attribute Mesa reads from agents, such as `unique_id`
- **THEN** compiling the system raises an error that names the state and the reserved name

### Requirement: Only variable groups change size
Rules SHALL create and remove members of variable groups only, so a group keeps its size unless it is declared with
`variable=True`.

#### Scenario: Fixed groups keep their size
- **WHEN** a rule creates a member of a group that is not variable
- **THEN** the run raises an error that suggests declaring the group with `variable=True`

### Requirement: Agent trajectories hold changing populations
A trajectory of an agent-based run SHALL return system reporters as arrays and agent variables per frame as arrays whose
length is the number of agents alive at that frame, with their agent ids.

#### Scenario: Wealth per agent
- **WHEN** a user asks the trajectory of a wealth system for the agent variable `wealth` at frame 5
- **THEN** it returns one value per agent alive at frame 5 with the matching agent ids

### Requirement: Rules read their owner's constants and groups
A rule SHALL receive a system view scoped to the interaction or agent group that owns it, from which it reads the
owner's constants by name and the agents of a group by the label argument that names it or by relative path, so the rule
works unchanged when its system is nested in another, and an agent view SHALL report its group's label as well as its
path.

#### Scenario: Parameter of a nested interaction
- **WHEN** an interaction with the constant `threshold` sits in the subsystem `farm` and its rule reads
  `system.get_constant('threshold')`
- **THEN** the rule gets the value of `farm/herding.threshold`, also after a live update of that constant

#### Scenario: Group by label argument
- **WHEN** an interaction takes the label argument `pasture` set to the group `farm/patches` and its rule reads
  `system.get_agents('pasture')`
- **THEN** the rule gets the agents of `farm/patches`

#### Scenario: Unknown name
- **WHEN** a rule reads `system.get_agents('meadow')` and no label argument, relative group, or absolute group has that
  name
- **THEN** a named simulation error is raised that lists the owner's label arguments and the available groups

#### Scenario: Group label
- **WHEN** a rule reads `group_label` of an agent of the group `farm/cows`
- **THEN** it gets `cows`, and `group` still gives `farm/cows`

### Requirement: Agent interactions read several groups
An interaction whose laws are agent rules SHALL read any number of agent groups, whatever their sizes.

#### Scenario: Two agent groups
- **WHEN** an interaction takes the label arguments `women` and `premises` set to two agent groups of 42 and 43 agents
- **THEN** the system compiles to the agent-based form and the rule reads both groups through those arguments

### Requirement: Rules read the space geometry
The system view SHALL report the extent of the agent space per axis and whether it wraps, and an agent view SHALL return
the displacement and the distance to another agent or a location, the shortest image on a torus and the hop count on a
network.

#### Scenario: Grid dimensions
- **WHEN** a rule of an agent system on a 30 by 20 toroidal grid reads the system's dimensions and torus flag
- **THEN** it gets `(30, 20)` and true

#### Scenario: Displacement across the seam
- **WHEN** an agent at x = 99 asks its displacement to an agent at x = 1, both at y = 0.5, in a toroidal continuous
  space 100 wide
- **THEN** it gets `(2.0, 0.0)` and the distance 2

#### Scenario: Network distance
- **WHEN** an agent on node 0 of a path graph asks its distance to an agent on node 3
- **THEN** it gets 3, and asking its displacement raises a named space error

### Requirement: Agent states do not shadow Mesa attributes
An agent type SHALL raise a named label error when it is defined with a state named after an
attribute that Mesa or the Mesa backend reads from agents, which are `position`, `pos`, `cell`, `unique_id`, and
`system`. The error SHALL name the attribute and the agent type.

#### Scenario: State named position
- **WHEN** a user defines an agent type with a scalar state named `position`
- **THEN** a named label error is raised when the type is defined, which names `position`, and no run fails later
  with a `TypeError`

### Requirement: Steps run ordered phases
The named phases of the agent solver SHALL run in order in every step. Each phase SHALL have its
own rules, an activation policy (random, sequential, simultaneous, or by type), and an optional number of repeated
rounds. Rules without a phase SHALL run in the phase `'default'`, first unless a phase of that name is listed.

#### Scenario: Offer before acceptance
- **WHEN** employers make wage offers in one phase and workers accept the best offer in the next
- **THEN** every acceptance in a step refers to an offer made earlier in the same step

#### Scenario: Simultaneous imitation
- **WHEN** agents on a lattice copy their best neighbour's strategy in a simultaneous phase
- **THEN** every agent reads its neighbours' strategies from the start of the phase

#### Scenario: Phases as a time schedule
- **WHEN** a system runs on `MesaSolver(phases={'produce': {}, 'trade': {}, 'consume': {}})`
- **THEN** every step runs the rules of `produce`, then `trade`, then `consume`

### Requirement: Agent states take object values
An agent state SHALL be able to hold a hashable object, such as a tuple, a string, or a frozen set, and the run SHALL
keep it in snapshots, count it in compositions, and record it in observable histories.

#### Scenario: Queue of orders
- **WHEN** an agent state holds a tuple of pending order identifiers that rules append to and pop from
- **THEN** each snapshot keeps the tuples as they were, and the composition counts agents by tuple

#### Scenario: Analysis of an object state
- **WHEN** an analysis that needs numbers reads an object state
- **THEN** it raises an error naming the state and saying it holds objects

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
