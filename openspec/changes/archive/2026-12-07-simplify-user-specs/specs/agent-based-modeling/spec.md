## MODIFIED Requirements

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
