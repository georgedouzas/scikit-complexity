## ADDED Requirements

### Requirement: Propulsion and flocking hold their parameters per member
The target speed propulsion SHALL hold its strength, target speed, and noise amplitude per member, and the velocity
flocking SHALL hold its strength per member, each as one number for every member or one value per member. Every
member SHALL relax to its own target speed, feel its own noise, and flock with its own strength.

#### Scenario: Own target speed
- **WHEN** three isolated agents without noise or flocking have the target speeds 0, 0.02, and 0.05
- **THEN** after 2 time units their speeds are 0, 0.02, and 0.05 within 1e-3 relative, or 1e-6 absolute for 0

#### Scenario: Own noise
- **WHEN** two isolated agents start at rest with the noise amplitudes 0 and 1 and the target speed 0
- **THEN** the first stays at rest and the second has a nonzero speed after one step

#### Scenario: Own flocking strength
- **WHEN** two neighbouring agents have the flocking strengths 1 and 0
- **THEN** only the first agent turns towards the velocity of the other

### Requirement: Active and passive flocking has a second population
`ActivePassiveFlockingSystem` SHALL take the flocking strength, target speed, noise, and propulsion strength of its
second population, the members after the first `n_active`, with defaults that give section 10.4 of Charbonneau
(2017), and SHALL keep its observables for the first population and the mean distances of both.

#### Scenario: Defaults unchanged
- **WHEN** the system runs with its defaults and a seed
- **THEN** its trajectory equals the trajectory of the same seed before the second population was added, within
  1e-10

#### Scenario: Panicked crowd
- **WHEN** the system runs with the calm agents `(alpha, v0, eta) = (1, 0.02, 0.1)` and 10 percent panicked agents
  `(0.1, 0.05, 10)` as its second population
- **THEN** the panicked agents keep a mean speed above the calm agents' and their noise moves them while isolated

#### Scenario: Passive agents flock when asked
- **WHEN** 114 agents, 57 of them in the second population, run with the second population given the parameters of
  the first
- **THEN** the trajectory equals the run of 114 active agents with the same seed within 1e-10, whose polarization
  rises above 0.9

#### Scenario: Only the second population
- **WHEN** `n_active` is 0 and the second population has a nonzero target speed
- **THEN** the system runs, its mean distance within the first population is 0, and its polarization is 0
