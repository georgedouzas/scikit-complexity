# Spec Delta

## ADDED Requirements

### Requirement: Learning prisoner's dilemma
The gallery SHALL provide `learning_prisoners_dilemma` in `docs/examples/social/cooperation`, two learners of the
iterated prisoner's dilemma with a memory of the last joint action and the payoffs of Foerster et al. (2018), as a
gallery script.

#### Scenario: Payoffs of the paper
- **WHEN** the players always cooperate, then always defect
- **THEN** each player receives -1 per step, then -2 per step

### Requirement: Multi-armed bandit
The gallery SHALL provide `multi_armed_bandit` in `docs/examples/computer_science/reinforcement_learning`, the 10-armed
testbed of Sutton and Barto (2018, sect. 2.3), with a learner by temporal differences and choice or by an online policy,
as a gallery script.

#### Scenario: Greedy and epsilon-greedy learners
- **WHEN** sample average learners with epsilon 0, 0.01, and 0.1 run 2000 tasks of 1000 steps, as a slow test
- **THEN** the greedy learner earns about 1 per step and picks the best arm in about one third of the tasks at the end,
  within 0.1 and 0.05, the best possible reward is about 1.54 within 0.05, and the learner with epsilon 0.1 picks the
  best arm at most 91% of the time plus the sampling error

### Requirement: Cliff walking
The gallery SHALL provide `cliff_walking` in `docs/examples/computer_science/reinforcement_learning`, the 4 by 12
gridworld of Sutton and Barto (2018, Example 6.6), with a SARSA or Q-learning learner, as a gallery script.

#### Scenario: Safe and optimal paths
- **WHEN** SARSA and Q-learning learners with epsilon 0.1 learn for 500 episodes with the same seed
- **THEN** the greedy path of Q-learning runs along the edge of the cliff in 13 moves, the greedy path of SARSA is
  longer and keeps away from the edge, and SARSA earns more per episode over the last 100 episodes

### Requirement: Members learn by temporal differences
`shared.general.agents` SHALL provide `TemporalDifferenceInteraction`, which moves the value of the last observation and
action of every member towards the target of Q-learning, SARSA, expected SARSA, or TD(0) after every step, as one
`DynamicLaw` update of the values of a group without a `schedule`, and as one rule of the whole system that walks the
agents with a `schedule`, as `ChoiceInteraction` does.

#### Scenario: Q-learning target
- **WHEN** a member with values `[[0, 0], [1, 3]]` acts 0 in state 0, receives 1, and moves to state 1, with rate 0.5
  and discount 0.9
- **THEN** its value of state 0 and action 0 becomes `0.5 * (1 + 0.9 * 3)`, 1.85, within 1e-12

#### Scenario: SARSA target
- **WHEN** a member with the same values acts 0 in state 0, receives 1, moves to state 1, and chooses action 0 there
  under `'sarsa'`
- **THEN** its value of state 0 and action 0 becomes `0.5 * (1 + 0.9 * 1)`, 0.95, within 1e-12

#### Scenario: Sample averages
- **WHEN** a stateless learner with `rate='average'` receives the rewards 1, 2, and 3 for one arm
- **THEN** the value of that arm is 2 within 1e-12

#### Scenario: Same values with and without a schedule
- **WHEN** a group of 10 Q-learners runs 50 steps with the same seed once without a schedule and once with the schedule
  `'synchronous'`
- **THEN** both runs hold the same tables of values within 1e-12

### Requirement: Members choose epsilon-greedily
`ChoiceInteraction` SHALL take the rule `'epsilon-greedy'`, which picks an option of largest utility with probability
`1 - epsilon` and a uniform option otherwise.

#### Scenario: Share of the best option
- **WHEN** 10000 members choose among 10 options with distinct utilities and epsilon 0.1
- **THEN** the share that picks the best option is within 0.01 of 0.91
