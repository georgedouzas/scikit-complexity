## ADDED Requirements

### Requirement: Every driver of Charbonneau's traffic system brakes at random
Every step, `CharbonneauTrafficSystem` SHALL make each driver brake by the braking independently with the
probability `probability`, whatever the distance to the car ahead, after the speed rule and before the cars move.
The random braking SHALL also offer the former rule, one random driver with the probability, as an explicit mode.

#### Scenario: Crowded road jams
- **WHEN** `CharbonneauTrafficSystem(n_cars=100, probability=0.1, random_state=1)` runs until 3000
- **THEN** the mean speed of the cars over frames 2000 to 3000 is below 9.5, where the former rule gave 9.994

#### Scenario: No braking without probability
- **WHEN** the system runs with `probability=0` until every car has had time to accelerate
- **THEN** the cars never pass each other, and the cars with a free road ahead drive at the speed limit

#### Scenario: Former rule on request
- **WHEN** the random braking runs in the mode of one random driver per step with the setting of the issue
- **THEN** the mean speed over frames 2000 to 3000 is above 9.9

#### Scenario: Braking events per step
- **WHEN** a road of 200 cars runs for 1000 steps with `probability=0.1`
- **THEN** the mean number of drivers braking at random per step lies within 2 of 20

### Requirement: Charbonneau's traffic system scales to long roads
A step of `CharbonneauTrafficSystem` SHALL cost no more than `O(N log N)` in the number of cars `N`, so a road of 300
cars runs 5000 steps in under 60 s on a laptop, and its cars SHALL keep their order and the gap to the car ahead.

#### Scenario: Long run
- **WHEN** `CharbonneauTrafficSystem(n_cars=300, random_state=0)` runs until 5000
- **THEN** the run takes under 60 s, and at every frame the positions sorted by rank grow by at least the gap 1

### Requirement: The delayed car following system has an undelayed limit
`DelayedCarFollowingSystem` and its following interaction SHALL accept the reaction time `T = 0`, which gives the
undelayed Gazis-Herman-Rothery model as an ordinary differential system, and SHALL reject a negative reaction time.

#### Scenario: Zero reaction time
- **WHEN** `DelayedCarFollowingSystem(n_cars=3, T=0.0)` is prepared and runs until 20
- **THEN** no error is raised, and the trajectory matches the same chain with a reaction time of 1e-3 within 1e-2

#### Scenario: Negative reaction time
- **WHEN** `DelayedCarFollowingSystem(n_cars=3, T=-1.0)` is prepared
- **THEN** a `ValidationError` states that `T` lies outside `[0, +oo)`
