## MODIFIED Requirements

### Requirement: Sampling accepts an infinite intensity
The intensity of a sampled `StaticLaw` objective SHALL take an infinite value, the zero temperature of the sampling
interactions of physics, at which the Metropolis rule of `MetropolisSolver` accepts a move only when the objective does
not grow.

#### Scenario: Zero temperature on a local energy
- **WHEN** an Ising energy on a lattice is sampled at temperature zero
- **THEN** the total energy never increases from one frame to the next

### Requirement: Drives read the step they run in
A `DynamicLaw` with `update_params={'arrays': True}` SHALL pass the time of the step to an `update` function that
names `time` in its signature, so an array update can set a state to member `k` of an ensemble at step `k`.

#### Scenario: Replay of an ensemble
- **WHEN** an array update sets the positions of a 20-site chain to member `min(time, 37)` of an ensemble of 38
  members, and the system runs to time 40
- **THEN** the positions at frame 10 are member 10, and the positions at frame 40 are member 37

### Requirement: Sequence sampling takes a row score
The biology `SequenceSamplingInteraction`, an `Interaction` in `skcomplex.systems.biology.common.sequences`, SHALL take
as its objective a function of the values of one row of a lattice state along its last axis and the target's
parameters that returns one number. It SHALL return a `DynamicLaw` with `update_params={'arrays': True}`.

#### Scenario: Domain-agnostic score
- **WHEN** a binary row of length 20 is scored by its number of ones at temperature zero, with one proposal per unit of
  time and a move that flips one random site
- **THEN** the score never increases, and it reaches 0 before time 2000 in more than 99 of 100 seeds
