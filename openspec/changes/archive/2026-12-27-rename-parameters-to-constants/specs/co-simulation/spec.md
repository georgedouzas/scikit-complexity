## MODIFIED Requirements

### Requirement: One runtime covers every partition
A co-simulation SHALL produce frames, trajectories, live constant updates, reproducible random runs, and Rerun logs
with the same dotted names as a single-form simulation.

#### Scenario: Mixed trajectory
- **WHEN** a user asks the trajectory of a farmer and soil co-simulation for `land/soil.fertility` and the agent
  variable `village/farmers.wealth`
- **THEN** it returns the fertility per frame and the wealth per agent alive at each frame
