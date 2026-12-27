## RENAMED Requirements

- FROM: `### Requirement: Subclasses name their own parameters`
- TO: `### Requirement: Subclasses name their own constants`

## MODIFIED Requirements

### Requirement: Subclasses name their own constants
A subclass of a general interaction SHALL be able to name each constant the general class reads, or fix its value
without declaring it as a constant.

#### Scenario: Renamed probability
- **WHEN** a movement subclass calls its move probability `boldness`
- **THEN** the movement reads `boldness`, and the subclass need not declare `probability`

#### Scenario: Fixed value
- **WHEN** a movement subclass fixes its probability to 1 without declaring a constant
- **THEN** every agent moves at every step
