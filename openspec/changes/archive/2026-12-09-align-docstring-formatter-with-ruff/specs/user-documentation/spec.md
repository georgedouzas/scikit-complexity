## ADDED Requirements

### Requirement: Formatting keeps docstring summaries on one line
The formatting of the repository SHALL never move part of a docstring summary onto a second line, so a formatted
source never fails the docstring checks because of the formatting.

#### Scenario: A summary longer than the line
- **WHEN** the formatting session runs on a module whose docstring summary is longer than the line
- **THEN** the summary stays on one line, and the checks name the module and the line of the long summary
