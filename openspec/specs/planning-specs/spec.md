# planning-specs Specification

## Purpose

Keeps the main specs readable and valid, so their strict validation can serve as a gate.

## Requirements

### Requirement: The main specs pass strict validation
Every main spec SHALL pass `openspec validate --specs --strict`, and the checks of the repository SHALL run that
validation, so a requirement longer than the limit fails when it is written.

#### Scenario: Validating the specs
- **WHEN** a maintainer runs `openspec validate --specs --strict`
- **THEN** every spec passes

#### Scenario: A long requirement in a change
- **WHEN** a change adds a requirement whose text is longer than 500 characters
- **THEN** the checks fail and name the spec and the requirement
