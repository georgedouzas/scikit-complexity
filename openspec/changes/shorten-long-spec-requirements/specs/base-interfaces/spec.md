## REMOVED Requirements

### Requirement: Preparing validates first
**Reason**: Its text was longer than strict validation allows, so it is split into "Preparing checks settings first", and "Owners prepare what they own", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: General systems enter the core only when fields share them
**Reason**: Its text was longer than strict validation allows, so it is split into "The core holds only building-block systems", and "General systems are named after their mathematics", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: Preparing checks settings first
`prepare` SHALL check the settings of an object, and the specs it owns, at the start of `_prepare`, before the object
derives anything or sets any attribute ending in `_`, raising the error that names the component and the argument at
fault. A bad setting SHALL be reported before a missing or wrong context.

#### Scenario: An invalid setting without a context
- **WHEN** a user prepares a compiler that has an invalid setting and passes no system
- **THEN** the error names the setting, not the missing system

#### Scenario: Changing a setting
- **WHEN** a user prepares an object, sets a parameter to an invalid value with `set_params`, and prepares it again
- **THEN** the second `prepare` raises an error that names the parameter

#### Scenario: Removed names
- **WHEN** a user lists the attributes of `BaseConfig`, `BaseSpec`, and `BaseComponent`, and the names in
  `skcomplex.core.errors`
- **THEN** none has `check`, `BaseConfig` and `BaseComponent` have no `_check` and no `_validated`, `BaseSpec` has no
  `prepare` and no `run`, and `NotCheckedError` does not exist

### Requirement: The core holds only building-block systems
The core SHALL hold only the systems that are building blocks: `BaseSystem`, the base of every system, and
`System`, the composite of elements, interactions, and nested systems that the engine flattens. A general
system that builds a `System` from core components, such as `ReactionNetworkSystem`, is a recipe. It SHALL live in a
subpackage of `skcomplex.systems.general` when systems of two fields share its structure, or in the `common` package of
one field otherwise.

#### Scenario: Import a general system
- **WHEN** a user imports `ReactionNetworkSystem` from `skcomplex.systems.general.reactions`
- **THEN** the import succeeds, and the class is a subclass of `BaseSystem` from `skcomplex.core.systems`

#### Scenario: The core holds no general system
- **WHEN** a user lists `skcomplex.core.systems`
- **THEN** it exports `BaseSystem` and `System`, and importing `ReactionNetworkSystem` from it
  fails with `ImportError`

### Requirement: Owners prepare what they own
An owner SHALL prepare the components it owns, and SHALL call `_check` on the specs it reads. A composite that fails on
one component MAY leave earlier components prepared, and preparing again SHALL replace their attributes.

#### Scenario: A bad spec fails at prepare
- **WHEN** a user builds a system with an interaction that holds an invalid spec, and simulates it
- **THEN** building succeeds, and preparing raises an error that names the interaction and the argument, before the
  interaction sets any attribute ending in `_`

### Requirement: General systems are named after their mathematics
A general system SHALL be named after its mathematics, never after a field quantity. A ready-made system SHALL subclass
only `BaseSystem`, general systems of `skcomplex.systems.general`, or systems of its own field.

#### Scenario: Shared structure
- **WHEN** an epidemic model and a chemical kinetics model both build species and reactions with product propensities
- **THEN** both subclass `ReactionNetworkSystem` of `skcomplex.systems.general.reactions`, and neither imports the
  other's field
