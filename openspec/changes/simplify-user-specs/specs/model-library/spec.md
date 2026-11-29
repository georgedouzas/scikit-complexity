## MODIFIED Requirements

### Requirement: Specific realizations live in the system library
The library SHALL hold every specific realization of a core primitive or a general analysis, and every recipe, in its
own private module of the system package that uses it, next to the system definitions, exported from that package. A
realization that several packages of one field share SHALL live in `skcomplex.systems.<field>.common`, grouped in family
packages such as `particles`, `oscillators`, `excitable`, or `forecasting`, with no loose modules beside the families,
and only that field's packages import it. A realization that several fields share SHALL live in a concept subpackage of
`skcomplex.systems.general`. A realization SHALL be a subclass of a general core class, even a pure renaming, and no
field SHALL define the same realization twice. A field whose packages share no code SHALL have no `common` package. A
system class whose mechanism the core provides SHALL use the core class and keep only what is its own.

#### Scenario: Order book from the library
- **WHEN** the finance systems build their order book, and an engineering system pairs riders with cars
- **THEN** both use `MatchingInteraction` of `skcomplex.systems.general.matching`, the order book binds it to bids,
  asks, money, and goods with `rule='continuous'`, and the earlier of two same-limit sell orders trades first

#### Scenario: Potential from the library
- **WHEN** a user imports the Lennard-Jones potential from `skcomplex.systems.physics.common.particles`
- **THEN** it is a realization built on the core `PairInteraction`, and the existing LAMMPS agreement tests pass with it

#### Scenario: Realization of one package
- **WHEN** only the climate systems use `early_warning`
- **THEN** it lives in `skcomplex.systems.physics.climate`

#### Scenario: No copy across fields
- **WHEN** the ecology meadow and the economics commons systems are built
- **THEN** both build foraging and regrowth from the core `TransferInteraction` and `MapInteraction` and from
  `BirthDeathInteraction` of `skcomplex.systems.general.agents`
