## REMOVED Requirements

### Requirement: Elementary modes and extreme pathways are enumerated
**Reason**: Its text was longer than strict validation allows, so it is split into "Elementary modes are enumerated", and "Extreme pathways are the generators of the split cone", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: Elementary modes are enumerated
`elementary_modes` SHALL enumerate exactly, for the kind `'modes'`, the steady-state vectors of a program with
minimal support in which every irreversible variable runs in its declared direction. It SHALL take the directions from
the bounds at the initial values, and SHALL stop after a time limit with `EnumerationLimitError`.

#### Scenario: Toy network modes
- **WHEN** the elementary modes of Raman's toy network are enumerated and normalised to the uptake `b1`
- **THEN** there are exactly 2 modes, one through `v1` and one through `v2` and `v3`, both with `vbio = 1/12` and
  `v6 = 5/3`, and each satisfies every balance exactly

#### Scenario: Optimum as a combination of modes
- **WHEN** the optimum of the toy network, growth 50, is decomposed over its 2 modes by non-negative least squares
- **THEN** the residual is below 1e-9, and the growth equals 1000 divided by the ratio `v6 / vbio = 20` of both modes

#### Scenario: Domain-agnostic circulation
- **WHEN** a program has one balance per node and one irreversible variable per arc of the complete directed graph on 4
  nodes
- **THEN** its 20 elementary modes are the 20 simple cycles that NetworkX finds in that graph

#### Scenario: Knock-out removes modes
- **WHEN** the switch that gates `v1` is off
- **THEN** only the mode through `v2` and `v3` remains

#### Scenario: Non-zero balance
- **WHEN** a program whose balance of `A` has the right side 5 is enumerated
- **THEN** a named error names the balance and says that modes are defined at steady state

#### Scenario: Genome-scale network
- **WHEN** the elementary modes of the E. coli core system are enumerated with a limit of 5 s
- **THEN** the analysis raises `EnumerationLimitError` within 6 s

### Requirement: Extreme pathways are the generators of the split cone
For the kind `'pathways'`, `elementary_modes` SHALL enumerate exactly the generators of the cone with every reversible
internal variable split and each exchange kept as one variable, of either sign when it is reversible, none of which is
a non-negative combination of the others (Raman 2021, Section 9.8).

#### Scenario: Pathways and modes
- **WHEN** the extreme pathways and elementary modes of the toy network are computed
- **THEN** every pathway is a mode, every mode is a non-negative combination of pathways, and both sets hold the same 2
  vectors

#### Scenario: Figure 9.2 of Raman
- **WHEN** the elementary modes and extreme pathways of the network of Figure 9.2 of Raman (2021) are enumerated
- **THEN** there are 7 modes and 4 pathways, every pathway is a mode, and the pathways from `C` to `G` yield 1 and 2
