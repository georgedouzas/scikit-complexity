## MODIFIED Requirements

### Requirement: Co-simulated programs hold their values between synchronisation points
A program in a discrete-time nested system beside a sibling with rate laws SHALL solve at every synchronisation point,
and the sibling SHALL read its variables as inputs held until the next one, which is the static optimisation approach of
dynamic FBA.

#### Scenario: Static optimisation step
- **WHEN** biomass and substrate are co-simulated with held fluxes over one synchronisation interval
- **THEN** they match the closed-form update of Raman's Eqs. 9.8 and 9.9 within 1e-8 relative error

#### Scenario: Agreement with the direct approach
- **WHEN** the E. coli core batch culture of the gallery script
  `docs/examples/biology/systems_biology/plot_dynamic_fba.py` runs with the static optimisation approach and intervals
  0.1, 0.05, and 0.025 h
- **THEN** the biomass at 6 h approaches that of the direct approach, with an error that falls at least linearly with
  the interval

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
- **WHEN** the elementary modes of the E. coli core system of the gallery script
  `docs/examples/biology/systems_biology/plot_elementary_flux_modes.py` are enumerated with a limit of 5 s
- **THEN** the analysis raises `EnumerationLimitError` within 6 s

## REMOVED Requirements

### Requirement: The extra is optional and named
**Reason**: `cobra_measures` and the loaders of COBRApy, StrainDesign, and MICOM models are code of
`skcomplex.systems.biology.common.metabolism`, which moves to the gallery, and the extra `biology-metabolism` and the
system catalog are removed. No module of the library uses these libraries.

**Migration**: Import `cobra_measures` from the gallery module `shared.biology.metabolism`, and install COBRApy,
StrainDesign, and MICOM through the `gallery` dependency group.
