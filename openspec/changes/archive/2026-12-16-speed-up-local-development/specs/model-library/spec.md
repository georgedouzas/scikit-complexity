## MODIFIED Requirements

### Requirement: Static analyses come with an optional extra
With the extra `biology-metabolism` installed, `cobra_measures` of `skcomplex.systems.biology.common.metabolism` SHALL analyse a
metabolic network with:
- flux variability,
- parsimonious fluxes,
- single and double deletions of reactions or genes,
- MoMA and ROOM in their linear and quadratic or mixed-integer forms,
- synthetic lethal pairs.

Results SHALL be indexed by reaction or gene name.

#### Scenario: Flux variability at the optimum
- **WHEN** flux variability runs on the E. coli core system at 100% of the optimum
- **THEN** the range of the biomass flux is 0.8739 within 1e-4 at both ends

#### Scenario: Parity with the core solve
- **WHEN** the E. coli core system is solved by its linear program law and by COBRApy
- **THEN** the growth agrees within 1e-7, and the parsimonious total flux agrees with the core's lexicographic total
  flux within 1e-6

#### Scenario: Adjustment after a knock-out
- **WHEN** the `pgi` gene (b4025) is knocked out against the wild-type solution
- **THEN** FBA gives growth 0.8632 within 1e-3, and MoMA and ROOM give positive growth below it

### Requirement: Constraint-based systems are recorded in the system inventory
Every system this change adds SHALL register under the field path of its subfield and SHALL have an entry in the system
inventory tagged with the system it builds, and a system the inventory records as pending this change SHALL register
under the name of its entry.

#### Scenario: Inventory systems registered
- **WHEN** the change is applied and the inventory check runs
- **THEN** these entries are registered under their field paths and marked implemented:
  - `flux_balance` in `biology/systems_biology`
  - `metabolic_perturbations` in `biology/systems_biology`
  - `regulatory_fba` in `biology/systems_biology`
  - `dynamic_fba` in `biology/systems_biology`
  - `dynamic_multispecies_fba` in `biology/ecology`
  - `comets` in `biology/ecology`
  - `community_fba` in `biology/ecology`
  - `ElementaryFluxModesSystem` in `biology/systems_biology`
  - `Carbon13MFASystem` in `biology/systems_biology`

#### Scenario: Systems that need the extra
- **WHEN** a user without the extra `biology-metabolism` creates a system that needs it
- **THEN** a named error names the system and the extra, and `flux_balance` with its default toy network still runs

#### Scenario: Systems blocked on this change
- **WHEN** the inventory check runs after this change
- **THEN** `ElementaryFluxModesSystem` and `Carbon13MFASystem`, which the inventory recorded as blocked on this change, are
  recorded as implemented with the sources `Rm 9.8` and `Rm 9.7`

### Requirement: RNA neutral networks system
The library SHALL provide `rna_neutral_networks` in `biology/evolution` (Raman 2021 §13.2–13.3): walkers, one RNA
sequence per row of a lattice, propose one point mutation per unit of time, accepted at temperature zero when the fold
keeps the target in the neutral regime, or when the base-pair distance to the target does not grow in the adaptive
regime. It SHALL raise `MissingExtraError` without the extra `biology-rna`.

#### Scenario: Neutral walk keeps the fold
- **WHEN** `rna_neutral_networks` runs with its defaults, 8 walkers of length 30 starting on the sequence
  `GGGGAAACCCCAUCGAUAGCGGGAAACCGC` with target `((((...)))).......((((....))))`, for 300 units of time
- **THEN** every walker folds into the target at every frame, and the mean Hamming distance from the start exceeds 8 at
  the end

#### Scenario: Adaptive walk reaches the target
- **WHEN** the system runs in the adaptive regime from 8 random sequences of length 30 toward the default target
- **THEN** the base-pair distance of every walker never increases, and its mean at the end is lower than at the start

#### Scenario: System that needs the extra
- **WHEN** a user without the extra `biology-rna` creates `rna_neutral_networks`
- **THEN** a `MissingExtraError` names the system and the extra, and `fuzzy_oil_drop` and
  `early_stage_folding_intermediate` still run with the extra `biology-structures`

### Requirement: Structures and the fuzzy oil drop live in the systems biology package
The package `skcomplex.systems.biology.systems_biology` SHALL read and write PDB and mmCIF files as structures holding
every system of an ensemble with the extra `biology-structures`, read molecular dynamics trajectories with the extra
`biology-structures`, rebuild a protein
backbone from its dihedral angles, and provide `fuzzy_oil_drop_measures`, a function that gives `T`,
`O`, `R`, the divergences, `RD`, and `K` of a structure and a hydrophobicity scale.

#### Scenario: NMR ensemble
- **WHEN** a user reads the bundled structure 1L2Y
- **THEN** it holds 38 systems of 20 residues and 304 atoms each

#### Scenario: Round trip
- **WHEN** a structure is written to mmCIF and to PDB and read back
- **THEN** both copies have the same residues, atom names, and coordinates within 0.001 Å

#### Scenario: Round trip through internal coordinates
- **WHEN** the backbone of a read structure is rebuilt from its dihedral angles
- **THEN** the rebuilt positions match the read ones with a deviation below 0.01 Å after superposition

#### Scenario: Ideal micelle and uniform hydrophobicity
- **WHEN** the observed distribution of a structure equals its theoretical distribution, and then is uniform
- **THEN** `RD` is 0 within 1e-12 in the first case and 1 within 1e-12 in the second

#### Scenario: Native against extended
- **WHEN** `RD` is computed for the bundled native ubiquitin and for its chain rebuilt with all `phi = −120°` and
  `psi = 130°`
- **THEN** the native `RD` is lower than the extended `RD`

#### Scenario: Unknown residue
- **WHEN** a structure holds a residue `SEP` that the scale does not cover
- **THEN** the analysis raises an `AnalysisError` that names `SEP`, its chain and number, and the scale

### Requirement: Protein systems need the structures extra
`fuzzy_oil_drop` and `early_stage_folding_intermediate` SHALL read structures through Biopython from the extra
`biology-structures`, and SHALL raise `MissingExtraError` without it while staying listed in the catalog.

#### Scenario: Protein system that needs the extra
- **WHEN** a user without the extra `biology-structures` creates `fuzzy_oil_drop` or `early_stage_folding_intermediate`
- **THEN** a `MissingExtraError` names the system, the extra `biology-structures`, and the install command
