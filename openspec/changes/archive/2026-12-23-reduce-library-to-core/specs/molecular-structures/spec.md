## MODIFIED Requirements

### Requirement: Missing extras raise a named error
`skcomplex.errors` SHALL define `MissingExtraError`, which a system raises when an optional extra it needs is not
installed, naming the system, the extra, and the install command. The default install SHALL NOT import Biopython,
ViennaRNA, or MDTraj.

#### Scenario: Default install stays importable
- **WHEN** the package is imported without the extras
- **THEN** no module of Biopython, ViennaRNA, or MDTraj is imported

### Requirement: The core stays free of molecular biology
`skcomplex.components`, `skcomplex.engine`, and `skcomplex.analysis` SHALL export no structure, RNA, hydrophobicity,
genotype, or protein name, and SHALL import neither Biopython, ViennaRNA, nor MDTraj.

#### Scenario: Field-term and import contracts
- **WHEN** the field-term test and the import contracts run after this change
- **THEN** both pass, and the biological pieces import from the gallery package `shared.biology`

## REMOVED Requirements

### Requirement: Sequence sampling proposes and accepts moves per row
**Reason**: `SequenceSamplingInteraction` is code of `skcomplex.systems.biology.common.sequences`, which moves to the
gallery.

**Migration**: Import `SequenceSamplingInteraction` from the gallery module `shared.biology.sequences`.

### Requirement: Sequence sampling takes a row score
**Reason**: `SequenceSamplingInteraction` is code of `skcomplex.systems.biology.common.sequences`, which moves to the
gallery.

**Migration**: Import `SequenceSamplingInteraction` from the gallery module `shared.biology.sequences`.
