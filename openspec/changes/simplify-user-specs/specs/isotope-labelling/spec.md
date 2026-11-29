## MODIFIED Requirements

### Requirement: Reactions declare atom transitions
An atom map of `labelling(atoms=...)` in `skcomplex.systems.biology.systems_biology`, a tuple `(reaction,
reactants, products)`, SHALL pair each reactant and product occurrence of a reaction with a string of atom letters, so that every traced atom of a product names the reactant atom it comes from.
Invalid maps SHALL raise a named error that names the reaction and the offending metabolite or letter.

#### Scenario: Valid map
- **WHEN** a reaction consumes `AcCoA` with letters `ab` and `OAC` with letters `cdef` and produces `Cit` with letters
  `fedbac`
- **THEN** the map records that atom 1 of `Cit` comes from atom 4 of `OAC` and atom 5 of `Cit` from atom 1 of `AcCoA`

#### Scenario: Unbalanced letters
- **WHEN** a product names a letter that no reactant carries
- **THEN** checking raises a named error that names the reaction and the letter

#### Scenario: Inconsistent atom count
- **WHEN** one reaction gives `Glu` five letters and another gives it four
- **THEN** checking the analysis raises a named error that names the metabolite and both reactions
