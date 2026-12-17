## MODIFIED Requirements

### Requirement: The extra is optional and named
The default install SHALL NOT install or import COBRApy, StrainDesign, or MICOM. Every class that needs them SHALL raise
`MissingExtraError` naming the class, the extra `biology-metabolism`, and the install command.

#### Scenario: Missing extra
- **WHEN** a user without the extra calls `cobra_measures(system, kind='variability')`
- **THEN** `MissingExtraError` says that it needs `pip install 'scikit-complexity[biology-metabolism]'`

#### Scenario: Default install stays importable
- **WHEN** the package and its system catalog are imported without the extra
- **THEN** no module of the extra is imported, and every system that needs it is listed in the catalog
