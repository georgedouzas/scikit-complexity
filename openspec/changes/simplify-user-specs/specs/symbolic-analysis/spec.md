## MODIFIED Requirements

### Requirement: Symmetries are checked by the analysis
`noether` of `skcomplex.systems.physics.common.mechanics` SHALL take a symmetry as its `generator`, a function that
maps coordinates to their infinitesimal variations, with a `label` that names it in errors, given to the analysis rather than declared on the system, SHALL check it against the Hamiltonian of the
system's `HamiltonianInteraction`s or the summed Lagrangian of its `EulerLagrangeInteraction`s, and SHALL return the
Noether charge of the symmetry.

#### Scenario: Rotation invariance
- **WHEN** a user checks the rotation of the plane against the Kepler problem
- **THEN** the analysis confirms invariance, and the Noether charge equals the angular momentum

#### Scenario: Broken symmetry
- **WHEN** a user checks a translation of the first coordinate against Hénon-Heiles
- **THEN** the analysis reports no invariance and returns the first-order change of the Hamiltonian as the remainder
