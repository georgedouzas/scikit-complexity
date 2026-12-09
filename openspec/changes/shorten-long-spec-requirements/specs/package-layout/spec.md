## REMOVED Requirements

### Requirement: The components package holds the base of every component
**Reason**: Its text was longer than strict validation allows, so it is split into "The bases of component families", and "Other bases live in the package of their concept", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: The bases of component families
`skcomplex.core.components.base` SHALL define `BaseComponent`, the base of every component, and SHALL import only the
root modules of `skcomplex.core`. The base of each family of components SHALL live in the `_base` module of its
package: `BaseElement` in `elements`, `BaseInteraction` in `interactions`, `BaseNeighborhood` and `BaseSpace` in
`spaces`, and `BaseSystem` in `systems`.

#### Scenario: The bases of components
- **WHEN** a user imports `BaseComponent` from `skcomplex.core.components.base`, and `BaseElement`,
  `BaseInteraction`, `BaseLaw`, `BaseSpace`, and `BaseSystem` from their packages
- **THEN** every import succeeds, and every base but `BaseComponent` and `BaseLaw` is a subclass of `BaseComponent`

### Requirement: Other bases live in the package of their concept
The base of any concept other than a family of components SHALL live in that concept's package, such as `BaseLaw`, the
base of every law, in `laws`.

#### Scenario: Other bases
- **WHEN** a user imports `BaseSolver` from `skcomplex.core.engine.solvers` and `BaseBackend` from
  `skcomplex.core.engine.backends`
- **THEN** every import succeeds, and neither is a subclass of `BaseComponent`
