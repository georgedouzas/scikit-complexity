## MODIFIED Requirements

### Requirement: Spacetime spaces derive their curvature
`SpacetimeSpace` of `skcomplex.systems.physics.common.relativity` SHALL take a symmetric, nondegenerate Sage metric and
its coordinates, and `prepare` SHALL derive through EinsteinPy, loaded as the extra `physics-relativity`, the Christoffel
symbols `christoffel_[μ][α][β] = Γ^μ_αβ` and, unless `curvature=False`, the Riemann tensor, the Ricci tensor, the Ricci
scalar, and the Einstein tensor, as Sage expressions.

#### Scenario: Unit sphere
- **WHEN** a user prepares the space of the metric `diag(1, sin²θ)` in `(θ, φ)`
- **THEN** `christoffel_[0][1][1]` simplifies to `-sin θ cos θ` and `ricci_scalar_` is 2

#### Scenario: Schwarzschild is Ricci-flat
- **WHEN** a user prepares the Schwarzschild metric of a symbolic mass `M`
- **THEN** every entry of `ricci_` and `einstein_` simplifies to 0 and `christoffel_[1][0][0]` to `M (r - 2M) / r³`

#### Scenario: Connection only
- **WHEN** a user prepares a space with `curvature=False`
- **THEN** it has `christoffel_` and its curvature attributes are `None`

#### Scenario: Prepared again
- **WHEN** a prepared space is prepared again with the same metric, coordinates, and curvature flag
- **THEN** it keeps the same `christoffel_` object, and after `set_params(curvature=True)` it derives the tensors again

#### Scenario: Missing extra
- **WHEN** a user prepares a `SpacetimeSpace` without `einsteinpy` installed
- **THEN** the error names the extra `physics-relativity`, and the core imports without `einsteinpy`
