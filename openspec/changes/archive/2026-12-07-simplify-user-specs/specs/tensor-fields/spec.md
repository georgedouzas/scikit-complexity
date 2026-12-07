## MODIFIED Requirements

### Requirement: Tensor states keep their symmetry
`Tensor` in `Annotated` SHALL take a rank-2 tensor symmetry, `'full'`, `'symmetric'`, `'antisymmetric'`, or `'traceless'`
(symmetric and traceless). The element SHALL store only the independent components as real component states, and the
namespace SHALL give the laws the full Sage matrix, with every dependent entry written in terms of the independent ones.
`EntrySpec` SHALL report the kind `DomainKind.TENSOR` for the components.

#### Scenario: Symmetric traceless tensor in two dimensions
- **WHEN** a user declares a value `Q: Annotated[object, Tensor('traceless')]` of an element given a 32 × 32 lattice as its space
- **THEN** the field stores 2 components per site, and the trace of `s.Q` in the laws simplifies to exactly 0

#### Scenario: Symmetric traceless tensor in three dimensions
- **WHEN** a user declares the same state on a 3D lattice
- **THEN** the field stores 5 components per site, and `s.Q[1, 0]` is the same expression as `s.Q[0, 1]`

#### Scenario: Vector and tensor together
- **WHEN** a user annotates a value with a symmetry that `Tensor` does not take, such as `Tensor('diagonal')`
- **THEN** checking the spec raises a `ValidationError` that names the form `Tensor` expects

### Requirement: Vector fields project onto divergence-free fields
The law utilities SHALL give the Leray projection of a vector expression, its divergence-free part, built from the
existing `gradient`, `divergence`, and `inverse_helmholtz` with no screening, in two and three dimensions on spectral
fields of periodic lattices, including the walls that the `symmetry` setting of `LatticeSpace` gives.

#### Scenario: Divergence-free projection
- **WHEN** `leray_projection` of a random smooth vector field is evaluated on a spectral field of a periodic 3D lattice
- **THEN** its discrete divergence is below 1e-10 times its largest component

#### Scenario: Stokes flow between walls
- **WHEN** the overdamped Stokes velocity `leray_projection(inverse_helmholtz(-f / eta))` of a uniform force along a
  channel is evaluated with the velocity odd about both walls of a symmetry-extended periodic lattice
- **THEN** the profile across the channel matches the Poiseuille parabola within 1% of its peak

### Requirement: Tensor states take boundary values
The `boundary` mapping of `LatticeSpace` SHALL take a matrix of the state's symmetry as the fixed value of a tensor
state, and SHALL reject a matrix without that symmetry with a `ValidationError` that names the state.

#### Scenario: Anchoring at walls
- **WHEN** a symmetric traceless state relaxes by `laplacian` between fixed edges holding one symmetric traceless matrix
- **THEN** the state relaxes to that matrix at every site, within 1e-6
