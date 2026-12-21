## ADDED Requirements

### Requirement: Lattice φ⁴ field theory
The gallery SHALL provide `LatticePhi4System` in `docs/examples/physics/statistical_mechanics`, the real scalar field on
a periodic lattice of side `size` in `dims` dimensions with the action `Σ_x [Σ_μ (φ_{x+μ} - φ_x)² / 2 + m² φ_x² / 2 + λ
φ_x⁴ / 24]` of 2504.18126, sampled by local Gaussian moves of a set width with `MetropolisSolver`, and giving the energy
of a site as the `total` of its objective law so that flow proposals can score whole configurations.

#### Scenario: Free propagator
- **WHEN** the system is prepared with `λ = 0` and `m² = 1` on an 8 × 8 lattice and simulated for 5,000 sweeps
- **THEN** the mean of `φ²` over the sites and frames lies within 3% of the exact value
  `(1 / V) Σ_p 1 / (Σ_μ 4 sin²(p_μ / 2) + m²)`

#### Scenario: Broken symmetry
- **WHEN** the system is prepared with `λ = 0.5` and `m² = -4` on an 8 × 8 lattice and simulated from random values
- **THEN** the mean of `|φ|` over the sites settles above 1.5
