## MODIFIED Requirements

### Requirement: Fields hold one value per site
The modelling layer SHALL define fields with one value per site of a lattice or node of a network, whose laws are
written for one site.

#### Scenario: Uniform decay
- **WHEN** a field on a 50 × 50 lattice decays with `DynamicLaw(target=u, rate=-k * u)` from a uniform value
- **THEN** every site follows the exponential decay of the single-site equation

### Requirement: Noise can conserve a field
A `DynamicLaw` with a `noise` on a state of a field on a lattice SHALL conserve the field when its `noise_params` hold
`{'conserved': True}`: it adds the finite-difference divergence of a random flux with one Wiener process per link, so
the total of the field changes only by its rates. The library SHALL provide `ActiveSystemBSystem` built on it.

#### Scenario: Total is conserved
- **WHEN** a field on a periodic lattice runs with only a conserved noise for 1000 steps
- **THEN** its total stays at its initial value within 1e-9 relative, while its sites fluctuate

#### Scenario: Structure factor of conserved noise
- **WHEN** a diffusing field with conserved noise reaches its stationary state
- **THEN** its structure factor is flat in the wavenumber within 10%, the equilibrium of conserved dynamics, and
  vanishes at wavenumber zero

#### Scenario: Conserved noise off a lattice
- **WHEN** a `DynamicLaw` with a conserved noise targets the state of an element that is not a field on a lattice
- **THEN** validation reports `noise-unsupported` and names the lattice fields it needs
