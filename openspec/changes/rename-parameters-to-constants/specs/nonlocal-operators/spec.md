## RENAMED Requirements

- FROM: `### Requirement: Kernels follow parameter changes`
- TO: `### Requirement: Kernels follow constant changes`

## MODIFIED Requirements

### Requirement: Fields convolve with kernels
Laws of a field, an `Element` given a lattice as its `space`, SHALL convolve an expression of the field's states with a kernel written as a
symbolic function of the displacement, whose free symbols are the displacement and constants of the system. The
convolution SHALL approximate the integral over the domain by the sum over sites weighted by the cell volume, and a
kernel MAY declare a radius beyond which it is zero.

#### Scenario: Gaussian smoothing
- **WHEN** a Gaussian profile of width 1 on a periodic line of length 40 and 400 sites is convolved with a normalised
  Gaussian kernel of width 0.5
- **THEN** the result matches the Gaussian of width `sqrt(1.25)` scaled by `1 / sqrt(1.25)` within 1e-8 at every site

#### Scenario: Kernel that reads a state
- **WHEN** a kernel's expression contains a state of the field
- **THEN** the compiler's report holds an issue with the code `kernel-state` whose path is the law and whose message
  names the state

### Requirement: Kernels follow constant changes
A convolution SHALL use the current values of the kernel's constants, so a changed constant between runs or across
the members of an experiment changes the convolution without the user resampling the kernel.

#### Scenario: Wider kernel
- **WHEN** a system is run twice with the kernel width constant set to 1 and then to 2
- **THEN** the second convolution of the same field equals a direct convolution with the kernel of width 2

### Requirement: Fields invert modified-Helmholtz operators
Laws SHALL use the solution `psi` of `(laplacian - screening²) psi = expression` of an expression of a field's
states, where the screening is a non-negative expression of the system's constants. With zero screening the operator
SHALL equal the inverse Laplacian.

#### Scenario: Single Fourier mode
- **WHEN** `sin(k x) sin(l y)` on a periodic spectral field is inverted with screening `kappa`
- **THEN** the result equals `-sin(k x) sin(l y) / (k² + l² + kappa²)` within 1e-12

#### Scenario: Negative screening
- **WHEN** a law inverts with a screening whose square can be negative, or that depends on a state
- **THEN** the compiler's report holds an issue with the code `screening` whose path is the law and whose message
  names the screening

### Requirement: Fields integrate against two-point kernels
A law SHALL integrate an expression of a field on a phase space over named class axes against a kernel `K(c, c')`
written in the coordinates of the point it updates, the coordinates of the point integrated over, and the constants,
so the kernel need not be a function of the displacement `c - c'`. The integral SHALL use the cell widths and the cell
volumes of the space as weights, and the kernel SHALL be sampled at the cell centres when the problem is compiled.

#### Scenario: Antisymmetric kernel conserves the total
- **WHEN** a density on a class axis changes at the rate `f(z)` times the integral of `rho(z, u) - rho(u, z)` against
  `f(u)`, for the victory probability `rho(z, u) = (1 + tanh(2 (G(z) - G(u)))) / 2` of a quadratic `G`
- **THEN** the total of the density stays constant within 1e-10 relative error

#### Scenario: Kernel of the coordinates
- **WHEN** a law integrates a density that is one on `[0, 1]` against the kernel `z * u`
- **THEN** the integral at the cell of centre `z` equals `z / 2` within the midpoint error of the grid
