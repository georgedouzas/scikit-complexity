## MODIFIED Requirements

### Requirement: Fields convolve with kernels
Laws of a field, an `Element` given a lattice as its `space`, SHALL convolve an expression of the field's states with a kernel written as a
symbolic function of the displacement, whose free symbols are the displacement and parameters of the system. The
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

### Requirement: Couplings lower on fields
An `Interaction` bound along the neighbours of a field, an `Element` given a space, SHALL lower its reduction over the neighbours of every site to
whole-site shifted reads on a lattice and to a gather over the neighbour table on a network, and SHALL lower a constant
times the difference of the ends to `laplacian`.

#### Scenario: Function of both ends on a lattice
- **WHEN** a coupling on a periodic lattice field sums `logistic(source.x - theta)` over the four nearest sites
- **THEN** the compiled rate equals a direct sum over the four neighbours within 1e-12, and the kernel compiles to Numba

#### Scenario: Linear exchange on a network
- **WHEN** a coupling on a network field sums `g (source.x - target.x) + xi source.x` over the neighbours
- **THEN** the compiled rate equals `g L x + xi A x` with the graph Laplacian `L` and the adjacency matrix `A` within
  1e-12

#### Scenario: Diffusive coupling on a spectral field
- **WHEN** a coupling on a spectral field sums `D (source.x - target.x)`
- **THEN** it lowers to `D laplacian(x)`, the Fourier multiplier of the field
