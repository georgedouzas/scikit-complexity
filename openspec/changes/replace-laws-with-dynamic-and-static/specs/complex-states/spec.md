## MODIFIED Requirements

### Requirement: Laws use complex arithmetic and functions
Laws SHALL use the imaginary unit, the real part, imaginary part, conjugate, modulus, and argument, and the
exponential, logarithm, square root, trigonometric, and hyperbolic functions over the complex plane. A law on a real
state SHALL take a real value, and the compiler SHALL reject a law whose value is complex for a real state. A
relation that orders values SHALL take real operands.

#### Scenario: Harmonic phase
- **WHEN** a complex state `z` with `z(0) = 1` follows `DynamicLaw(target=z, rate=i * omega * z)` with `omega = 2`
  until time 10
- **THEN** `z(10)` equals `exp(20 i)` within 1e-8, and the modulus stays 1 within 1e-8 at every frame

#### Scenario: Real readout of a complex state
- **WHEN** a real state `r` follows `DynamicLaw(target=r, update=abs(z))` for a complex state `z`
- **THEN** the system compiles, and `r` holds the modulus of `z` after every step

#### Scenario: Complex value for a real state
- **WHEN** a real state `x` follows `DynamicLaw(target=x, rate=i * x)`
- **THEN** compiling raises a named error that names the law and the state, and suggests the real part, the imaginary
  part, or a complex domain

#### Scenario: Ordering a complex value
- **WHEN** a law uses the condition `z > 2` for a complex state `z`
- **THEN** compiling raises a named error that names the law and suggests comparing the modulus or a real part

### Requirement: Complex laws compile to every backend
Complex laws SHALL compile to the NumPy backend and to the Numba backend, inside and outside groups and fields, and
both backends SHALL give the same results.

#### Scenario: Backends agree on a complex map
- **WHEN** a group of 10000 members follows `DynamicLaw(target=z, update=z**2 + c)` with complex `z` and `c`, and one
  step is evaluated with both backends from the same state
- **THEN** the results agree within 1e-12 relative error

#### Scenario: Complex laws stay cached
- **WHEN** the same complex system is compiled with the Numba backend in two separate processes
- **THEN** the second compilation reuses the cached kernels

### Requirement: Complex systems run with the existing solvers
Every solver and stepper that runs a real system of the same form SHALL run a complex system, including the
default ODE solver, the fixed-step steppers, the stiff and exponential steppers, and spectral fields. A complex
system SHALL give the same trajectory as the system written with the real and imaginary parts as separate real
states.

#### Scenario: Complex and split forms agree
- **WHEN** the complex Ginzburg-Landau equation is written once with one complex field and once with two real fields,
  and both run spectrally with the same exponential stepper, step, and initial amplitude
- **THEN** the complex trajectory equals `u + i v` of the split trajectory within 1e-10 at every frame

#### Scenario: Unitary evolution
- **WHEN** the free Schrödinger equation `DynamicLaw(target=psi, rate=i / 2 * laplacian(psi))` runs spectrally on a
  periodic lattice of 256 sites from a Gaussian wave packet until time 5
- **THEN** the norm `sum(abs(psi)**2)` stays constant within 1e-8 relative error
