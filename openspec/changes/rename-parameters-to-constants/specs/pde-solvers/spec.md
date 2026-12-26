## MODIFIED Requirements

### Requirement: SSPRK steps respect diffusion
The strong-stability-preserving Runge-Kutta stepper SHALL limit its step by the diffusive stability limit of the
Laplacian rates of finite-volume fields, for the current constant values, as well as by the CFL condition of their
fluxes.

#### Scenario: Viscous Burgers
- **WHEN** viscous Burgers' equation with viscosity 0.5 runs on 200 finite-volume cells of a periodic interval of
  length 2π with `SSPRK` and frames of 0.05 until time 0.5
- **THEN** the solution stays within the range of its initial values, and the run raises no stability warning
