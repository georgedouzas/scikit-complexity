## MODIFIED Requirements

### Requirement: The exact sparse Jacobian is derived from the laws
The framework SHALL derive an exact sparse Jacobian of a compiled ODE problem by differentiating its symbolic laws,
evaluated at the current constants, with the derived pattern as its structure. Laws without a symbolic form SHALL make
the exact Jacobian unavailable with a named error.

#### Scenario: Exact Jacobian matches finite differences
- **WHEN** the exact Jacobian of Gray-Scott on a 64 by 64 lattice and of heat with a reaction term on a mesh is
  evaluated at a random state
- **THEN** it agrees with central finite differences within 1e-6 relative error in the Frobenius norm

#### Scenario: Parameters change
- **WHEN** a constant changes between two calls of a run with the exact Jacobian
- **THEN** the second call's Jacobian uses the new value

#### Scenario: Callable law
- **WHEN** a user asks for the exact Jacobian of a system with a callable law
- **THEN** initializing raises a named error that names the law and suggests the automatic option
