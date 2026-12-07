## ADDED Requirements

### Requirement: Fixed points keep per-member interaction parameters
The fixed-point analysis SHALL give every member of a group its own value of each parameter that an interaction bound
to the group declares with one value per member, in the equations, the Jacobian, the fixed points, and the
eigenvalues, as it does for the parameters of the group's element. It MUST NOT replace the values of the members by
that of the first member.

#### Scenario: One species of generalized Lotka-Volterra
- **WHEN** a user analyses `GeneralizedLotkaVolterraSystem` with one species, `b = [1.0]` and `a = [[-0.5]]`
- **THEN** the Jacobian is `b + 2 a x`, the fixed points are 0 and 2, and the point 2 has the eigenvalue -1 and is
  classified as a stable node

#### Scenario: Species with different growth rates
- **WHEN** a user analyses `GeneralizedLotkaVolterraSystem` with `b = [1.0, 2.0]` and `a = [[-1, 0], [0, -1]]`
- **THEN** the fixed points are `(0, 0)`, `(0, 2)`, `(1, 0)`, and `(1, 2)`, and at `(1, 2)` the eigenvalues are -1
  and -2, those of `diag(b + A x) + diag(x) A`, classified as a stable node

#### Scenario: Interacting species with different growth rates
- **WHEN** a user analyses the stability of `GeneralizedLotkaVolterraSystem` with `b = [1.0, 2.0]` and
  `a = [[-1, -0.5], [-0.5, -1]]` at the point `(0, 2)`
- **THEN** the eigenvalues are 0 and -2, those of `diag(b + A x) + diag(x) A`
