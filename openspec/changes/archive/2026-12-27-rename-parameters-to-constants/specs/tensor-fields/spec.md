## MODIFIED Requirements

### Requirement: Objective derivatives transport tensors with the flow
The law utilities SHALL give the co-rotational derivative of a symmetric tensor or a vector with a flow-alignment
constant, which advects it, rotates it with the vorticity, and aligns it with the strain rate, and the upper-convected
derivative of a rank-2 tensor.

#### Scenario: Upper-convected derivative of the identity
- **WHEN** `upper_convected` of the constant identity tensor is formed in a symbolic velocity
- **THEN** it simplifies to minus twice the symmetric part of the velocity gradient

#### Scenario: Rotation by a uniform vorticity
- **WHEN** a uniform symmetric traceless tensor obeys a zero `corotational` derivative with alignment parameter 0 in a
  flow of uniform vorticity `ω`
- **THEN** its principal axis rotates at the angular velocity `ω / 2` within 1e-6 relative error
