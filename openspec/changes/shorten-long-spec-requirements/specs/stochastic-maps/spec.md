## REMOVED Requirements

### Requirement: Discrete draws take a continuous relaxation
**Reason**: Its text was longer than strict validation allows, so it is split into "Discrete draws take a temperature", and "Relaxations of discrete draws", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: Discrete draws take a temperature
`bernoulli` and `categorical` SHALL take `temperature`, a positive number or `None`. With a temperature, the JAX
lowering SHALL replace the draw by its concrete relaxation of the uniform value of the step (Maddison et al. 2017, Jang
et al. 2017).

#### Scenario: Gradient through a relaxed Bernoulli draw
- **WHEN** the mean over fixed uniform values of a relaxed Bernoulli draw of probability `p` at temperature 0.5 is
  differentiated in `p` on JAX
- **THEN** the gradient agrees with central finite differences of step 1e-6 within 1e-6 relative error

### Requirement: Relaxations of discrete draws
The relaxation of a Bernoulli draw SHALL be `sigmoid((logit p - logit u) / temperature)`, and the relaxation of a
categorical draw SHALL be `sum_k sigmoid((u - c_k / W) / temperature)` over the cumulative weights `c_k` before the
last and the total weight `W`, the relaxation of its inverse distribution function of the same uniform value.

#### Scenario: Relaxed draws converge to exact draws
- **WHEN** a relaxed Bernoulli draw of probability 0.3 is lowered on JAX at temperature 0.01 for 20000 uniform values
- **THEN** the mean of the values lies within 0.02 of 0.3
