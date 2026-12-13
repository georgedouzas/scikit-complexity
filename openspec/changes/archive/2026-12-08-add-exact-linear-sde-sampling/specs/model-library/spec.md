## ADDED Requirements

### Requirement: Ornstein-Uhlenbeck process sampled exactly
The library SHALL provide `OrnsteinUhlenbeckSystem` in `mathematics/stochastic_processes`: independent particles that
follow `dx = -k (x - mu) dt + sqrt(2 D) dW`, sampled by default from the exact Gaussian transition at the time between
frames, with a curated gallery example and an implemented inventory entry.

#### Scenario: Stationary variance at a coarse step
- **WHEN** `OrnsteinUhlenbeckSystem` runs 2000 particles with `k = 1` and `D = 0.25` until 50 with frames every 5
- **THEN** the variance of the last frame is within 5% of `D / k`

#### Scenario: Relaxation of the mean
- **WHEN** the particles start at 1 with `mu = 0`
- **THEN** their mean at every frame is within 0.02 of `e^(-k t)`
