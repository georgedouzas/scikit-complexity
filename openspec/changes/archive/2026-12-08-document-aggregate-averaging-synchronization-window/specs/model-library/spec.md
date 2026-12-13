## ADDED Requirements

### Requirement: Aggregate averaging documents its synchronization window
The documentation of `AggregateAveragingSynchronizationSystem` SHALL give the synchronization window of the logistic
maps without delay with both ends, as the sufficient condition `(r - 1) / (2 r) < kappa < (r + 1) / (2 r)` and the
sharp condition for typical orbits `|1 - 2 kappa| < e^(-lambda)`, `1/4 < kappa < 3/4` at `r = 4`. It SHALL state that
the root condition of the delayed Bernoulli shift is exact and that the delayed logistic window has no closed form.

#### Scenario: Inside the sharp window
- **WHEN** the logistic maps with `r = 4` and no delay run until 2000 from 20 random initial states with `kappa = 0.3`
  or `kappa = 0.7`
- **THEN** every run synchronizes, with the last 200 differences below 1e-6

#### Scenario: Outside the sharp window
- **WHEN** the same runs use `kappa = 0.2` or `kappa = 0.8`
- **THEN** no run synchronizes

#### Scenario: Docstring names both conditions
- **WHEN** a user reads the docstring of `AggregateAveragingSynchronizationSystem`
- **THEN** it names the lower and the upper end of the window, calls `|r (1 - 2 kappa)| < 1` sufficient, and gives the
  sharp window `1/4 < kappa < 3/4` at `r = 4`
