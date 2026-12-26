## MODIFIED Requirements

### Requirement: Draws come from any named distribution
The modelling layer SHALL provide a named draw from any distribution that SciPy names, with arguments that MAY be
expressions of states and constants, alongside the uniform, normal, Bernoulli, and categorical draws. An unknown
distribution name or an argument the distribution does not accept SHALL be rejected at compile time.

#### Scenario: Draw statistics
- **WHEN** a renewal law resets a state to a named draw from SciPy's normal distribution with mean 2 and scale 3, and
  10⁵ renewals are recorded
- **THEN** the mean of the reset values lies within 0.05 of 2 and their standard deviation within 0.05 of 3

#### Scenario: Unknown distribution
- **WHEN** a law draws from a distribution named `paretto`
- **THEN** compiling raises a named error that names the law and the unknown distribution, and lists the closest
  available names
