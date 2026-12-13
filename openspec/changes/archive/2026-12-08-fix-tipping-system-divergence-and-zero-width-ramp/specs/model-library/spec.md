## ADDED Requirements

### Requirement: Tipped energy balance settles at a cold equilibrium
`SuteraFraedrichTippingSystem` SHALL bound the coalbedo of its energy balance from below by an ice-covered floor that
lies below the coalbedo at its unstable equilibrium, so that its warm and unstable equilibria, its fold, and its
critical rate are those of Fang et al. and a tipped state settles at the cold equilibrium
`(c1 mu ice_coalbedo)^(1/4)`. Its temperature SHALL stay finite and positive for every type of tipping while `mu > 0`.

#### Scenario: Bifurcation past the fold
- **WHEN** the bifurcation type runs until 800 with frames every 2 years
- **THEN** every temperature is finite and above 100 K, and the last lies within 5 K of `(c1 mu ice_coalbedo)^(1/4)` at
  the final `mu`

#### Scenario: Noise over a long run
- **WHEN** the noise type runs until 3000 with random state 0
- **THEN** every temperature is finite and above 100 K

#### Scenario: Fast ramp
- **WHEN** the rate type runs with `rho = 0.25` until 300
- **THEN** the state tips and ends within 5 K of 249.7 K, not at a negative temperature

#### Scenario: Critical rate unchanged
- **WHEN** the rate type runs until 300 with `rho = 0.16` and with `rho = 0.2`
- **THEN** the slow ramp stays above 290 K and ends above 300 K, and the fast ramp ends between 240 K and 260 K

### Requirement: The ice floor is a parameter of the energy balance interaction
The floor `ice_coalbedo` SHALL be a parameter of `StochasticEnergyBalanceInteraction`, `0` by default, and
`SuteraFraedrichTippingSystem` SHALL take `ice_coalbedo`, `None` by default for the value of its type of tipping, and
pass it to the interaction.

#### Scenario: Value of the type
- **WHEN** `SuteraFraedrichTippingSystem(tipping='bifurcation')` and `SuteraFraedrichTippingSystem(tipping='rate')` are
  prepared
- **THEN** the `ice_coalbedo` of their balance interactions is 0.05 and 0.4

#### Scenario: Given floor
- **WHEN** `SuteraFraedrichTippingSystem(tipping='rate', ice_coalbedo=0.3)` is prepared
- **THEN** the `ice_coalbedo` of its balance interaction is 0.3

### Requirement: Ramped fold takes a constant control
`RampedStochasticFoldSystem` and the systems built on its ramped fold SHALL take `phi1` equal to `phi0`, which gives
the constant control `phi0`, and SHALL reject a rate that is not positive with a `ValidationError` that names it.

#### Scenario: Zero-width ramp
- **WHEN** a user prepares and simulates `RampedStochasticFoldSystem(phi0=0.2, phi1=0.2)` without noise
- **THEN** no error is raised and the state stays on the lower branch at `phi = 0.2` within 1e-6

#### Scenario: Zero rate
- **WHEN** a user prepares `RampedStochasticFoldSystem(rate=0)`
- **THEN** preparing raises a `ValidationError` that names the rate and asks for a positive value
