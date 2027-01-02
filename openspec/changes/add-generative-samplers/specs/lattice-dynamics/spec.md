## ADDED Requirements

### Requirement: Metropolis sampling accepts independence proposals of whole configurations
`MetropolisSolver` SHALL take the move `'proposal'` for a state in its `moves`, with `proposal_params` holding the
functions `sample` and `log_density` and the count `hits`, propose whole configurations with their log densities
`log q` `hits` times per unit of time, and accept each with probability `min(1, exp(-(E' - E) / T) q(x) / q(x'))`, with
`T` the temperature and `E` the sum over members of the `total` of the objective law.

#### Scenario: Exact proposal
- **WHEN** the free field on a 4 × 4 lattice is sampled with the exact Gaussian density as its proposal
- **THEN** every proposal is accepted, and the run records an acceptance rate of 1

#### Scenario: Detailed balance with a wrong proposal
- **WHEN** the free field is sampled with a Gaussian proposal twice as wide as the exact density for 5,000 units of
  time
- **THEN** the mean of `φ²` over the sites and frames lies within three standard errors of the exact value

### Requirement: Proposal moves need their settings, a total energy, and the Metropolis rule
Preparing a system whose solver has a proposal move without valid `proposal_params`, no `total` to read, or a rule
other than Metropolis SHALL raise `ValidationError`, which names `MetropolisSolver` and `proposal_params` when the
settings are at fault.

#### Scenario: Missing proposal settings
- **WHEN** a `MetropolisSolver` gives a state the move `'proposal'` and no `proposal_params`
- **THEN** preparing the system raises `ValidationError` naming `MetropolisSolver` and `proposal_params`

#### Scenario: Bad proposal settings
- **WHEN** `proposal_params` holds a `sample` that is not callable or a `hits` of 0
- **THEN** preparing the system raises `ValidationError` naming `proposal_params` and the key at fault

#### Scenario: Missing total energy
- **WHEN** a system whose solver has a proposal move states an objective law without `total`
- **THEN** preparing the system raises `ValidationError` naming the field `total`

#### Scenario: Not the Metropolis rule
- **WHEN** a system whose solver has a proposal move uses an acceptance rule other than Metropolis
- **THEN** preparing the system raises `ValidationError` naming the rule

### Requirement: Total energies are given per member
A `StaticLaw` SHALL take `total` in its `objective_params`, an expression of the namespace of a member whose sum over
the members is the total objective, and a run SHALL record the total energy as `<interaction label>.energy` when it is
given. The local objective SHALL keep scoring local moves.

#### Scenario: Energy of the free field
- **WHEN** the free field is run at temperature 1 with a given `total` for 1,000 units of time
- **THEN** the mean recorded energy per site lies within 2% of 1/2, as equipartition gives for a quadratic action
