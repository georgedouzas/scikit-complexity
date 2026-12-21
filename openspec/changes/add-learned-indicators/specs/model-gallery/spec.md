## ADDED Requirements

### Requirement: Discrete normal forms of bifurcations
The gallery SHALL provide `DiscreteNormalFormSystem` in `docs/examples/mathematics/dynamical_systems`, the noisy
discrete-time normal form of a period-doubling, Neimark-Sacker, fold, transcritical, or pitchfork bifurcation chosen by
`kind`, with random higher-order terms drawn from a seed, and a bifurcation parameter that is fixed or ramped linearly
to the bifurcation over the run, as in 2303.09669.

#### Scenario: Period-doubling form
- **WHEN** the period-doubling form runs with a small noise and its parameter ramped from -1.5 to 0
- **THEN** the lag-1 autocorrelation of the detrended series over the last fifth of the run is negative

#### Scenario: Unknown kind
- **WHEN** the system is built with a kind that is not one of the five
- **THEN** building succeeds, and `prepare()` raises `ValidationError` naming the kinds

### Requirement: Fox cardiac alternans map
The gallery SHALL provide `FoxCardiacAlternansSystem` in `docs/examples/biology/physiology`, the Fox map of the action
potential duration and a memory variable from beat to beat, with additive noise and a stimulation period that is fixed
or ramped over the run, with the defaults of 2303.09669 (A = 88, B = 122, C = 40, D = 28, τ = 180, α = 0.2).

#### Scenario: Alternans below the bifurcation
- **WHEN** the map runs without noise at the stimulation periods 300 and 150
- **THEN** the duration settles to one value at 300 and alternates between two values that differ by more than 1 at 150

### Requirement: Westerhoff business-cycle model
The gallery SHALL provide `WesterhoffBusinessCycleSystem` in `docs/examples/economics/macroeconomics`, the second-order
map of national income driven by consumer sentiment, with additive noise and an autonomous expenditure that is fixed or
ramped, with the defaults of 2303.09669 (b = 0.45, c = 0.1, d = 0), whose Neimark-Sacker bifurcation lies at a = 20.

#### Scenario: Fixed point and cycles
- **WHEN** the model is prepared and simulated without noise at the autonomous expenditures 10 and 22
- **THEN** income settles at the fixed point `2 a` at 10, and keeps oscillating at 22 with an amplitude above 1
