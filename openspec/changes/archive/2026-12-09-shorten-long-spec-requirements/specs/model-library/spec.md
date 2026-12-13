## MODIFIED Requirements

### Requirement: Evolutionary Sherrington-Kirkpatrick game
The library SHALL provide `EvolutionarySKGameSystem` in `physics/criticality`, after Lesmana et al. (2026, arXiv
2604.15669): learning agents on a Sherrington-Kirkpatrick landscape with Bak-Sneppen replacement of the least fit,
built from the core's group, reduction, draw, and update primitives under discrete time, with the extremal replacement
an update switched by the group minimum.

#### Scenario: Rules of the game
- **WHEN** a user reads the system class of `EvolutionarySKGameSystem`
- **THEN** couplings are symmetric Gaussian with variance `1/N`, each agent's incentive is updated from its local field
  with a memory weight, actions are softmax draws at the agent's temperature, and the least fit agent is replaced with a
  temperature redrawn uniformly on [0, 2]

#### Scenario: Self-organisation to the edge of ergodicity breaking
- **WHEN** `EvolutionarySKGameSystem` runs with 256 agents and memory 0.75 past its transient
- **THEN** the replacement cascades follow a power law with exponent within 0.15 of 3/2, and the mean reward exceeds the
  reward of the same game run at every fixed temperature tried in a sweep

#### Scenario: Example of the evolutionary game
- **WHEN** a user opens `docs/examples/physics/criticality/plot_evolutionary_sk_game.py`
- **THEN** its thumbnail shows the evolved temperature distribution and its analysis compares the cascade sizes and the
  ergodicity-breaking diagnostic with the paper's results

### Requirement: Multilevel selection with pairwise group conflict
The library SHALL provide, as `NonlinearPairwiseGroupConflictSystem` under `social/cooperation` (Cooney 2024, arXiv
2405.18419 §3.1 and §6), the density of group compositions of defectors and altruistic punishers under within-group
replicator dynamics and pairwise between-group conflict with a victory probability that is not additively separable.

#### Scenario: Strong between-group conflict sustains punishers
- **WHEN** the pairwise conflict with the group Fermi rule runs from a uniform density with `lambda = 2` and with
  `lambda = 0.1`
- **THEN** the mean fraction of punishers ends higher with `lambda = 2` than with `lambda = 0.1`, and the total stays
  one

## REMOVED Requirements

### Requirement: Specific realizations live in the system library
**Reason**: Its text was longer than strict validation allows, so it is split into "Realizations live in the package that uses them", "Shared realizations live in common and general packages", and "A field without shared code has no common package", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Random Lotka-Volterra community with k-body interactions
**Reason**: Its text was longer than strict validation allows, so it is split into "Higher-order random Lotka-Volterra system", and "The k-body coupling tensor is a drawn parameter", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Lattice Yang-Mills model samples SU(2) and SU(3) links
**Reason**: Its text was longer than strict validation allows, so it is split into "Lattice Yang-Mills system samples matrix links", and "Gauge observables of matrix links", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Cellular Potts model sorts cells by differential adhesion
**Reason**: Its text was longer than strict validation allows, so it is split into "Cellular Potts system samples a confluent tissue", and "Cellular Potts lattices and observables", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Audited maps and flows of dynamical systems
**Reason**: Its text was longer than strict validation allows, so it is split into "Audited maps and flows of Datseris and Parlitz", and "Audited maps and flows after Dilão", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Audited physics systems
**Reason**: Its text was longer than strict validation allows, so it is split into "Audited physics systems of oscillators and mechanics", "Audited physics systems of celestial mechanics, climate, and synchronization", and "Audited physics systems of criticality, fluids, and particles", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Variants as options of existing systems
**Reason**: Its text was longer than strict validation allows, so it is split into "Variants of billiards, pendulum, and synchronization systems", and "Vicsek variants", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Audited cooperation systems
**Reason**: Its text was longer than strict validation allows, so it is split into "Audited cooperation systems of Argun and of game transitions", and "Audited two-level cooperation systems", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Audited organization systems
**Reason**: Its text was longer than strict validation allows, so it is split into "Audited organization systems of Chesney and Meadows", and "Audited human mobility systems", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

### Requirement: Audited engineering and computer science systems
**Reason**: Its text was longer than strict validation allows, so it is split into "Audited engineering and computer science systems are self-contained", "Audited engineering systems", and "Audited computer science automata", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: Realizations live in the package that uses them
The library SHALL hold every specific realization of a core primitive or a general analysis, and every recipe, in its
own private module of the system package that uses it, next to the system definitions, exported from that package. A
realization SHALL be a subclass of a general core class, even a pure renaming, and no field SHALL define the same
realization twice. A system class whose mechanism the core provides SHALL use the core class and keep only what is its
own.

#### Scenario: Potential from the library
- **WHEN** a user imports the Lennard-Jones potential from `skcomplex.systems.physics.common.particles`
- **THEN** it is a realization built on the core `Interaction`, and the existing LAMMPS agreement tests pass with it

#### Scenario: Realization of one package
- **WHEN** only the climate systems use `early_warning`
- **THEN** it lives in `skcomplex.systems.physics.climate`

### Requirement: Higher-order random Lotka-Volterra system
The library SHALL provide `HigherOrderRandomLotkaVolterraSystem` in `biology/ecology` (Sidhom and Galla 2024, arXiv
2409.10990), with a curated gallery example: a group of species with the growth `x_i (k - x_i)` and the rate
`x_i sum_(j<k) a_ijk x_j x_k` of the paper's Eq. 2, written `x_i contraction(a, x, x) / 2`, from a random coupling
tensor `a` of order 3.

#### Scenario: No interactions
- **WHEN** the system runs with a tensor of zeros
- **THEN** every species converges to its carrying capacity within 1e-6

### Requirement: Lattice Yang-Mills system samples matrix links
The library SHALL provide `LatticeYangMillsSystem` in `physics/waves`, after Satz (2022 §7) and Schwichtenberg (2020 §4.4).
It SHALL sample SU(2) or SU(3) link matrices on the cell complex of a periodic lattice by the Wilson action
`-(beta / N) sum_p Re tr U_p` under discrete time, through `WilsonSamplingInteraction` with a matrix group, from Haar
links or given links, with an extent of the last axis for finite temperature.

#### Scenario: Four-dimensional SU(2)
- **WHEN** `LatticeYangMillsSystem` samples SU(2) at `beta = 2.3` on a periodic 4^4 lattice for 100 sweeps
- **THEN** the mean plaquette after 30 sweeps is within 0.03 of 0.60

#### Scenario: Deconfinement
- **WHEN** `LatticeYangMillsSystem` samples SU(2) on a 4 × 4 × 4 × 2 lattice at `beta = 1.5` and at `beta = 2.6`
- **THEN** the mean Polyakov loop at `beta = 2.6` is more than three times that at `beta = 1.5`

### Requirement: Cellular Potts system samples a confluent tissue
The library SHALL provide `CellularPottsSystem` in `biology/physiology`, after Nemati and de Graaf (2024, arXiv
2404.09055, Eq. 3) and Graner and Glazier (1992). It SHALL sample a confluent tissue of cells, regions of sites with
one label, whose kinds have a symmetric adhesion matrix, with an area constraint and an optional perimeter constraint,
by label copies under discrete time.

#### Scenario: Differential adhesion sorts the kinds
- **WHEN** the tissue runs 1500 sweeps on the square or the disordered lattice with the default adhesion
- **THEN** the share of homotypic contacts rises by more than 0.1, while equal adhesions keep it within 0.1

### Requirement: Audited maps and flows of Datseris and Parlitz
The library SHALL provide in `mathematics/dynamical_systems` the Fermi-Ulam map `FermiUlamMapSystem` (Datseris and
Parlitz Ex 1.11), the Nosé-Hoover oscillator `NoseHooverSystem` (Ex 2.11), and Sprott's mixed flow
`SprottMixedFlowSystem` (Ex 3.17).

#### Scenario: Mixed state space
- **WHEN** `SprottMixedFlowSystem` runs from `(1, 0, 0)` and from `(2, 0, 0)`
- **THEN** the mean volume rate `2(y + z)` is near 0 on the first orbit and below -0.1 on the second

### Requirement: Audited physics systems of oscillators and mechanics
The library SHALL provide, as system classes built from the general classes of the core, the physics systems of
the reference audit that the core supports, every one with tests of a known result of its source, a gallery example,
and an inventory entry with its sources and sections. They SHALL include `NuclearQuadrupoleSystem`, `ForcedTodaSystem`,
and `ImpulsiveOscillatorSystem` in `physics/nonlinear_oscillators`, and `BeamBeamMapSystem` and
`FrictionOscillatorSystem` in `physics/mechanics`.

#### Scenario: Conserved quantities
- **WHEN** `NuclearQuadrupoleSystem`, `KeplerianDumbbellSystem`, or `FixedEnergySandpileSystem` runs with its defaults
- **THEN** the quadrupole energy, the dumbbell energy and angular momentum, or the number of grains stay constant
  within the tolerance of the solver

#### Scenario: Published fixed points and orbits
- **WHEN** `ImpulsiveOscillatorSystem`, `RelativisticOrbitSystem`, `DeformableActiveParticlesSystem`, or `ForestDiebackSystem` runs from
  the states of its analytic solution
- **THEN** it follows the exact periodic orbit, the precession period, the straight or circular motion, or the root of
  its balance equation that the source derives

### Requirement: Variants of billiards, pendulum, and synchronization systems
`billiards` SHALL take the shape `'three_disk'`, the open billiard of three discs, `ParametricPendulumSystem` SHALL take
the direction `'horizontal'` of the pivot, `AggregateAveragingSynchronizationSystem` SHALL take the Bernoulli map and a
delay of the coupling, and `TopologicalKuramotoSystem` SHALL take the model `'NLT'`. The defaults SHALL keep the
earlier behaviour of every system.

#### Scenario: Chaotic scattering
- **WHEN** a particle comes towards the centre of the three-disk table along the line through the centre of a disc
- **THEN** it bounces once and goes straight back, and other directions give several bounces

#### Scenario: Delayed synchronization
- **WHEN** two Bernoulli maps of slope 1.5 are coupled with a delay
- **THEN** they synchronize exactly for the couplings whose linear transverse map is stable, and not outside them

#### Scenario: Nodes-Links-Triangles
- **WHEN** `TopologicalKuramotoSystem` runs at a weak coupling with the models `'NL'` and `'NLT'`
- **THEN** the node phases synchronize in the first and stay incoherent in the second

### Requirement: Audited cooperation systems of Argun and of game transitions
The library SHALL provide in `social/cooperation` Argun's evolutionary iterated prisoner's dilemma on a lattice
`IteratedLatticeDilemmaSystem` (Argun et al. 13.2 and 13.3) and evolutionary dynamics with game transitions
`GameTransitionsSystem` (arXiv 1905.10269).

#### Scenario: Best reply in the iterated dilemma
- **WHEN** the years in prison of every strategy `n` against a strategy `m` of a ten-round game are computed
- **THEN** the fewest years come from `n = m - 1`

#### Scenario: Three regimes of two strategies
- **WHEN** `IteratedLatticeDilemmaSystem` with only the extreme strategies runs at `R = 0.82`, `0.84`, and `0.86`
- **THEN** cooperation dominates, coexists with defection, and vanishes

#### Scenario: Transitions favour cooperation
- **WHEN** `GameTransitionsSystem` runs under pairwise comparison with `b1 - b2 > 2 c`, with and without transitions
- **THEN** cooperators take over with transitions and die out with game 1 alone

### Requirement: Audited organization systems of Chesney and Meadows
The library SHALL provide in `social/organizations` Chesney's Ajani's Choice `AjanisChoiceSystem` (Chesney 3.3 and 3.8)
and Namrata's Family `SupplyChainDiffusionSystem` (4.9 and 4.10), and Meadows' watchmakers `watchmakers` (chapter 3),
policy resistance `PolicyResistanceSystem`, and drift to low performance `DriftToLowPerformanceSystem` (chapter 5).

#### Scenario: Underpayment needs plentiful workers
- **WHEN** `AjanisChoiceSystem` runs with more workers than jobs and with fewer
- **THEN** workers are paid below the minimum wage only in the first case

#### Scenario: Power in supply chains
- **WHEN** a buyer with two suppliers and a buyer with one adopt good working conditions
- **THEN** the suppliers whose outflow is below the buyer's inflow adopt, and a single supplier never does

#### Scenario: Hierarchy of the watchmakers
- **WHEN** `watchmakers` runs for 20,000 actions with an interruption probability of 1%
- **THEN** Hora finishes a watch about every 1173 actions and Tempus none

#### Scenario: Eroding goals
- **WHEN** `DriftToLowPerformanceSystem` runs with eroding goals, absolute standards, and an upbeat bias
- **THEN** the performance drifts down, holds, and drifts up

### Requirement: Audited engineering and computer science systems are self-contained
The library SHALL provide, as system classes built from the general classes of the core, the engineering and
computer science systems of the reference audit that the core supports. The module of every system SHALL define the
elements, interactions, views, and helpers that only this system uses. Every system SHALL have tests of a known result
of its source, a gallery example, and an inventory entry with its sources and sections.

#### Scenario: Published waveforms
- **WHEN** `MemristiveMixedModeOscillatorSystem`, `MagneticLevitationSystem`, or `VibratingTableSystem` runs with its defaults
- **THEN** it settles on the mixed-mode oscillation `2^11` of period near 7.8, follows the closed-form periodic
  velocity, or vibrates steadily at the supply frequency close to its linearized model

#### Scenario: Control and synchronization
- **WHEN** `MinimumTimeControlSystem` steers a free particle from `(3, 2)`, or `CoupledColpittsSystem` runs with and without
  coupling
- **THEN** the particle reaches the origin near the time `2 + 2 sqrt(5)` and stays, or the phases drift apart without
  coupling and stay locked for `k = 0.4`

### Requirement: Shared realizations live in common and general packages
A realization that several packages of one field share SHALL live in `skcomplex.systems.<field>.common`, grouped in
family packages such as `particles`, `oscillators`, `excitable`, or `forecasting`, with no loose modules beside the
families, and only that field's packages import it. A realization that several fields share SHALL live in a concept
subpackage of `skcomplex.systems.general`.

#### Scenario: Order book from the library
- **WHEN** the finance systems build their order book, and an engineering system pairs riders with cars
- **THEN** both use `MatchingInteraction` of `skcomplex.systems.general.matching`, the order book binds it to bids,
  asks, money, and goods with `rule='continuous'`, and the earlier of two same-limit sell orders trades first

#### Scenario: No copy across fields
- **WHEN** the ecology meadow and the economics commons systems are built
- **THEN** both build foraging and regrowth from the core `Interaction` with `UpdateLaw` rules and from
  `BirthDeathInteraction` of `skcomplex.systems.general.agents`

### Requirement: A field without shared code has no common package
A field whose packages share no code SHALL have no `common` package.

#### Scenario: Fields without a common package
- **WHEN** a user lists the `common` packages of `skcomplex.systems`
- **THEN** every one holds a realization that at least two packages of its field import

### Requirement: The evolutionary game defines its own softmax choice
`EvolutionarySKGameSystem` SHALL define its softmax choice in its system package rather than import it from another
field's realizations.

#### Scenario: Softmax choice of the evolutionary game
- **WHEN** a user reads the imports of the package of `EvolutionarySKGameSystem`
- **THEN** its softmax choice is defined in that package, and no realization of another field is imported

### Requirement: The k-body coupling tensor is a drawn parameter
The coupling tensor of `HigherOrderRandomLotkaVolterraSystem` SHALL have the mean, variance, and correlation of Eqs. 4
and 5 of Sidhom and Galla (2024), and SHALL be a shaped parameter drawn by the system class from its `random_state`, so
a schedule or an experiment changes it.

#### Scenario: Random community
- **WHEN** the system runs with its defaults, the equations, scaling, and parameters of Sidhom and Galla (2024, arXiv
  2409.10990), over 20 seeds
- **THEN** every abundance stays non-negative and finite, and the mean fraction of surviving species matches the
  paper's result at those parameters within its stated precision: 200 species, `mu = -4`, `sigma = 1`, and `gamma = 0`
  give 0.928 from its Eq. 17, and the paper states no number, so the check allows 0.02, three standard errors of 20 seeds

### Requirement: Gauge observables of matrix links
The catalog entry of `LatticeYangMillsSystem` SHALL declare the mean plaquette and the Polyakov loop as observables, and
`gauge_observables` SHALL measure Wilson loops of given extents and the Polyakov loop of matrix links.

#### Scenario: Gauge-invariant loops of matrix links
- **WHEN** a random gauge transformation is applied to random SU(2) or SU(3) links
- **THEN** the 2 × 1 Wilson loop and the Polyakov loop are unchanged within 1e-12

### Requirement: Victory probabilities of the nonlinear pairwise group conflict
The victory probability of `NonlinearPairwiseGroupConflictSystem` SHALL be the group Fermi rule, the local rule
normalized by the payoffs of both groups, or the Tullock contest function. The inventory SHALL record the system as
implemented.

#### Scenario: Every victory probability runs
- **WHEN** the system runs with the group Fermi rule, the normalized local rule, and the Tullock contest function, and a
  user reads its inventory entry
- **THEN** every run keeps the total density one, and the entry has the status implemented

### Requirement: Cellular Potts lattices and observables
`CellularPottsSystem` SHALL run on a periodic square lattice with the Moore neighbourhood, a triangular lattice, or a
disordered lattice, the periodic Voronoi tessellation of jittered points with contacts weighted by side length over the
mean and sites of their Voronoi area. Its catalog entry SHALL declare the share of homotypic contacts and the mean
relative deviation of the areas from the target as observables.

#### Scenario: Area constraint holds
- **WHEN** the tissue runs 200 sweeps on any of the three lattices
- **THEN** no cell vanishes and the mean relative deviation of the areas after 50 sweeps is below 0.1

### Requirement: Audited maps and flows after Dilão
The library SHALL provide in `mathematics/dynamical_systems`, after Dilão, the CDN map `CDNMapSystem`, the Lozi map
`LoziMapSystem`, the conservative Hénon map `ConservativeHenonMapSystem`, the Langford and Thomas flows `langford` and
`thomas`, the hyperchaotic Rössler flow `HyperchaoticRosslerSystem`, and the Ikeda delay equation `ikeda`.

#### Scenario: Hyperchaos
- **WHEN** the Lyapunov spectrum of `HyperchaoticRosslerSystem` is computed over 2000 time units
- **THEN** its two largest exponents are near 0.11 and 0.02

#### Scenario: Delay bifurcation
- **WHEN** `ikeda` runs with `a tau` below and above `π / 2`
- **THEN** it settles at `π` in the first case and oscillates about it in the second

### Requirement: Audited physics systems of celestial mechanics, climate, and synchronization
The audited physics systems SHALL also include `KeplerianDumbbellSystem` and `RelativisticOrbitSystem` in
`physics/celestial_mechanics`, `ForestDiebackSystem`, `SocialForestDiebackSystem`, `LeadingFollowingCascadeSystem`, and
`PopulationPollutionSystem` in `physics/climate`, and `RosslerDrivenLorenzSystem` and `AdaptiveKuramotoSystem` in
`physics/synchronization`.

#### Scenario: Self-organization and synchronization
- **WHEN** `SelfOrganizedBranchingSystem`, `RosslerDrivenLorenzSystem`, or `AdaptiveKuramotoSystem` runs long enough
- **THEN** the branching probability settles at 1/2, the two driven Lorenz copies converge for a coupling above the
  critical value and not below it, and identical oscillators split into frequency clusters

### Requirement: Audited physics systems of criticality, fluids, and particles
The audited physics systems SHALL also include `FixedEnergySandpileSystem`, `ZhangSandpileSystem`, and
`SelfOrganizedBranchingSystem` in `physics/criticality`, `HPPLatticeGasSystem` in `physics/fluids`,
`InertialActiveBrownianParticlesSystem`, `ActivePolymerSystem`, and `DeformableActiveParticlesSystem` in
`physics/active_matter`, and `AnisotropicBrownianParticlesSystem` and `RigidDimersSystem` in `physics/soft_matter`.

#### Scenario: Statistical laws of particles
- **WHEN** `InertialActiveBrownianParticlesSystem`, `ActivePolymerSystem`, `AnisotropicBrownianParticlesSystem`, or `RigidDimersSystem`
  runs
- **THEN** the projection of the velocity on the orientation, the motion of the centre of mass, the decorrelation of
  the axes and the body-frame diffusion, and the diffusion of the centre and the rod match their analytic forms

### Requirement: Vicsek variants
`vicsek` SHALL take a number of nearest neighbours, a vision cone, and a delay of the alignment, negative for a linear
prediction, and its defaults SHALL keep its earlier behaviour.

#### Scenario: Vicsek variants
- **WHEN** `vicsek` aligns with the 8 nearest neighbours rather than the nearest one, or with a delay of 25 steps or
  a prediction 2 steps ahead
- **THEN** the flock orders more with more neighbours, and the long and negative delays leave fewer neighbours around
  every particle than no delay

#### Scenario: Variants that do not combine
- **WHEN** `vicsek` gets both a number of nearest neighbours and a vision cone
- **THEN** a parameter error names the two options

### Requirement: Audited two-level cooperation systems
The library SHALL provide in `social/cooperation` Cooney's two-level replicator equation `TwoLevelReplicatorSystem`
with the additively separable pairwise group conflict as its option `victory` (arXiv 2405.18419 Eq. 3.3 and section 5),
and the finite two-level birth-death process `TwoLevelBirthDeathSystem` (arXiv 2405.18419 section 3.1 and appendix
A.1).

#### Scenario: Threshold of group selection
- **WHEN** `TwoLevelReplicatorSystem` with `G(z) = z` runs from a uniform density above and below `lambda* = c + q - p`
- **THEN** the mean fraction of punishers tends to `1 - (c + q - p) / lambda` above it and to 0 below it

### Requirement: Audited human mobility systems
The library SHALL provide in `social/organizations` the exploration and preferential return
`ExplorationPreferentialReturnSystem` and the container model `ContainerMobilitySystem` of human mobility (arXiv
2109.07381).

#### Scenario: Scales of mobility
- **WHEN** `ContainerMobilitySystem` runs with the probabilities of travel 0.6, 0.3, and 0.1
- **THEN** the displacements happen at the three levels with these shares and grow with the level

### Requirement: Audited engineering systems
The audited engineering systems SHALL include `MemristiveMixedModeOscillatorSystem` and `CoupledColpittsSystem` in
`engineering/circuits`, `MagneticLevitationSystem` and `VibratingTableSystem` in `engineering/mechatronics`,
`MinimumTimeControlSystem` in `engineering/control`, `GrainStorageSystem` in `engineering/processes`, and
`LightEmittingRobotsSystem` in `engineering/robotics`.

#### Scenario: Stocks and robots
- **WHEN** `GrainStorageSystem` runs, or `LightEmittingRobotsSystem` runs with delays of 10 s and -10 s
- **THEN** the stock oscillates and settles at `6000 / (1 + 0.025 * 5)`, and the robots gather with the delay and
  spread with the prediction

### Requirement: Audited computer science automata
The audited computer science systems SHALL include `FredkinReplicatorSystem`, `TuringMachineSystem`,
`SmallWorldLifeSystem`, `DNAComputationSystem`, and `lenia` in `computer_science/automata`.

#### Scenario: Machines and automata
- **WHEN** `TuringMachineSystem`, `FredkinReplicatorSystem`, `SmallWorldLifeSystem`, `DNAComputationSystem`, or `lenia` runs
- **THEN** the busy beaver halts after 13 steps with six ones, the pattern reappears four times at the powers of two,
  the unrewired network follows the Game of Life, the filtered strands are the only Hamiltonian path, and Orbium
  glides with a steady mass while one step follows equation 1
