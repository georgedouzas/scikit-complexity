## RENAMED Requirements

- FROM: `### Requirement: The next-generation reservoir reuses the analysis readout`
- TO: `### Requirement: The next-generation reservoir reuses the identified readout`

## MODIFIED Requirements

### Requirement: Ready-made systems are classes
Every ready-made system SHALL be a class on `BaseSystem`, or on a general system of `skcomplex.systems.general` such as
`ReactionNetworkSystem`, `DynamicalSystem`, `NetworkDynamicalSystem`, `ReactionDiffusionSystem`, or `StockFlowSystem`,
in the module of its subfield. It SHALL take its model parameters and its run settings `until`, `dt`, `observables`,
`invariants` and `random_state` as arguments of its constructor, which `simulate` reads, and SHALL hold none of these
settings as a class attribute. It SHALL give its topics as the private class attribute `_topics` and its references as
a References section of its docstring, as scikit-learn keeps references in docstrings. `all_systems()` SHALL find
every such class, and SHALL list no general system of `skcomplex.systems.general`, which has no field.

#### Scenario: Browse the catalog
- **WHEN** a user calls `all_systems(field='biology')` or `all_systems(field='biology/ecology')`
- **THEN** the result holds the name and class of every system of that field or subfield, each class gives its field
  through `get_field()`, and its docstring lists its references in a References section

#### Scenario: Create by name
- **WHEN** a user builds `LotkaVolterraSystem(a=0.2)`, imported from `skcomplex.systems.biology.ecology`
- **THEN** the result is a system that `simulate` runs like the same system built from its components, to the tuned
  end time that is the default of its parameter `until`

### Requirement: Specific realizations live in the system library
The library SHALL hold every specific realization of a core primitive or a general analysis, and every recipe, in its
own private module of the system package that uses it, next to the system definitions, exported from that package. A
realization that several packages of one field share SHALL live in `skcomplex.systems.<field>.common`, grouped in family
packages such as `particles`, `oscillators`, `excitable`, or `forecasting`, with no loose modules beside the families,
and only that field's packages import it. A realization that several fields share SHALL live in a concept subpackage of
`skcomplex.systems.general`. A realization SHALL be a subclass of a general core class, even a pure renaming, and no
field SHALL define the same realization twice. A field whose packages share no code SHALL have no `common` package. A
system class whose mechanism the core provides SHALL use the core class and keep only what is its own.

#### Scenario: Order book from the library
- **WHEN** the finance systems build their order book, and an engineering system pairs riders with cars
- **THEN** both use `MatchingInteraction` of `skcomplex.systems.general.matching`, the order book binds it to bids,
  asks, money, and goods with `rule='continuous'`, and the earlier of two same-limit sell orders trades first

#### Scenario: Potential from the library
- **WHEN** a user imports the Lennard-Jones potential from `skcomplex.systems.physics.common.particles`
- **THEN** it is a realization built on the core `Interaction`, and the existing LAMMPS agreement tests pass with it

#### Scenario: Realization of one package
- **WHEN** only the climate systems use `early_warning`
- **THEN** it lives in `skcomplex.systems.physics.climate`

#### Scenario: No copy across fields
- **WHEN** the ecology meadow and the economics commons systems are built
- **THEN** both build foraging and regrowth from the core `Interaction` with `UpdateLaw` rules and from
  `BirthDeathInteraction` of `skcomplex.systems.general.agents`

### Requirement: Pair potentials for particle groups
The physics module SHALL provide Lennard-Jones and soft-sphere pair interactions with a cutoff, built on the core
`Interaction` with rates of the second derivative of the positions, which run on the native solvers and on the LAMMPS backend.

#### Scenario: Lennard-Jones minimum
- **WHEN** two members interact through a Lennard-Jones potential with `sigma = 1`
- **THEN** the force between them is zero at the distance `2 ** (1 / 6)`

### Requirement: Langevin thermostat
The physics module SHALL provide a Langevin thermostat that adds drag and random forces to a particle group, built on
its `RelaxationTimeInteraction`, an `Interaction` with the `RateLaw` of rate `(goal - x) / time` acting on the first derivative
of the position, which runs on the native SDE solvers and on the LAMMPS
backend.

#### Scenario: Equilibrium temperature
- **WHEN** an ideal gas starts at temperature 0.5 under a Langevin thermostat whose `temperature` is 2
- **THEN** its kinetic temperature approaches 2 within 5 percent after many relaxation times

### Requirement: Repeated agent economy systems
The library SHALL provide `GoodsTradersSystem`, `shops`, `barter`, `order_book`, `TragedyOfTheCommonsSystem`, and
`ridesharing` as system classes, each with a curated gallery example. Each SHALL be a `System` under discrete
time with a phases schedule, with agents as elements with update rules in groups, built on the matching of
`skcomplex.systems.general.matching`, transfer and invariant laws, and `skcomplex.systems.economics.common.exchange`,
and none SHALL add a core primitive.

#### Scenario: Barter reaches the contract curve
- **WHEN** `barter` runs Edgeworth exchange between two traders with Cobb-Douglas preferences until no trade improves
  both
- **THEN** the final allocation lies on the contract curve within 2% of the total endowment

#### Scenario: Commons collapse
- **WHEN** `TragedyOfTheCommonsSystem` runs with more herders than the meadow carries and no regulating adaptive parameter
- **THEN** the grass falls below a tenth of its capacity and the herd shrinks after it

#### Scenario: Trades conserve goods
- **WHEN** `GoodsTradersSystem` runs for 50 steps with an invariant on the total of each good
- **THEN** no invariant is violated, since every trade is a transfer between two agents

### Requirement: Group mechanisms run as symbolic groupings
`GalamMajoritySystem` and `PublicGoodsGameSystem` SHALL be built on an `Interaction` with symbolic laws along `RandomPartition(k)`, and SHALL agree with
their previous trajectories over 20 seeds. Kolkata and the minority game SHALL keep their agent forms.

#### Scenario: Galam on the symbolic grouping
- **WHEN** `GalamMajoritySystem` runs from a share of 0.6 for 20 steps over 20 seeds
- **THEN** the mean final share agrees with the previous agent form within the standard error of the 20 seeds

### Requirement: The generalized Lotka-Volterra matrix is a parameter
`GeneralizedLotkaVolterraSystem` SHALL hold its interaction matrix as a shaped parameter of an `Interaction`, so a
schedule or an experiment changes it, and SHALL keep its trajectory.

#### Scenario: Rebuilt community keeps its trajectory
- **WHEN** `GeneralizedLotkaVolterraSystem` runs with its catalog defaults
- **THEN** its trajectory equals the trajectory of the previous constant matrix within 1e-10

#### Scenario: Matrix swept by an experiment
- **WHEN** a grid experiment sets the matrix parameter to two matrices that differ off the diagonal
- **THEN** the two members of the experiment differ in their final abundances

### Requirement: Field couplings are interactions
`legion` and `NanotubeGapJunctionExchangeSystem` SHALL write the coupling of their fields with an `Interaction` along the edges of their space, so
`TermanWangElement` and `ExchangingCellElement` hold only the dynamics of one site, and SHALL keep their trajectories.

#### Scenario: Rebuilt couplings keep the trajectories
- **WHEN** `legion` and `NanotubeGapJunctionExchangeSystem` run with their catalog defaults
- **THEN** the trajectory of `NanotubeGapJunctionExchangeSystem` equals that of the previous elements within 1e-10, and the
  rates of `legion` equal those of the previous elements within 1e-12 at many random states, with its trajectories
  equal within 1e-10 over a short window before rounding grows

### Requirement: Kinetic equations of gases and plasmas
The library SHALL provide the spatially inhomogeneous Boltzmann equation, its BGK system, the Vlasov-Poisson equation
with Landau damping and two-stream set-ups, and the local Enskog equation as system classes under
`physics/fluids` (Bellomo et al. 2017 §2.2–2.3), built on `PhaseSpace`, the physics `AdvectionInteraction` with a `RateLaw` of a
divergence, `EncounterInteraction`, and the physics `RelaxationTimeInteraction` with a `RateLaw`. The inventory SHALL record them as implemented.

#### Scenario: Sod shock tube near the fluid limit
- **WHEN** the BGK system runs the Sod shock tube in one position and one velocity dimension at a Knudsen number of 1e-4
- **THEN** the density moment at time 0.2 matches the exact Euler solution within 2% in the L1 norm

#### Scenario: Landau damping system
- **WHEN** the Vlasov-Poisson system runs with its default Landau damping set-up
- **THEN** the measured damping rate of the electric energy lies within 5% of 0.1533, and the system passes the
  conformance suite

### Requirement: Static systems
The library SHALL provide `LQCellSurvivalSystem` in `biology/oncology`, `RandomEnergySystem` and `ContinuumPercolationSystem`
in `physics/statistical_mechanics`, `OligopolyEquilibriaSystem` in `economics/markets`, `VonThunenSystem` in
`economics/resources`, `GravityUrbanScalingSystem` in `social/organizations`, and `MandelbrotLeastEffortSystem` in
`social/language`, as static system classes that run through `simulate` and sweep
their parameters through `sweep`.

#### Scenario: Fractionation
- **WHEN** `LQCellSurvivalSystem` evaluates 30 fractions of 2 Gy with `alpha/beta = 10`
- **THEN** the biologically effective dose is 72 Gy (Padmanabhan et al. 2021 Eq. 6.8), and the dose-protraction factor
  of a constant dose rate tends to 1 as the delivery time tends to 0

#### Scenario: Glass transition
- **WHEN** a `sweep` sweeps the temperature of `RandomEnergySystem` with `N = 20` over 10 replicates
- **THEN** the entropy follows `ln 2 - 1/(4 T^2)` above `T_g = 0.6006` and stays below 0.1 at `T = 0.3`

#### Scenario: Mixed price equilibrium
- **WHEN** `OligopolyEquilibriaSystem` solves the pricing game of `m` firms with loyal share `alpha` and switchers
  `beta = 1 - m alpha`
- **THEN** the symmetric equilibrium price distribution is `F(P) = 1 - (alpha (1 - P)/(beta P))^(1/(m - 1))` on
  `[alpha/(alpha + beta), 1]`, and each firm's expected profit is `alpha` (Forrest 2018 Lemma 20.1)

#### Scenario: Von Thünen rings
- **WHEN** `VonThunenSystem` assigns the cells of a plain around one market to the crop of highest bid rent
  `Y_i (p_i - c_i) - Y_i f_i d` at distance `d`, after Giordano (2024, arXiv 2407.02181 §7)
- **THEN** the land use forms concentric rings whose boundaries lie where the bid rents of neighbouring crops are equal,
  within one cell, and raising a crop's transport rate `f_i` shrinks its ring

#### Scenario: Percolation threshold
- **WHEN** a `sweep` sweeps the filling factor of `ContinuumPercolationSystem` over 0.8 to 1.5 for two sizes
- **THEN** the spanning probabilities that `clusters` gives cross between filling factors 1.0 and 1.25

#### Scenario: Urban scaling exponent
- **WHEN** a `sweep` runs `GravityUrbanScalingSystem` at five populations from 100 to 1600 with area exponent `alpha`
  and interaction exponent `gamma < 2`, and `scaling(..., kind='power')` fits the total interaction against the
  population
- **THEN** the fitted exponent is within 0.05 of `2 - alpha gamma / 2`, for one seed up to `gamma = 1` and for totals
  averaged over seeds at `gamma = 1.5`, where close pairs make single cities heavy-tailed

#### Scenario: Least-effort frequencies
- **WHEN** `MandelbrotLeastEffortSystem` solves for word costs `c_i = log(i + 1)`
- **THEN** the probabilities follow `(i + 1)^-lambda` with the solved `lambda` within 1e-9, and the ratio of cost to
  entropy at the solved `lambda` is lower than at `lambda ± 0.1`

### Requirement: Dynamic equilibrium, satisfiability, and search systems
The library SHALL provide the fictitious play of `OligopolyEquilibriaSystem` with `dynamics='fictitious-play'`, built on
`ChoiceInteraction` and the economics `PayoffLearningInteraction`, `perceptron_satisfiability` in `computer_science/neural_networks`,
built on `SatisfiabilityInteraction`, and `EvolutionaryOptimisersSystem` in `computer_science/evolutionary_computation`,
built on `OptimizationInteraction` and on `AnnealingInteraction` with cooling, all under discrete time.

#### Scenario: Fictitious play of a discretised duopoly
- **WHEN** `OligopolyEquilibriaSystem` runs with `dynamics='fictitious-play'` for 2000 rounds
- **THEN** the empirical distribution of prices is within 0.2 of `F(P)` in the Kolmogorov distance

#### Scenario: Satisfiable fraction
- **WHEN** a `sweep` runs `perceptron_satisfiability` at `N = 15` and `N = 21` over 20 replicates
- **THEN** the share of satisfiable replicates against `p/N` falls from above 0.9 at 0.5 to below 0.1 at 1.2

#### Scenario: Algorithms compared
- **WHEN** `EvolutionaryOptimisersSystem` runs differential evolution, particle swarm, and annealing on Rastrigin for 100
  generations with the same seed
- **THEN** every run reports a best value that never increases, and differential evolution ends below 1e-3

### Requirement: Dry active nematics
The library SHALL provide `DryActiveNematicsSystem` under the field path `physics/active_matter` as a system class
built only from public names, an `Element` with one member at every site of a lattice under continuous time: a conserved density coupled to a
symmetric traceless alignment tensor, with an active current along the divergence of the tensor (1207.2929 §II.2). The
inventory SHALL list it as implemented.

#### Scenario: Dry active nematic conserves density
- **WHEN** `DryActiveNematicsSystem` runs on a periodic lattice for 100 time units
- **THEN** the total density stays constant within 1e-10 relative error

### Requirement: Acausal component library
The library SHALL provide the electrical components, whose constraints join the nodes of a circuit, in
`skcomplex.systems.engineering.common.electrical`, and the thermal components in
`skcomplex.systems.engineering.control`.

#### Scenario: Connector from the library
- **WHEN** a user imports the electrical components from `skcomplex.systems.engineering.common.electrical`
- **THEN** each is an `Interaction` whose constraint laws add into the balance of the nodes it joins, and no module of
  the core names them

#### Scenario: Component Chua circuit
- **WHEN** Chua's circuit is assembled from the electrical components with the values of `chua`
- **THEN** its capacitor voltages follow the trajectory of `chua` within the tolerance of its test

### Requirement: Lattice gauge system samples the Wilson action
The library SHALL provide `LatticeGaugeFieldsSystem` in `physics/waves`, after Schwichtenberg (2020 §2.1, §4.4). With its
default Monte Carlo dynamics, it SHALL sample the Wilson action of U(1) or Z_N link angles on the cell complex of a
periodic lattice under discrete time, through `WilsonSamplingInteraction`, an `Interaction` whose `ObjectiveLaw` is the action, in its
package, and its catalog entry SHALL declare the mean plaquette as an observable.

#### Scenario: Plaquette against the exact result
- **WHEN** `LatticeGaugeFieldsSystem` runs with its defaults, U(1) on a periodic 32 × 32 lattice at β = 2, after its
  transient
- **THEN** the mean plaquette observable is within 0.01 of `I_1(2) / I_0(2) ≈ 0.698`

#### Scenario: Gauge-invariant run
- **WHEN** a random gauge transformation is applied to the initial links before a Monte Carlo run with a fixed seed
- **THEN** the mean plaquette series equals the series of the untransformed run within 1e-12

### Requirement: Gauge network agents
The library SHALL provide `GaugeNetworkAgentsSystem` in `social/opinion_dynamics`, after Mihaylov and Cacciatori (2025,
arXiv 2509.01581): agent phases on the nodes of a network and connections on its edges, the agents relaxing towards
their neighbours' transported phases through `TransportedCouplingInteraction`, an `Interaction` along the edges, in
its package, so frustrated loops prevent global agreement.

#### Scenario: Frustration blocks agreement
- **WHEN** `GaugeNetworkAgentsSystem` runs on a ring of 12 agents with a flat connection and with a total flux of pi around
  the ring
- **THEN** the flat ring reaches agreement with zero energy, and the frustrated ring keeps a residual energy and a twist

### Requirement: Multiscale network systems
The library SHALL provide `PopularitySimilarityNetworkSystem` in `mathematics/networks` and `UrbanScalingInteractionsSystem` in
`social/organizations`, both grown by an `Interaction` with `UpdateLaw('add-node', ...)` and attachment weights of the hyperbolic distance, each
with a curated gallery example and an inventory entry tagged with the system it builds.

#### Scenario: Hyperbolic degrees
- **WHEN** `PopularitySimilarityNetworkSystem` grows 2000 nodes with degree exponent 2.5, two edges, and temperature 0.2
- **THEN** the fitted degree exponent, as a mean over four seeds, is within 0.07 of the measured 2.69, against the 2.5 of
  the source, which an independent implementation of the published rule also reads high (2.71 over 16 seeds), and the
  clustering stays above 0.3

#### Scenario: Superlinear interactions
- **WHEN** `UrbanScalingInteractionsSystem` is swept over city size and its interactions are fitted by
  `scaling(..., kind='allometric')`
- **THEN** the exponent of the number of interactions is above 1, as Ribeiro and Netto (2024) review

### Requirement: Early-stage folding intermediate system
The library SHALL provide `early_stage_folding_intermediate` in `biology/systems_biology` (Konieczny et al. 2023
§3.7.1). Each residue's dihedral angles lie on an ellipse path on the Ramachandran map. The system SHALL project a native
structure onto the path by the shortest periodic distance, and SHALL sample each residue's cell of the path with the
heat-bath rule of `SequenceSamplingInteraction` from per-amino-acid probabilities estimated from the bundled structures.

#### Scenario: Projection onto the path
- **WHEN** the native structure of BPTI is projected onto the ellipse path
- **THEN** every projected pair of dihedral angles lies on the path within 1e-9 rad, and no point of a 3600-point
  sampling of the path is closer to the native pair than the projected one

#### Scenario: Sampled cells follow the sequence's probabilities
- **WHEN** the system samples the cells of a sequence for 300 units of time
- **THEN** each residue's frequency of each cell over the last 200 frames matches its amino acid's probability within
  0.15

### Requirement: Field realizations of merged interactions
A field that has its own term for a form of a core interaction SHALL hold it as a named subclass of that core class, in
the system module of its one user or in the field's `common` package when several packages share it. Fields without
such a term SHALL use the core class with its function. The realization SHALL keep the arguments, checks, and hooks
the form had in the core, and its tests SHALL move with it.

#### Scenario: Relaxations by field
- **WHEN** the physics Langevin thermostat and BGK, the engineering optimal velocity, the chemistry reactors, the
  neuroscience populations, and the food sector of economics relax a state towards a goal
- **THEN** they use `RelaxationTimeInteraction`, `SpeedAdaptationInteraction`, `MassExchangeInteraction`,
  `LeakyIntegrationInteraction`, and `PartialAdjustmentInteraction`, each a subclass of `Interaction` with a `RateLaw`,
  and every run keeps its trajectory

#### Scenario: Transport by field
- **WHEN** the heat, fluid, ocean, and gel systems diffuse or advect a field, and the multilevel selection and forest
  size systems carry a density along a trait or a size
- **THEN** physics uses `DiffusivityInteraction` with a `RateLaw` and `AdvectionInteraction` with a `RateLaw` of a
  divergence, social `SelectionDriftInteraction`, and biology `SizeGrowthInteraction`, both with a `RateLaw` of a
  divergence

#### Scenario: Pulses, kicks, and fractions
- **WHEN** the circuit, magnetic levitation, and minimum-time control systems pulse a state, the impulsive oscillator
  kicks it, and radiotherapy gives dose fractions
- **THEN** they use `PulseInteraction`, `KickInteraction`, and `IrradiationInteraction`, each a subclass of
  `Interaction` with an `EventLaw` whose guard is `periodic_guard`, and every event falls at the time it fell before

#### Scenario: Learning and price search in economics
- **WHEN** the oligopoly, Brock-Hommes, perishables, El Farol, and minority systems score options, and the shops search
  their prices
- **THEN** they use `PayoffLearningInteraction` of `skcomplex.systems.economics.common.learning` and `PriceAdjustmentInteraction`
  of `skcomplex.systems.economics.markets`, both subclasses of `Interaction` with an `UpdateLaw`

#### Scenario: Physics-only interactions
- **WHEN** the squirmers and the coupled traps move spheres through a Stokes fluid, and the metric cosmologies solve the
  field equations of an ansatz
- **THEN** they use `StokesianMobilityInteraction` of `skcomplex.systems.physics.common.particles` and
  `EinsteinFieldEquationsInteraction` of `skcomplex.systems.physics.cosmology`

### Requirement: Recipes of one field live in that field
A recipe that leaves the core and serves one field SHALL live in that field with its arguments, checks, reports, and
tests: toppling in `physics.common.avalanches`, the policy rule in `economics.common.policy`, spacetimes and geodesics
in `physics.common.relativity`, population search and satisfiability in their computer science packages, zone flocking
in `biology.collective_behaviour`, and the region and holonomy scores in their sampling modules.

#### Scenario: Sandpile and fault from one physics family
- **WHEN** the sandpile, criticality, and fault systems build their avalanches
- **THEN** all use `TopplingInteraction` of `skcomplex.systems.physics.common.avalanches`, and their avalanche
  statistics equal those before the move

#### Scenario: Zones of a flock
- **WHEN** the Couzin flock and the leadership systems run with repulsion, orientation, and attraction zones
- **THEN** both use `ZoneCouplingInteraction`, their trajectories equal those before the move, and the core
  `Interaction` takes no argument `radii` or `clamp`

#### Scenario: Search and satisfiability in computer science
- **WHEN** `EvolutionaryOptimisersSystem` and `perceptron_satisfiability` run with the same seeds as before the move
- **THEN** their reports are the same, and no module of `skcomplex.core` holds an algorithm or constraint spec of either

#### Scenario: Policy rules in economics
- **WHEN** the banking, Mark-0, and commons systems set parameters from what they read every round
- **THEN** each uses `PolicyRuleInteraction` of `skcomplex.systems.economics.common.policy`, and its trajectory equals
  the one before the move

### Requirement: The next-generation reservoir reuses the identified readout
`NextGenerationReservoirSystem` SHALL take its readout from `identify(series, method='reservoir')` with a
next-generation reservoir and SHALL NOT fit a readout of its own.

#### Scenario: Agreement with the reservoir analysis
- **WHEN** `NextGenerationReservoirSystem` and the system that `identify` returns are fitted to the same series with the
  same settings, and both forecast from the end of that series
- **THEN** their forecasts over one Lyapunov time agree within 1e-6 of the attractor size
