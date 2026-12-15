# system-catalog Specification

## Purpose
Lists the registered systems and creates, describes, and runs them by name, importing only the systems that are used.

## Requirements

### Requirement: The documentation holds a browsable catalog
The documentation SHALL hold an index of every registered system by field and tag, with its description, generated from
`all_systems()`. Each system page SHALL show how to import the system class and list the element and interaction classes its system
uses.

#### Scenario: Index follows the catalog
- **WHEN** a system is registered
- **THEN** the next documentation build lists it in the index under its field and its tags

#### Scenario: System page
- **WHEN** a reader opens the page of `LotkaVolterraSystem`
- **THEN** it shows `from skcomplex.systems.biology.ecology import LotkaVolterraSystem`, and lists the element and interaction classes of its system

### Requirement: Systems are discovered with all_systems
`all_systems(field=None, topics=(), tags=None, extras=None)` SHALL return the name and class of every ready-made
system, in the role of `sklearn.utils.all_estimators()`. Selecting by field, topics, or extras SHALL read the class
definitions statically and import only the modules of the systems it returns. Filtering by capability tags SHALL import
the systems it filters.

#### Scenario: Listing by field without imports
- **WHEN** a user calls `all_systems(field='physics/mechanics')` in a fresh interpreter
- **THEN** the systems of that field are returned, and no module of another subfield is imported

#### Scenario: Filtering by capability
- **WHEN** a user calls `all_systems(tags={'randomness': 'stochastic', 'space': 'network'})`
- **THEN** every listed system has those tags

### Requirement: Ready-made systems name their seed random_state
Every ready-made system that draws values when prepared SHALL take the seed of those draws as `random_state`, or as a
name that says what it fixes, such as `landscape_seed` for a fitness landscape. The docstring of
`simulate(random_state=)` and the user guide SHALL say that it seeds the dynamics only, while the system's own
`random_state` seeds what it draws when prepared.

#### Scenario: One name
- **WHEN** the signatures of all ready-made systems are read
- **THEN** none has a parameter named `seed`

#### Scenario: Reproducible flock
- **WHEN** a `VicsekSystem(random_state=4)` simulates twice with `random_state=1`
- **THEN** both trajectories are identical

### Requirement: Coevolving networks start with the degrees of their initial network
The coevolving voter and join-a-club systems SHALL start the degree of every agent at its degree in the initial
network, so the first frame records it.

#### Scenario: Initial degrees
- **WHEN** a `VoterSystem(network='coevolving', n_voters=200, mean_degree=4)` simulates
- **THEN** the degrees of frame 0 sum to twice the number of initial edges

### Requirement: Lattice samplers choose a schedule that fits the lattice
A ready-made lattice system whose solver is `'auto'` SHALL run on periodic lattices of odd side, and an explicit
schedule that cannot run SHALL raise an error that names how to choose another one through the `solver` setting.

#### Scenario: Odd Ising lattice
- **WHEN** `IsingSystem(81, temperature=2.0)` is prepared and simulated
- **THEN** it runs with the random sequential schedule

#### Scenario: Explicit checkerboard on an odd lattice
- **WHEN** an Ising system of side 81 sets a Metropolis solver with the checkerboard schedule and is prepared
- **THEN** a validation error names `solver=MetropolisSolver(moves=..., schedule='random-sequential')`

### Requirement: Pólya urns draw once per step in discrete time
`PolyaUrnSystem(time='discrete')` SHALL draw exactly one ball in every urn per step, and its docstring SHALL say that
in continuous time the draws happen at the times of a Poisson process of rate 1.

#### Scenario: Two reds in two draws
- **WHEN** many urns with `balls=(1, 1)` run two discrete steps
- **THEN** the share with two balls added to the first colour is close to 1/3

### Requirement: Galton Watson offspring laws and generation sizes
`GaltonWatsonSystem` SHALL take a Poisson, geometric, or finite offspring law, and SHALL track the size of every
generation as one count when `individuals=False`.

#### Scenario: Geometric offspring
- **WHEN** a Galton Watson process with geometric offspring of mean 0.8 runs many times
- **THEN** the mean size of generation 3 is close to 0.8 cubed

#### Scenario: Cheap supercritical runs
- **WHEN** 400 runs with Poisson offspring of mean 2.5 over 12 generations run with `individuals=False`
- **THEN** they finish in a few seconds and their mean sizes match those of the individuals

#### Scenario: Finite law
- **WHEN** the offspring probabilities are `[0.25, 0.5, 0.25]`
- **THEN** the mean size of generation 1 from one individual is close to 1

### Requirement: West Brown Enquist runs scale with the vessels
`WestBrownEnquistSystem` SHALL run in a time that grows roughly with the number of vessels as its depth grows.

#### Scenario: One level deeper
- **WHEN** a network of branching ratio 2 runs at depth 7 and at depth 8
- **THEN** the second run takes less than four times as long as the first

### Requirement: Lattice spin systems record their energy
`IsingSystem`, `PottsSystem` and `XYSystem` SHALL record the observable `energy` at every frame, the total energy of
the configuration over the neighbour pairs of the lattice and, for Ising, the field term.

#### Scenario: Energy of the all up configuration
- **WHEN** `IsingSystem(8, J=1.0, h=0.3, initial='up')` runs at a low temperature
- **THEN** the energy at frame 0 is `-2 * 64 - 0.3 * 64`

#### Scenario: Energy of a flipped configuration
- **WHEN** the energy of an Ising configuration is compared with that of its global flip at `h=0`
- **THEN** the two energies are equal

### Requirement: Galam majority with sampled groups
`GalamMajoritySystem(groups='sample')` SHALL let every agent draw `group_size` agents uniformly with replacement each
round and adopt their majority, while `groups='partition'` SHALL keep the disjoint groups as the default.

#### Scenario: Mean of the sampled recursion
- **WHEN** many agents with share `p` of one opinion run one round with groups of three sampled with replacement
- **THEN** the new share is close to `3 p^2 - 2 p^3`

### Requirement: Logistic map ensembles
`LogisticMapSystem` SHALL take an array of initial values and iterate one map per value in one run, with the state
`map.x` of the shape of the array, and a scalar SHALL keep the state of shape `()`.

#### Scenario: Five maps at r of 2
- **WHEN** `LogisticMapSystem(x=np.linspace(0.01, 0.99, 5), r=2.0)` runs 50 steps
- **THEN** every map is close to the fixed point 0.5

### Requirement: Discrete-time random walks with boundaries
`RandomWalkSystem(time='discrete')` SHALL step every walker by `+1` with probability `bias` or `-1` otherwise once per
unit of time, starting at `start`, SHALL freeze a walker that reaches either end of `absorbing=(a, b)`, and SHALL map
a position to `max(floor, x + step)` when `floor` is given. `absorbing` and `floor` SHALL raise in continuous time.

#### Scenario: Gambler's ruin
- **WHEN** many fair walkers start at 3 with `absorbing=(0, 10)` and run until absorbed
- **THEN** the share absorbed at 10 is close to 0.3

#### Scenario: Floored walk
- **WHEN** walkers with `bias=0.4` and `floor=0` run long
- **THEN** no position is below 0 and the share at 0 is close to `1 - 0.4 / 0.6`

#### Scenario: Boundaries need discrete time
- **WHEN** `RandomWalkSystem(absorbing=(0, 10))` is prepared in continuous time
- **THEN** a `ValidationError` names `time='discrete'`

### Requirement: Pólya urns of any number of colours
`PolyaUrnSystem(balls=...)` SHALL hold one count per colour for two or more colours, with the state `urns.balls` of
shape `(n_urns, n_colours)`, and SHALL draw a colour with probability proportional to its count. `red` and `blue`
SHALL no longer be arguments.

#### Scenario: Dirichlet limit of three colours
- **WHEN** many urns with `balls=(1, 1, 2)` and `time='discrete'` run many draws
- **THEN** the share of the third colour has a mean close to 1/2 and a variance close to 1/20

### Requirement: Discrete laws of the Gibrat factor
`GibratProcessSystem` SHALL draw the growth factor from `factors` with probabilities `weights` when `factors` is
given, and from the normal law of `mu` and `sigma` otherwise.

#### Scenario: Multiplicative gamble
- **WHEN** many firms run 20 steps with `factors=(1.5, 0.6)` and `weights=(0.5, 0.5)`
- **THEN** the mean size grows close to `1.05^20` and the median size close to `0.9^10`

### Requirement: Langton's ant on given colours and on the plane
`LangtonsAntSystem` SHALL take initial colours, a start site and a heading, SHALL record the ant's position and
heading at every step, SHALL update only the ant's cell per step, and SHALL run on the unbounded plane when
`shape=None`.

#### Scenario: Highway on the plane
- **WHEN** the ant runs 12000 steps on the unbounded plane from a blank start
- **THEN** it runs in a few seconds and its last 104 steps move it by the period of the highway

#### Scenario: Plane and large torus agree
- **WHEN** the ant runs 5000 steps on the plane and on a torus too large to wrap
- **THEN** its positions are the same

### Requirement: Vectorised and variant Boolean networks
`RandomBooleanNetworkSystem` SHALL hold its nodes in one group with the state `nodes.x` of shape `(n_nodes,)`, SHALL
update them asynchronously, one random node at a time, when `update='asynchronous'`, and SHALL redraw the inputs and
tables every step when `annealed=True`.

#### Scenario: Large network
- **WHEN** a network of `10_000` nodes with `k=4` runs 50 steps
- **THEN** it runs in seconds and `nodes.x` has shape `(10_000,)`

#### Scenario: Annealed overlap
- **WHEN** two copies of an annealed network with `k=2` and `bias=0.5` start at a small distance
- **THEN** their distance follows the annealed approximation of Derrida and Pomeau

### Requirement: Branching avalanches are events
`SelfOrganizedBranchingSystem` SHALL record every avalanche as an `avalanche` event, whose profile holds the active
sites of every generation before the last, and SHALL hold in the state `tree.sigma` the dissipation of the last
avalanche that ended, the active sites that reached the last generation.

#### Scenario: Profiles of the avalanches
- **WHEN** `SelfOrganizedBranchingSystem(0.5, generations=10)` runs 1000 steps
- **THEN** it records at least one event, every profile starts with 1, has at most 10 entries and sums to the size
  of its event

#### Scenario: Balance of dissipation
- **WHEN** the system runs 10^5 steps from `p = 0.3`
- **THEN** the mean dissipation of the avalanches of the second half lies within 10 percent of 1

### Requirement: Forest fires are events
`ForestFireSystem` and `HexagonalForestFireSystem` SHALL record every fire as a `fire` event, the connected burning
sites in space and time, whose size is the number of trees that burn.

#### Scenario: Fires of a driven forest
- **WHEN** `ForestFireSystem((32, 32), growth=0.01, lightning=1e-3)` runs 500 steps
- **THEN** it records fire events whose sizes add up to the burning site steps of the finished fires

### Requirement: Forest fire boundary
`ForestFireSystem(boundary=...)` SHALL take `'periodic'` as the default, `'fixed'`, where no fire crosses the edge,
or `'reflecting'`, and SHALL raise a `ValidationError` for any other boundary.

#### Scenario: Fire on a strip
- **WHEN** a fire starts at column 0 of a full forest on a `(5, 20)` strip with no growth and no lightning
- **THEN** with the periodic boundary column 19 burns at the first step, and with the fixed boundary it burns at
  step 19

### Requirement: Traffic jams are events
`NagelSchreckenbergSystem` SHALL record every jam as a `jam` event, the connected stopped cars in space and time.

#### Scenario: A queue that dissolves
- **WHEN** ten stopped cars stand bumper to bumper on a ring of 100 cells with `slowdown=0.0`
- **THEN** the run records one jam of duration 10, size 55 and profile `10, 9, ..., 1`

### Requirement: Sandpile with random neighbours
`SandpileSystem(neighbors='random')` SHALL send every grain of a toppling site to a site drawn uniformly at every
toppling and keep it with the probability `conservation`, while `neighbors='fixed'` SHALL stay the default. A
`conservation` outside `(0, 1)` with random neighbours SHALL raise a `ValidationError`.

#### Scenario: Mean-field avalanches
- **WHEN** `SandpileSystem((32, 32), neighbors='random', conservation=0.999)` drops 10^5 grains after its transient
- **THEN** no site holds 4 grains at the end of a step, and the fitted size exponent below the cutoff lies within 0.15
  of 3/2

#### Scenario: Conservative random sandpile refused
- **WHEN** `SandpileSystem(neighbors='random', conservation=1.0)` is prepared
- **THEN** a `ValidationError` says that a pile with no loss never stabilises

### Requirement: Bak-Sneppen with random neighbours
`BakSneppenSystem(neighbors='random', k=K)` SHALL renew at every update the least fit species and `K - 1` other
species drawn uniformly afresh, while `neighbors='fixed'` SHALL keep the ring or the graph as the default.

#### Scenario: Threshold of the random-neighbour model
- **WHEN** `BakSneppenSystem(1000, neighbors='random', k=3)` runs past its transient
- **THEN** fewer than 5 percent of the fitnesses lie below `1 / 3`, and the fitnesses above it are uniform within 10
  percent per tenth of the interval

### Requirement: Directed Erdős-Rényi graphs
`RandomGraphEnsemblesSystem(ensemble='erdos_renyi', directed=True)` SHALL grow a directed graph in which every node
adds out-edges to nodes drawn uniformly, so that the mean out-degree and the mean in-degree reach `mean_degree` after
`steps` steps. Any other ensemble with `directed=True` SHALL raise a `ValidationError` that names the ensemble.

#### Scenario: Mean in and out degrees
- **WHEN** `RandomGraphEnsemblesSystem(500, directed=True, mean_degree=4.0, steps=20)` runs 20 steps
- **THEN** the network of the last frame is directed, and its mean out-degree and mean in-degree both lie within 10
  percent of 4

#### Scenario: Directed ring refused
- **WHEN** `RandomGraphEnsemblesSystem(ensemble='watts_strogatz', directed=True)` is prepared
- **THEN** a `ValidationError` names `'watts_strogatz'` and `directed`

### Requirement: Directed configuration model
`ConfigurationModelSystem(directed=True)` SHALL take `degrees` as a pair of an in-degree and an out-degree sequence of
equal sums, or draw both from the power law, and SHALL pair out-stubs with in-stubs uniformly, rewiring self-loops and
repeated links away when `simple` is true so that every in-degree and out-degree is kept.

#### Scenario: Degrees are kept
- **WHEN** `ConfigurationModelSystem(([1, 2, 1, 0], [2, 0, 1, 1]), directed=True)` is prepared
- **THEN** the graph is directed, simple, and its in-degrees and out-degrees equal the given sequences

#### Scenario: Unequal sums
- **WHEN** the in-degrees sum to 4 and the out-degrees to 5
- **THEN** a `ValidationError` names both sums

### Requirement: Newman-Watts shortcuts
`RandomGraphEnsemblesSystem(ensemble='newman_watts')` SHALL start from the ring of `mean_degree` nearest neighbours and
SHALL let every lattice edge add at most one shortcut from its lattice end to a node drawn uniformly, with total
probability `rewiring` over `steps` steps, so that no lattice edge is removed.

#### Scenario: Ring is kept and shortcuts are added
- **WHEN** `RandomGraphEnsemblesSystem(1000, ensemble='newman_watts', mean_degree=4, rewiring=0.2, steps=10)` runs 10
  steps
- **THEN** every edge of the ring is still present, and the number of added edges lies within 10 percent of
  `0.2 * 2000`

### Requirement: Preferential attachment with an offset
`BarabasiAlbertSystem(offset=C)` SHALL draw the ends of a new node with probability proportional to `k + C`, and SHALL
raise a `ValidationError` when `k + C` is not positive for the smallest degree of the network.

#### Scenario: Exponent of the shifted law
- **WHEN** `BarabasiAlbertSystem(edges=2, offset=2.0)` grows to 20,000 nodes
- **THEN** the fitted degree exponent lies within 0.3 of `3 + C / m = 4`

#### Scenario: Offset too negative
- **WHEN** `BarabasiAlbertSystem(edges=2, offset=-2.0)` is prepared
- **THEN** a `ValidationError` names the offset and the smallest degree

### Requirement: Growth with uniform attachment
`BarabasiAlbertSystem(attachment='uniform')` SHALL draw the ends of a new node uniformly among the nodes present, while
`attachment='preferential'` SHALL stay the default, and an unknown attachment SHALL raise a `ValidationError`.

#### Scenario: Exponential degree tail
- **WHEN** `BarabasiAlbertSystem(edges=2, attachment='uniform')` grows to 10,000 nodes
- **THEN** the largest degree stays below 40, and the share of nodes of degree `k` falls with `k` as
  `exp(-k / m)` within 20 percent for `k` from 3 to 10

### Requirement: Individual epidemics on a given graph
`ContactNetworkEpidemicSystem(graph, compartments=...)` SHALL run the SIR or SIS epidemic of one host per node of the
graph in continuous time, a susceptible host infected at the rate `beta` per infected neighbour and an infected host
recovering at the rate `gamma`, with the state `hosts.state` holding 0, 1 or 2 for susceptible, infected or removed.

#### Scenario: Start from chosen nodes
- **WHEN** `ContactNetworkEpidemicSystem(nx.path_graph(10), compartments='sir', gamma=0.0)` is prepared with the data
  `{'hosts.state': x0}` where only node 0 is infected, and simulated
- **THEN** the infected hosts at every frame form one path that starts at node 0

#### Scenario: Final size of SIR
- **WHEN** 200 runs on an Erdős-Rényi graph of 1000 nodes and mean degree 5 with `beta=0.5` and `gamma=1.0` reach the
  end of the epidemic
- **THEN** the mean final share of removed hosts among large outbreaks lies within 0.05 of the root `S` of
  `S = 1 - exp(-5 T S)` with the transmissibility `T = beta / (beta + gamma) = 1 / 3`

#### Scenario: Endemic SIS
- **WHEN** `compartments='sis'` runs above the threshold on a random regular graph of degree 6
- **THEN** no host is ever removed and the share of infected hosts settles above zero

### Requirement: Network walkers start at chosen nodes
`RandomWalkSystem(walk='network', start=...)` SHALL place every walker at the node `start`, at the node of its own entry when
`start` is a sequence of nodes, and at a node drawn uniformly when `start` is `None`, and the node of every walker
SHALL be the state `walkers.node`.

#### Scenario: Walkers start together
- **WHEN** `RandomWalkSystem(walk='network', graph=nx.cycle_graph(10), n_walkers=5, start=3)` runs one step
- **THEN** every walker is at node 3 in the first frame and at node 2 or 4 in the second

### Requirement: Master equation of a network walk
`RandomWalkSystem(walk='master')` SHALL evolve the probability `nodes.rank` of a walker at every node by
`p(t + 1) = p(t) P` with `P = D^-1 A`, starting from `start` or from the uniform law, while `walk='network'` SHALL run the walkers. A directed graph or one
with an isolated node SHALL raise a `ValidationError` in this mode.

#### Scenario: Stationary law of a connected graph
- **WHEN** the master equation runs 500 steps on Zachary's karate club from node 0
- **THEN** `nodes.rank` sums to 1 at every frame and ends within `1e-6` of `k_i / 2L`

### Requirement: Voters start from given opinions and update one at a time
`VoterSystem` SHALL take its opinions from the start data `{'voters.opinion': x0}` of `prepare`, and
`VoterSystem(update='single')` SHALL update one voter drawn uniformly per step, while `update='random-sequential'` SHALL
stay the default.

#### Scenario: Degree-weighted martingale on a star
- **WHEN** 4000 runs of `VoterSystem(nx.star_graph(10), update='single')` start with the hub and five leaves at
  opinion 1 and the other leaves at 0, and run to consensus
- **THEN** the share of runs that end at opinion 1 lies within 0.03 of 0.75, the initial degree-weighted
  magnetisation `(10 + 5) / 20`

### Requirement: Synchronous Watts cascades
`WattsCascadesSystem(update='synchronous')` SHALL activate every node whose share of active neighbours at the start of
the step reaches its threshold, while `update='random-sequential'` SHALL stay the default, and the docstring SHALL
state the order of both updates.

#### Scenario: Cycle grows by two per step
- **WHEN** `WattsCascadesSystem(nx.cycle_graph(30), threshold=0.5, update='synchronous')` starts from one active node
- **THEN** the active counts of the first frames are 1, 3, 5 and 7

### Requirement: DebtRank exposes its exposures
`DebtrankSystem` SHALL hold after `prepare` the liabilities matrix it uses as `liabilities_` and the capital of every
bank as `capital_`, whether given or drawn.

#### Scenario: Drawn exposures reproduce the cascade
- **WHEN** `DebtrankSystem(random_state=1)` is prepared and simulated
- **THEN** `liabilities_` and `capital_` are arrays of shapes `(10, 10)` and `(10,)`, and a `DebtrankSystem` given them
  explicitly gives the same distress at every frame

### Requirement: Ready-made systems are public classes of their subfield
Every ready-made system SHALL be a public class of its subfield package, imported as
`from skcomplex.systems.<field>.<subfield> import <Name>System`, SHALL carry its field, topics, and references, and
SHALL take its observables and invariants as the defaults of its parameters `observables` and `invariants`. It SHALL
keep no default horizon.

#### Scenario: Direct use
- **WHEN** a user runs `SIRSystem().prepare().simulate(horizon=100)` after
  `from skcomplex.systems.biology.epidemiology import SIRSystem`
- **THEN** the run ends at time 100 and uses the class's solver and observables

#### Scenario: No default run
- **WHEN** a reader opens the docstring of a ready-made system
- **THEN** it states no end time or frame spacing that `simulate` uses by default

### Requirement: Systems are selected by their extras
`extras=None` SHALL keep every system, `extras='installed'` the systems whose extras are all installed, and a
sequence of extra names the systems whose extras are all among them, so `extras=()` keeps the systems that run in the
core install. An unknown extra name SHALL raise `ValidationError`.

#### Scenario: Systems of the core
- **WHEN** a user calls `all_systems(extras=())`
- **THEN** `LotkaVolterraSystem` is listed, `QuantumHeisenbergSystem` is not, and no system module is imported to
  decide it

#### Scenario: Systems of the current install
- **WHEN** a user with only the `physics-quantum` extra calls `all_systems(extras='installed')`
- **THEN** `QuantumHeisenbergSystem` and the systems of the core are listed, and no system that needs `physics-particles` is

#### Scenario: Unknown extra
- **WHEN** a user calls `all_systems(extras=['quantm'])`
- **THEN** `ValidationError` names the unknown extra and lists the extras of the package
