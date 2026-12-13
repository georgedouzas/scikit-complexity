## MODIFIED Requirements

### Requirement: Ready-made systems are imported from their subfield
Every ready-made system SHALL be a public class of its subfield package, imported as
`from skcomplex.systems.<field>.<subfield> import <Name>System`, SHALL carry its field, topics, and references, and
SHALL take its tuned run settings as the private class attribute `_horizon`, documented in its docstring, and as the
defaults of its parameters `observables` and `invariants`. `simulate` SHALL use the tuned horizon when the call gives
none.

#### Scenario: Direct use
- **WHEN** a user runs `SIRSystem().prepare().simulate()` after
  `from skcomplex.systems.biology.epidemiology import SIRSystem`
- **THEN** the run uses the class's tuned horizon, solver, and observables

#### Scenario: Tuned horizon in the docstring
- **WHEN** a reader opens the docstring of a ready-made system whose class sets `_horizon`
- **THEN** it states the end time and the frame spacing that `simulate()` uses by default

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

### Requirement: Voters start from given opinions and update one at a time
`VoterSystem` SHALL take its opinions from the start data `{'voters.opinion': x0}` of `prepare`, and
`VoterSystem(update='single')` SHALL update one voter drawn uniformly per step, while `update='random-sequential'` SHALL
stay the default.

#### Scenario: Degree-weighted martingale on a star
- **WHEN** 4000 runs of `VoterSystem(nx.star_graph(10), update='single')` start with the hub and five leaves at
  opinion 1 and the other leaves at 0, and run to consensus
- **THEN** the share of runs that end at opinion 1 lies within 0.03 of 0.75, the initial degree-weighted
  magnetisation `(10 + 5) / 20`
