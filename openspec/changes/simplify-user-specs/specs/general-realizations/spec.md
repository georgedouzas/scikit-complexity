## MODIFIED Requirements

### Requirement: Requesters are matched with providers
`skcomplex.systems.general.matching` SHALL provide `MatchingInteraction`, which pairs requesters with providers
through `pairs` of the core by a rule, reading the states that `reserve`, `quantity`, and `cap` name. It SHALL
take the rule by name, such as `'partner'`, `'queue'`, or `'stable'`, with its settings in `rule_params`, and
SHALL call `on_match` with keyword arguments. The rule `'partner'` SHALL add the clearing `value` to the
settings of the core `pairs`.

#### Scenario: Matching outside markets
- **WHEN** a ride-sharing system matches riders with idle cars by `rule='stable'`
- **THEN** it uses `MatchingInteraction` of `skcomplex.systems.general.matching`, and no rider and car prefer each other
  to their matches

#### Scenario: Neutral matching names
- **WHEN** a matching binds `reserve=('bid', 'ask')` with `rule='stable'` and `rule_params={'value': 'requester'}`
- **THEN** every pair settles at the reserve of its requester, and no argument or setting of the matching is named
  `limit`, `allowance`, or `clearing`

#### Scenario: Partners with a clearing value
- **WHEN** a commons system pairs cows with patches by `rule='partner'` and `rule_params={'candidates': 'local',
  'choice': 'score', 'score': ..., 'value': 'provider'}`
- **THEN** every match settles at the reserve of its provider, as it did with the former partner value

### Requirement: Shared realizations live in one cross-domain package
A realization that systems of two or more fields use SHALL live in a concept subpackage of `skcomplex.systems.general`,
with no loose module at its root. The package SHALL import only the public modules of the core and no field
package. Every field MAY import it, and the core SHALL import nothing from it. A realization used by one field only
SHALL live in that field. A class of `skcomplex.systems.general` SHALL be named by its mathematics or by a neutral
term, never by the term of one field.

#### Scenario: Import contracts
- **WHEN** the checks session runs the import contracts
- **THEN** no module of `skcomplex.systems.general` imports a field package, and no module of the core imports
  `skcomplex.systems.general`

#### Scenario: Users of a shared module
- **WHEN** the catalog tests read the importers of every module of `skcomplex.systems.general`
- **THEN** each module has importers in at least two fields

#### Scenario: Core features return plain composites
- **WHEN** a data-driven function of the core, such as `sparse_identification`, returns a fitted system
- **THEN** it is a `System` of core components, and the core imports nothing from `skcomplex.systems.general`

#### Scenario: No engine support in the package
- **WHEN** a reviewer searches the engine for the classes of `skcomplex.systems.general`
- **THEN** no compile pass, kernel, solver, or backend names any of them

### Requirement: Agents move, give birth, and die
`skcomplex.systems.general.agents` SHALL provide `MovementInteraction`, which moves agents by a neighbour, Gaussian,
Lévy, best, or custom step, and `BirthDeathInteraction`, which creates and removes members. Both SHALL be agent rules
built on an `UpdateLaw` of the group, with the arguments, checks, and reports they had in the core.

#### Scenario: Diffusion of walkers
- **WHEN** 10,000 agents step by Gaussian steps of variance `2 D dt` from the origin of a plane
- **THEN** their mean squared displacement after time `t` is `4 D t` within 5 percent

#### Scenario: Life cycle variants
- **WHEN** a birth-death interaction gives births into another group with values of the parent, keeps a share of a
  split state, replaces parents by their offspring, renews dying agents in place, removes kin of another group, or
  brings arrivals without a parent at placed locations
- **THEN** the new agents join the named group with the given values, the parent keeps that share, a parent that gave
  birth is gone, a renewed agent keeps its identity and the states the new values leave out, the first kin member is
  removed, and a Poisson number of arrivals of the given mean appear, with the counts reported as `births`, `deaths`,
  and `arrivals`

### Requirement: Reactions and reaction networks
`skcomplex.systems.general.reactions` SHALL provide `ReactionInteraction`, an `Interaction` that moves units
between species, as rates, jumps, Langevin noise, or agent rules, with real or parametric stoichiometry and modifiers,
and `ReactionNetworkSystem`, which builds one `NonnegativeElement` per species and one reaction per entry. Without a
given propensity, a reaction SHALL have `k` times the product of its reactant and modifier amounts, each raised to its
coefficient.

#### Scenario: Deterministic and stochastic reactions agree
- **WHEN** `S + I -> 2 I` and `I -> R` run in rate mode and in jump mode with 100,000 units
- **THEN** the jump means stay within 2 percent of the rate solution, and `S + I + R` stays constant

#### Scenario: Propensity with a coefficient above one
- **WHEN** a user builds the reaction `2 A -> B` at the rate constant `k` with no given propensity
- **THEN** its propensity is `k A^2`

#### Scenario: Parametric stoichiometry
- **WHEN** the Oregonator's reactions change `x` and `y` scaled by `1 / epsilon` and `1 / delta`
- **THEN** it uses `ReactionInteraction`, and its limit cycle equals the previous system's

#### Scenario: Reactions at every site of a field
- **WHEN** the Gray-Scott system runs its cubic autocatalysis, feed, and removal as reactions on the state names of its
  field beside its two diffusions
- **THEN** its trajectory equals the one of sites that carry the same rate laws of their own, up to round-off

#### Scenario: Reaction network species
- **WHEN** a user builds a `ReactionNetworkSystem` from `skcomplex.systems.general.reactions` with the reaction
  `S + I -> 2 I` and simulates it
- **THEN** the trajectory holds `S.x` and `I.x`, and the reaction reads the keys `('S', 'x')` and `('I', 'x')`

#### Scenario: Epidemics and chemistry share the network
- **WHEN** an epidemic model and a chemical kinetics model both build species and reactions
- **THEN** both subclass `ReactionNetworkSystem` of `skcomplex.systems.general.reactions`, and neither imports the
  other's field
