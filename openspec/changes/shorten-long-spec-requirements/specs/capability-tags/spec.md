## REMOVED Requirements

### Requirement: Components declare capability tags
**Reason**: Its text was longer than strict validation allows, so it is split into "Components return capability tags", and "Tag fields take named values", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: Components return capability tags
Every element, interaction, and law SHALL return its capability tags from a plain method `get_tags()`, as a frozen
`Tags` value with the fields `time`, `domains`, `space`, `laws`, `randomness`, and `structure`, and flags such as
`differentiable`. Tags SHALL depend only on the parameters of the component, so they are known before `prepare`.

#### Scenario: Tags that follow a parameter
- **WHEN** an interaction whose `kind` parameter selects a jump law is given `kind='stochastic'`
- **THEN** its tags hold the law kind `jump` and the randomness `stochastic`

### Requirement: Tag fields take named values
The fields of `Tags` SHALL take these values: `time` (continuous, discrete, static), `domains` (real, integer, boolean,
categorical, complex, vector, matrix group, power series), `space` (none, continuous, lattice, network, hypergraph, cell
complex, phase space, curved spacetime), `laws` (rate, noise, jump, update, equation, sampling, topology), `randomness`
(deterministic, stochastic), and `structure` (fixed, variable membership, changing topology).

#### Scenario: Tags of an element
- **WHEN** `get_tags()` is called on an element with a boolean state on a lattice
- **THEN** its tags hold the domain `boolean` and the space `lattice`, before the element is prepared
