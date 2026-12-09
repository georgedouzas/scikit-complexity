## REMOVED Requirements

### Requirement: Components are defined without subclassing
**Reason**: Its text was longer than strict validation allows, so it is split into "Elements and interactions are defined from data", and "One-off interactions read their params as parameters", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: Elements and interactions are defined from data
`Element(label, values={...})` SHALL define an element from data, and
`Interaction(label, roles={...}, params={...}, laws=callable)` SHALL define an interaction from a function that returns
its laws, and both SHALL behave like subclassed components in members, cloning, and parameters.

#### Scenario: One-off growth system
- **WHEN** a user builds an element from data with a value `n` and an interaction with one role and a rate law, without
  writing a class
- **THEN** the system prepares and simulates exactly like the same system written with classes

#### Scenario: Defined types form groups
- **WHEN** a user creates an element from data with `n_members=100`
- **THEN** it prepares once for its 100 members, and its parameters appear in the nested parameters of the system

### Requirement: One-off interactions read their params as parameters
The laws of a one-off interaction SHALL read every entry of `params` as a parameter `s.<name>`, as the laws of a
subclass read its arguments, and a system SHALL list the entry as `<interaction label>__<name>` in `get_params` and
`set_params`.

#### Scenario: Model parameters of a one-off interaction
- **WHEN** a user builds `Interaction('growth', roles={'target': 'fish'}, params={'r': 0.5}, laws=...)` whose law reads
  `s.r`, and calls `set_params(growth__r=1.0)` on its system
- **THEN** the rate law holds the parameter `growth.r`, and the next run grows the fish at the rate 1.0
