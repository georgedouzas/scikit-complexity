## MODIFIED Requirements

### Requirement: Requesters are matched with providers
`skcomplex.systems.general.matching` SHALL provide `MatchingInteraction`, which pairs requesters with providers
through the core `MatchLaw` by a rule, reading the states that `reserve`, `quantity`, and `cap` name. It SHALL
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
