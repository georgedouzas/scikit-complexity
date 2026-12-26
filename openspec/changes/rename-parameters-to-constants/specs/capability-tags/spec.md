## MODIFIED Requirements

### Requirement: Components return capability tags
Every element, interaction, and law SHALL return its capability tags from a plain method `get_tags()`, as a frozen
`Tags` value with the fields `time`, `domains`, `space`, `laws`, `randomness`, and `structure`, and flags such as
`differentiable`. Tags SHALL depend only on the params of the component, so they are known before `prepare`.

#### Scenario: Tags that follow a parameter
- **WHEN** an interaction whose `kind` param selects a jump law is given `kind='stochastic'`
- **THEN** its tags hold the law kind `jump` and the randomness `stochastic`
