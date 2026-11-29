## MODIFIED Requirements

### Requirement: One way to select partners
The pairing `'partners'` of the core `pairs` SHALL be the only way that selects partners by candidates, a choice,
a score, a fallback, and a capacity, given as its keywords `candidates`, `choice`, `score`, `fallback`, and
`capacity`, and it SHALL hold no clearing value. Matching algorithms over offers SHALL be realizations named for the
operation, such as batch, continuous, and iterative matching.

#### Scenario: Greedy matching by a partner spec
- **WHEN** a matching pairs agents by the pairing `'partners'` with a score and a capacity
- **THEN** it pairs agents as `GreedyMatchingSpec` did, and `GreedyMatchingSpec` no longer exists

#### Scenario: Partner pairing of a transfer
- **WHEN** a transfer pairs agents by `pairs(people, restaurants, rng, 'partners', candidates='reach',
  fallback='nearest')`
- **THEN** it pairs them as before, and `pairs` takes no argument `value`
