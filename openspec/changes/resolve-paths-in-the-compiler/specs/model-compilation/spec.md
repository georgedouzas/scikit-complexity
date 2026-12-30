## ADDED Requirements

### Requirement: Paths resolve without private names
The compiler SHALL resolve the paths a law reads at every place it runs by the labels they name, every message about
such a place SHALL name the path the law reads, such as `nodes[12].z`, and never a private name derived from it, and
the results of a run SHALL not depend on how the paths resolve.

#### Scenario: Missing value of a numbered member
- **WHEN** a law reads `s.get_value('nodes[12].z')` and the members of `nodes` carry only `x`
- **THEN** the error names `nodes[12].z` and the values `nodes[12]` carries

#### Scenario: Same results after the change
- **WHEN** a model of any kind, groups, edges, pairs, hyperedges, partitions, agents, or fields, is simulated
- **THEN** its trajectory equals the trajectory before the change
