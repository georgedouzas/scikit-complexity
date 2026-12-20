## MODIFIED Requirements

### Requirement: An unknown variant lists only the accepted values

When an argument of a component takes one of several named values, or a spec a subclass handles, an unknown value
SHALL raise a `ValidationError` that names the component, the argument, the value given, and the accepted names. The
message SHALL describe an accepted spec in words and SHALL NOT print the name of a base class.

#### Scenario: An unknown mode of a map interaction

- **WHEN** an `Interaction` whose `DynamicLaw` has a neighbourhood and `rule='add'` in its `update_params` is prepared
- **THEN** the `ValidationError` names `'add'` and the accepted names `'table'`, `'totalistic'`, `'outer-totalistic'`,
  and `'linear'`, and its text holds no `BaseSpec`

### Requirement: The order of a law is checked against its state in every system

A law whose `rate` or `noise` gives a derivative of an order other than the order of its state SHALL raise a
`ValidationError` when the system is compiled, whatever the orders of the other states of the system.

#### Scenario: A second-order law on a first-order state, alone

- **WHEN** a system whose only state has order 1 holds `DynamicLaw(target=x.diff(t, 2), rate=-x)` and is simulated
- **THEN** a `ValidationError` says that the law gives the derivative of order 2 but the state has order 1
