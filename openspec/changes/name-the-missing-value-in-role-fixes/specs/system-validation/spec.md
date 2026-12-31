## ADDED Requirements

### Requirement: The fix of a role-element issue names the element and the value
The fix of a `role-element` issue for a value that the element a path names lacks SHALL name that element and the
missing value, with an example element that keeps the values of the element and adds the missing one. The fix of a
`role-element` issue for a wrong kind of element SHALL name the kinds the label argument accepts and no example
element.

#### Scenario: Missing value
- **WHEN** an interaction whose laws read `s.get_value(f'{self.target}.S')` takes `target='tank'`, and the system
  holds `Element('tank', constants={'level': 1.0})`
- **THEN** the fix of the issue names `tank` and `S`, and its example is
  `Element('tank', states={'S': 0.0}, constants={'level': 1.0})`

#### Scenario: Same fix from both reports
- **WHEN** the missing value is found by the census of the laws and when it is found by the declared requirements
- **THEN** both issues carry the same fix
