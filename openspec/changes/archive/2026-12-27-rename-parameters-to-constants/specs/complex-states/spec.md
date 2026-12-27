## RENAMED Requirements

- FROM: `### Requirement: States and parameters take a complex domain`
- TO: `### Requirement: States and constants take a complex domain`

## MODIFIED Requirements

### Requirement: States and constants take a complex domain
The modelling layer SHALL accept a complex domain for states and constants of single elements, groups, and fields.
Their values SHALL be any finite complex number, and real values SHALL be accepted and stored with a zero imaginary
part. A real domain SHALL reject a value with a nonzero imaginary part.

#### Scenario: Complex initial value
- **WHEN** a user declares a complex state `z` with default `1 + 2j` and builds the element
- **THEN** the compiled initial state reads back `z` as `1 + 2j`

#### Scenario: Complex value in a real domain
- **WHEN** a user gives the value `1j` to a real state
- **THEN** building the element raises a named error that names the state, its domain, and the complex domain to
  declare instead

#### Scenario: Complex parameter per site
- **WHEN** a field on a 4 × 4 lattice takes a complex constant `c` with one value per site
- **THEN** every site reads its own value of `c`, and changing `c` while running changes the next step
