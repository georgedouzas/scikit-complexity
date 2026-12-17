## MODIFIED Requirements

### Requirement: Runtime dependencies are actively released

Every runtime dependency and every library of an extra SHALL have a release on the package index within the last 24
months, or the project SHALL record why that library may stay and when the exception is next reviewed.

#### Scenario: A dependency passes the limit

- **WHEN** a runtime dependency or a library of an extra has had no release for more than 24 months and has no recorded
  exception
- **THEN** the dependency check before a release names it, and the project replaces it or records an exception

#### Scenario: Adding a dependency

- **WHEN** a contributor proposes a new runtime dependency or a new library of an extra
- **THEN** the proposal states its last release date and the extra of its purpose, and a library past the limit is not
  added without a recorded exception
