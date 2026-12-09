## REMOVED Requirements

### Requirement: The gallery is part of the documentation
**Reason**: Its text was longer than strict validation allows, so it is split into "The gallery pages show examples and systems", and "Gallery builds run a sample or every example", which keep every SHALL and every scenario of it.
**Migration**: None, since the behaviour is unchanged.

## ADDED Requirements

### Requirement: The gallery pages show examples and systems
The documentation build SHALL show every example with its code, its caption, and its screenshot in a gallery grouped by
field and subfield. Every registered system SHALL have a page with its pattern, whichever examples the build runs, and
the page of a system with an example SHALL show its screenshot above its pattern and link to the example. The page of
an example SHALL show the description and the references of its system from the catalog.

#### Scenario: System page
- **WHEN** a user opens the documentation page of a system with an example
- **THEN** the page shows its screenshot and a link to its example above its class and equations

#### Scenario: System page without an example in the build
- **WHEN** a sample build leaves out the example of a system and a user opens the page of the system
- **THEN** the page shows its class and equations, without a screenshot or a link to an example

#### Scenario: Example references
- **WHEN** a user opens the gallery page of the `WolfSheepSystem` example
- **THEN** the page shows the description and the references the catalog gives for `WolfSheepSystem`

### Requirement: Gallery builds run a sample or every example
A default documentation build SHALL run a sample of three fast systems per field, and a build of every example,
`SKCOMPLEX_GALLERY=all`, SHALL run them all. A strict build of every example SHALL fail when an implemented system has
no screenshot.

#### Scenario: Strict build without a screenshot
- **WHEN** the strict documentation build of every example finds a registered system without a cached or captured screenshot
- **THEN** the build fails and names the system
