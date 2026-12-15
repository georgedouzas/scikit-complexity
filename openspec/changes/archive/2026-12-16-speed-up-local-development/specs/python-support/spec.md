## MODIFIED Requirements

### Requirement: A Python version is declared only when every dependency installs on it

A Python version SHALL be declared only when every runtime dependency and every library of every extra installs on it
from a release published on the package index, on every supported platform, apart from a library whose platform marker
the Project Profile records. The published metadata SHALL NOT name a dependency by a direct URL.

#### Scenario: A dependency has no release for the version

- **WHEN** a runtime dependency has no published release that installs on a Python version
- **THEN** the version range of the package excludes that Python version

#### Scenario: A library of an extra has no release for the version

- **WHEN** a library of the `physics-quantum` extra has no published release that installs on a Python version
- **THEN** the version range of the package excludes that Python version, so `scikit-complexity[all]` installs on every
  declared version

#### Scenario: Published metadata

- **WHEN** a contributor reads the metadata of a built package
- **THEN** every dependency is named by its project and a version range, with no direct URL
