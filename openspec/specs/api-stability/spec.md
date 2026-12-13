# api-stability Specification

## Purpose

Tells users which names of the library are public and states how they may change: never in a patch release, and in
a minor release only with an entry under "Breaking changes" in the changelog.

## Requirements

### Requirement: The public surface is the names the packages export
The public surface SHALL be every name listed in an `__all__` of a package, together with the constructor parameters,
public methods, and result fields of those names. A name outside every `__all__` SHALL be private and carry no promise.

#### Scenario: Listing the surface
- **WHEN** a maintainer generates the list of the public surface
- **THEN** it holds, by package, every name of every `__all__`, with its constructor parameters, public methods, and
  result fields

#### Scenario: A private name
- **WHEN** a user imports a name that no `__all__` lists
- **THEN** the API policy states that the name may change or disappear in any release without warning

### Requirement: The API reference documents exactly the public names
The API reference SHALL document every public name and SHALL document no private name. The convention check SHALL
fail when the two differ, and SHALL name each missing or extra name.

#### Scenario: An undocumented public name
- **WHEN** a package adds a name to its `__all__` and the API reference does not list it
- **THEN** `openspec/scripts/check_conventions.py` fails and names the package and the name

#### Scenario: A documented private name
- **WHEN** the API reference lists a name that no `__all__` exports
- **THEN** the convention check fails and names the page and the name

### Requirement: The documentation states the versioning policy
The documentation SHALL state that the library follows semantic versioning, that below 1.0 a patch release never
breaks a public name, parameter, method, or result field, and that a minor release may break one only with an entry
under "Breaking changes" in the changelog. The library SHALL have no deprecation helper and no `FutureWarning` period.

#### Scenario: Reading the policy
- **WHEN** a user reads the API policy page
- **THEN** it states semantic versioning, that breaking changes land only in minor releases and are listed in the
  changelog, that there is no deprecation period, and that private names carry no promise

#### Scenario: A breaking change in a minor release
- **WHEN** a minor release renames a public parameter
- **THEN** the old name raises the usual error at once, and the changelog of that release lists the rename under
  "Breaking changes"

### Requirement: The changelog marks the freeze
The changelog SHALL record the freeze of the public API in the release that follows it, and SHALL list the names cut or
made private in the final review before the freeze.

#### Scenario: Reading the release notes
- **WHEN** a user reads the changelog entry of the release after the freeze
- **THEN** it states that the public API is frozen under the versioning policy, and lists the names cut or made
  private

### Requirement: The changelog can be previewed without changing the repository
Previewing the changelog SHALL print the entries of the unreleased commits, with the section of breaking changes first,
and SHALL leave every tracked file of the repository unchanged. Only a release SHALL write `CHANGELOG.md` and give the
unreleased commits a version.

#### Scenario: Checking that a commit appears
- **WHEN** a contributor runs `nox -s changelog` after a commit
- **THEN** the commit appears under "Unreleased" in the printed output, and `git status` shows no changed file

#### Scenario: Releasing
- **WHEN** a maintainer runs `nox -s release`
- **THEN** `CHANGELOG.md` holds the unreleased commits under the bumped version
