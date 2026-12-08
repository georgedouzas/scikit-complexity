## ADDED Requirements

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
