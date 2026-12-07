## 1. Work

- [ ] 1.1 Check that #131, #134, #143, #128, #127, #113 and #115 are archived, and stop if any is open
- [ ] 1.2 Generate the list of the public surface by package
- [ ] 1.3 Review it with the user, and agree on the names to cut or make private
- [ ] 1.4 Apply the cuts with `BREAKING CHANGE` footers, and update docs, examples and tests
- [ ] 1.5 Write the API policy in the docs: semantic versioning below 1.0, breaking changes only in minor releases and
      always listed in the changelog, no deprecation period
- [ ] 1.6 Add the convention check that public names match the API reference
- [ ] 1.7 Record the freeze in the changelog for the next release
