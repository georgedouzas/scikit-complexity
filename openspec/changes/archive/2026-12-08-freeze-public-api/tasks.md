## 1. Work

- [x] 1.1 Check that #131, #134, #143, #128, #127, #113 and #115 are archived, and stop if any is open
- [x] 1.2 Generate the list of the public surface by package
- [x] 1.3 Review it with the user, and agree on the names to cut or make private
- [x] 1.4 Apply the cuts with `BREAKING CHANGE` footers, and update docs, examples and tests
- [x] 1.5 Write the API policy in the docs: semantic versioning below 1.0, breaking changes only in minor releases and
      always listed in the changelog, no deprecation period. The changelog renders a "Breaking changes" section first
      in each version, through the template `.github/changelog.md.jinja` that `nox -s changelog` uses
- [x] 1.6 Add the convention check that public names match the API reference, with a planted self-check, and make
      `docs/generate_api.py` document exactly the `__all__` of each public module
- [x] 1.7 Record the freeze in the changelog for the next release, through the breaking commit 1769ca4ae, whose
      `Made-private` trailer lists the names made private
