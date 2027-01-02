# Tasks

## 1. Word the fix of a role-element issue from the case

- [x] 1.1 Add the helper that words the fix for a missing value from the element a path names, its values, and the
  missing name, keep `FIXES[RoleElementError]` for a wrong kind of element, and verify the helper with a unit test
- [x] 1.2 Use the helper in `PassCompiler._get_carried_issues`, attach the element, its values, and the missing name to
  the `RoleElementError` of `CensusPass`, build its fix through the helper in `_get_probed_issues`, and verify the
  scenarios "Missing value" and "Same fix from both reports" with new tests
- [x] 1.3 Update the README and the troubleshooting page where they describe the message, and verify the doctests, the
  pages, ruff, black, mypy, and the conventions check pass
