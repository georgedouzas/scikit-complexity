# Tasks

## 1. Paths resolved by the compiler

- [ ] 1.1 Remove the private bindings that the paths lower to, one kind of model at a time, groups, edges, pairs,
  hyperedges, partitions, agents, and fields, so the compiler resolves `get_value` paths itself, and verify after each
  kind the tests of `engine` and the gallery scripts of that kind
- [ ] 1.2 Remove the private namespace form and the copy of an interaction per place, and verify the scenarios
  "Missing value of a numbered member" and "Same results after the change", the full test suite, the markdown tests,
  and the fast gallery session pass, leaving the full gallery to CI
