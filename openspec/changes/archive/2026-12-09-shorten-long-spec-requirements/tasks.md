## 1. Work

- [x] 1.1 List every requirement over 500 characters in the 17 specs, with its spec and index
- [x] 1.2 Write one MODIFIED delta per listed requirement, split into requirements of one behaviour each or with its
      examples moved into scenarios, keeping every SHALL, and verify each delta with `openspec validate --strict`
- [x] 1.3 Add the strict validation of the specs to the checks in `noxfile.py`

## 2. Verification

- [x] 2.1 Archive the change and verify `openspec validate --specs --strict` passes for every spec
- [x] 2.2 Run `nox -s checks` and fix every finding
- [x] 2.3 Commit as a conventional `docs` commit
