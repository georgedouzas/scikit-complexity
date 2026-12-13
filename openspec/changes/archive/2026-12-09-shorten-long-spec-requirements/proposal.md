## Why

`openspec validate --specs --strict` fails for 17 of the 74 main specs: `base-interfaces`, `capability-tags`,
`constraint-based-models`, `curved-spacetimes`, `general-mechanisms`, `group-cellular-automata`,
`hydrodynamic-interactions`, `lattice-dynamics`, `link-fields`, `model-compilation`, `model-gallery`, `model-inventory`,
`model-library`, `molecular-structures`, `package-layout`, `stochastic-maps`, and `system-modeling`. Each holds
requirements whose text is longer than 500 characters, and strict validation turns that warning into a failure. The
same 17 failed before and after the archive of 2026-12-08, so the failure is old, but it keeps the strict validation of
the specs from serving as a gate.

## What Changes

- Split every requirement over 500 characters into requirements that each state one behaviour, or move its examples
  and edge cases into scenarios, without changing what the specs require.
- Make `openspec validate --specs --strict` part of the checks, so a long requirement fails when it is written.

## Capabilities

### New Capabilities

- `planning-specs`: the main specs pass strict validation, and the checks keep them passing.

### Modified Capabilities

- The 17 capabilities listed above: their long requirements are split or shortened, with the same meaning.

## Impact

The 17 main specs under `openspec/specs/` and the checks in `noxfile.py`. No code changes.
