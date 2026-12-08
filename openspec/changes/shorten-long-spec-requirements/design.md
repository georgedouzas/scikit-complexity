## Context

The warnings name each requirement by its index, such as `requirements[9]` of `base-interfaces`. Archiving a change
copies its requirements into the main specs as they are, so long requirements arrive with the changes that add them.

## Decisions

- **Same meaning.** Each split keeps every SHALL of the original. A reviewer compares the old and new text of each
  requirement, and no scenario is dropped.
- **Deltas carry the work.** The change holds one MODIFIED delta per touched requirement, so the archive applies the
  split and the history records it.
- **The gate.** The checks run the strict validation of the specs, so a change whose delta is too long fails before
  it is archived.
