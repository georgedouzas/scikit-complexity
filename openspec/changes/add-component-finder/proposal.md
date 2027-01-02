# Proposal

## Why

The guide page on agent based systems does not state two rules the agent solver enforces on members. The solver
refuses to remove a member whose values tagged with a quantity are not zero, and it reserves some names for its own
use, so an agent value cannot take them. A user who meets either rule finds no page that explains it.

The finder of components this change first proposed is dropped. Since `reduce-library-to-core`, the ready-made
systems and their components live in gallery scripts, `all_systems` is gone, and the library holds only the few
general components a user subclasses, so a finder has nothing to find.

## What Changes

- The guide page on agent based systems states when the agent solver may remove a member, given its values tagged with
  a quantity, and which names an agent value cannot take, with a runnable example.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `user-documentation`: adds the requirement that the guide states the rules of agent members.

## Impact

- Guide page `docs/overview/user_guide/build_a_custom_system/agent_based_systems.md`. No change to the library.
