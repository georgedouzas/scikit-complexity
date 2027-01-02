# Design

## Context

The agent solver removes a member when a rule asks it to, and refuses to remove one whose values tagged with a
quantity are not zero, so that a conserved quantity is not lost. It also reserves names such as `location` and
`alive` for its own use. The page `agent_based_systems.md` describes agents, their locations, and their removal, but
states neither rule.

## Goals / Non-Goals

**Goals:**

- One section of the agent page that states both rules with a runnable example.

**Non-Goals:**

- No finder of components. After `reduce-library-to-core` the components of ready-made systems live in gallery
  scripts, and the library has no catalog for a finder to join.
- No change to the agent solver.

## Decisions

- **Names read from the engine.** The page lists the reserved names as the engine holds them at the time of writing,
  and its example shows the error a reserved name raises, so a later change to the names fails the documents tests.
- **One example for both rules.** A short example removes a member that holds no quantity, shows the refusal for one
  that does, and shows the error for a reserved name.

## Risks / Trade-offs

- [The reserved names change later] → The example runs in the documents test group and fails when they change.
