# Design

## Context

`FIXES[RoleElementError]` holds one fix for every `role-element` issue. `PassCompiler._get_carried_issues` reports a
missing value with that fix, and `CensusPass` raises `RoleElementError` with only a message, which
`PassCompiler._get_probed_issues` pairs with the same fix. Both places know the bound element, its values, and the
missing name.

## Decisions

- A helper in `_base.py`, `get_role_element_fix(element, carried, missing)`, returns "Bind the role to an element that
  has `missing`, give `element` the value `missing`, such as `Element('element', states={...}, constants={...})` with
  its own values and `missing` at 0.0 among the states, or read another value. `get_requirements()` of an interaction
  shows the values its roles read." The example keeps at most three of the element's values, so a large element stays
  readable.
- `_get_carried_issues` calls the helper. `CensusPass` attaches the element, its values, and the missing name to the
  `RoleElementError` it raises, and `_get_probed_issues` builds the fix from them through the helper.
- `FIXES[RoleElementError]` keeps a fix for a wrong kind of element: "Bind the role to an element of a kind it accepts.
  `get_requirements()` of an interaction shows the kinds its roles accept."

## Risks

- A group or a member bound to the role has a path, not a label. The example then uses the label of the group's
  element class, and the message keeps naming the path.
