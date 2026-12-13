## ADDED Requirements

### Requirement: The engine holds no dead code
No private class, function, or method of `skcomplex.core.engine` SHALL be without a caller in the sources, and a private
helper with a single plain call in the same module SHALL be folded into that caller, unless the fold would break a
rule on function size or nesting, change the control flow, or hide a named step of a long caller.

#### Scenario: Dead code search
- **WHEN** a reviewer runs the dead code search over `src/skcomplex/core/engine` and checks each finding with a caller
  search
- **THEN** no private engine name is unused

#### Scenario: A single-caller helper
- **WHEN** a private engine helper has exactly one plain call in its module, and folding it in keeps that caller within
  the size rules, its control flow, and its named steps
- **THEN** the helper does not exist and its body lives in the caller

#### Scenario: A private docstring
- **WHEN** a reviewer reads the docstring of a private engine function that is not an abstract hook or its override
- **THEN** it holds the summary line alone

### Requirement: One engine path does each piece of work
Compile passes, problem records, and solver paths that do the same work for different forms SHALL be one pass, one
record, or one path, with the difference expressed as a setting or a type the shared code dispatches on.

#### Scenario: Two passes for two forms
- **WHEN** two compile passes build the same kind of problem from two forms of a system
- **THEN** they are one pass, and both forms compile through it to the same problem as before

### Requirement: Engine code that serves one field lives outside the engine
Engine code that serves one field or one system SHALL live in that field's `common` package or in the system's module,
as the placement rule says, and the engine SHALL keep only code that is cross-domain in principle.

#### Scenario: A lowering of one field
- **WHEN** a reviewer finds an engine module that only systems of one field reach
- **THEN** it lives in `skcomplex.systems.<field>.common.<family>` with its tests, and no engine module names it

### Requirement: Shrinking the engine keeps behaviour and the public API
A change that removes, merges, or moves engine code SHALL leave every public name and every observable result
unchanged, and the existing tests SHALL pass with no change except the removal of tests of removed private code. A
package move, split, or new package SHALL need the user's approval first.

#### Scenario: The tests after shrinking
- **WHEN** the engine tests, the catalog tests, and the engine docstring examples run after the engine is shrunk
- **THEN** every test passes, and the only tests removed are tests of private code that no longer exists

#### Scenario: Public names unchanged
- **WHEN** a reviewer compares the `__all__` of every engine package before and after
- **THEN** the lists are the same

#### Scenario: Size recorded
- **WHEN** the change is complete
- **THEN** it records the modules and lines of each engine package before and after
