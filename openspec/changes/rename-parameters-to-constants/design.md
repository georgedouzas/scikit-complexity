## Context

"Parameter" has two senses in the library today (see proposal.md, Why). A search finds about 1,630 uses of the word in
`src`, 660 in `tests`, 2,400 in the gallery and the user guide, and 314 in the main specs, and the two senses sit side
by side, often in one docstring. `get_params` names a part of the scikit-learn contract and stays. Everything that
names the other sense moves to "constant".

## Goals / Non-Goals

**Goals:**

- One word per concept across the public surface, the engine, the messages, the documentation, and the specs.
- A reader can tell from the word alone whether a sentence means a get_params entry or a value that no law changes.

**Non-Goals:**

- No change of behavior. Every run gives the same numbers before and after the change.
- No deprecation aliases. The library is below 1.0, and earlier breaking renames, such as the two laws, shipped
  without aliases.
- The archived changes stay as they were written.

## Decisions

### The vocabulary

- A value is a property of an element or an interaction, such as the height of a ball or the acceleration of gravity.
- A state is a value that a law changes. A constant is a value that no law changes.
- The params of a component are what `get_params` returns, as in scikit-learn. They hold the start values of its
  states, its constants, and its other arguments, such as a solver or a space.
- A model constant is a constant of the model of a system, such as a rate of infection. The gallery and the user guide
  say "model constant" where they say "model parameter" today.

Alternatives considered: "property", which the user proposed first, is the word the definition of a value uses, so a
constant would be a property among properties. Keeping "parameter" and calling the get_params entries "arguments"
departs from the word every scikit-learn user knows. "Constant" is the word physics and chemistry already use, as in
the gravitational constant or a rate constant.

### Classing each use by its sense

The rename is semantic, not a search and replace. Every use is read and put in one of four classes:

- The constant sense, which takes "constant": `parameters_`, a declaration of the kind `'parameter'`, a parameter
  vector of the engine, an argument such as `params` of an interaction, and prose such as "the parameter `g`".
- The scikit-learn sense, which keeps "params": `get_params`, `set_params`, every `*_params` argument, and prose about
  them, such as "the nested params of a system". Prose that says "parameter" in this sense says "param" after it, and
  `sweep` and `orbit_diagram` take `params` and `param`.
- The sense of a Python signature, which stays: `inspect.Parameter`, `__parameters__` of a generic class, and "the
  parameters of the constructor".
- The sense of another library, which stays: the parameters of a `scipy.stats` distribution in `draw`, and the
  hyperparameters of an optimizer.

The weights a learning problem trains are values that no law changes during a run, so they are constants of the
nested system, and the learning problem names them so.

### Adaptive constants

`adaptive=True` marks a constant that a schedule may set during a run. The requirement "Adaptive parameters change
under laws" becomes "Adaptive constants change under laws", and the problem exposes `adaptive_constants`. The word
stays honest: an adaptive constant is constant between the steps that set it, and `states_` does not list it.

### Errors and finding codes

`ParameterError` is raised for any param whose name or value is not valid: an unknown name given to drive data or a
schedule, a constructor argument that a class rejects, such as an unknown regime, and a constant outside its domain.
Its sense is the scikit-learn one, so it becomes `ParamError`, and its finding code becomes `param`.
`ParameterShapeError` is raised only for an array constant that no group shapes, so it becomes `ConstantShapeError`
with the finding code `constant-shape`, and the finding code `parameter-bounds`, raised for a constant outside its
bounds, becomes `constant-bounds`.

Alternative considered: `ConstantError` for both, with the errors of invalid constructor arguments in the gallery
moved to `ValidationError`. It would label an unknown name or an unknown regime as a fault of a constant.

### Order of the work

The rename runs package by package, from the bottom of the dependency order up, so each package passes its tests
before the next starts: `enums` and `errors`, `components`, `engine`, `systems`, `analysis` and `experiments`, then
the gallery, the user guide, the README, and the specs of the active changes. A search for the word after each
package lists what is left for a second reading.

### Scenario titles

OpenSpec replaces a modified requirement whole and refuses to drop a scenario, and it has no way to rename one. So the
29 scenario titles that say parameter keep their words in the deltas, and their bodies take the new words. They keep
those words until a change replaces the requirement.

## Risks / Trade-offs

- [A use classed in the wrong sense] → each package is read by hand, its tests run, and a search for `parameter` in
  the package lists what is left for a second reading.
- [Users' code breaks] → the changelog lists every renamed name with its new name, and the README and the user guide
  show only the new names.
- ["Constant" also names a module-level constant in the code conventions] → the conventions speak of code, and the
  vocabulary speaks of values, so the contexts do not meet. A Sage constant, such as `pi`, is a number in an
  expression and never a value of a component.
- [The gallery is large] → the gallery runs in CI, and locally only the touched scripts that the tests of a package
  name are run.

## Migration Plan

Names cross packages, since the engine reads what the components declare and the systems read what the engine
compiles, so every package changes in one breaking commit after the commit of the enums and errors, with changelog
trailers that map an old name to its new one.
Rolling back is reverting the commits. No stored data holds the old names, since saving and loading is still a
proposed change.
