## Why

An element, an interaction, and a system are three kinds of object today, with three constructors that share almost
nothing. `Element` takes `values`, `n_members`, `on`, and `space`. `Interaction` takes `roles`, `laws`, `constants`,
`per_member`, `among`, `along`, `along_params`, and `within`. `System` takes `elements`, `interactions`, `systems`,
`space`, and the arguments of a run. Only a system can be prepared and simulated, so a lone element answers
`get_states()` with `{}`, since it cannot know which of its values a law will change. Yet a single element is a system,
and a single interaction, such as a gravitational field with no test masses, is a system with constants and no states.

Laws are also written against a namespace `s` whose names are bound elsewhere: `s.target.x` reads the height of
whatever element the dictionary `roles={'target': 'ball'}` binds, and `s.t` is the time. A reader has to look in two
places to know what a law acts on, and the binding is a second concept beside the law.

## What Changes

- **BREAKING** One class, `BaseSystem`, takes every argument of a component: `label`, `states`, `constants`, `laws`,
  `components`, `space`, and the arguments of a run, `random_state`, `observables`, `invariants`, `bindings`,
  `learning`, `learning_params`, `solver`, `solver_params`, `backend`, and `backend_params`. Each defaults to empty.
- **BREAKING** `Element`, `Interaction`, and `System` become three named uses of `BaseSystem`, each with its own checks
  and its own default drawing in the viewer. Each holds states, constants, a space, and laws that read and change any
  value in reach.
  - An element is an entity of the system, and its components are elements, such as a molecule made of atoms.
  - An interaction acts on elements, and its components are interactions, such as a force field made of bonds and
    pair forces. It belongs to its participants, the components its laws name outside itself, and ends when one of
    them is removed during a run, as the contacts of a person end when the person is removed.
  - A system holds components of every kind.
- Every named use can be prepared and simulated on its own. A lone element gives the trajectory of its own laws, and a
  lone interaction with no element to act on gives a static run of its constants.
- **BREAKING** `laws` is always a function of the system view that returns the laws, such as `def fall(system): return
  [DynamicLaw(target=system.get_value('ball.x', order=2), rate=-system.get_value('gravity.g'))]`. The view names every
  value by path: `system.get_value('ball.x')`, a constant `system.get_value('gravity.g')`, the time
  `system.get_value('time')`, and a value of the component that holds the law `system.get_value('g')`. `get_value` takes
  `order`, `lag`, `member`, `offset`, and `at`, the position of a member in the cell a law runs over, such as
  `'source'`, `'target'`, `'first'`, `'second'`, `'created'`, or `'other'`, and returns the real value of that place, a
  symbol, a vector, or a matrix, so every helper, operator, and Python, NumPy, or Sage function reads it. Agent rules
  read values at run time with the same method of their view.
- **BREAKING** `roles` and the namespace `s` are removed. A class that reuses its laws takes the label of a component as
  a plain constructor argument, such as `Gravity(body='stone')`, and builds its paths from it. The annotation `Role` is
  removed, and the library finds the arguments that hold labels from the paths the laws read. Inside a
  nested system, a path resolves among the components of that system first.
- **BREAKING** `Element(values=...)` splits into `states=` and `constants=`. A state is a value with a trajectory that
  starts from its start value and may change during a run. A constant keeps one value through the run. `prepare`
  rejects a law that changes a constant, so the adaptive constants are removed.
- **BREAKING** `n_members` becomes the reserved value `n_members`, a constant when the number of members is fixed and a
  state when laws create or remove members. Where every per-member value is a list, the number comes from their length.
- **BREAKING** `on` of an element and `along`, `along_params`, `within`, and `among` of an interaction become views of
  a space given as the `space` of the component, such as `network.get_cells('edges', layer='contacts')`, a
  `Neighborhood`, or `get_cells('partition', size=3)`, which is drawn again at every step.
- **BREAKING** `per_member` becomes a `PerMember(group, value)` entry of `constants`.
- **BREAKING** `System(elements=..., interactions=..., systems=...)` becomes `System(components=...)`.
- Docstrings that still say "model constants", "settings", or "part" use the vocabulary of the user guide.
- The README, the user guide, every gallery script and shared gallery module, and the tests move to the new API, the
  gallery through a migration script that reports every law it cannot express with `get_value`.
- The active changes that build components are reworded and posted again to their issues, among them
  `name-the-missing-value-in-role-fixes`, whose fix of the role error becomes a fix of an unknown path.

## Capabilities

### New Capabilities

### Modified Capabilities

- `system-modeling`: elements and interactions take states, constants, and any laws, laws name values by path,
  components compose by kind, interactions belong to their participants and run over a view of the space, and adaptive
  constants are removed.
- `base-interfaces`: every component is a system, so elements and interactions are estimators with `simulate`, and the
  system hierarchy is one class with three named uses.

The other specs that say "role" or `s.target`, among them `system-validation`, `adaptive-networks`, `system-data`,
`agent-based-modeling`, `core-extensibility`, and `capability-tags`, are reworded when this change is synced, as the
rename of parameters to constants was.

## Impact

- `src/skcomplex/systems`, `src/skcomplex/components/elements`, `src/skcomplex/components/interactions`, and
  `src/skcomplex/components/base.py`: the class hierarchy and the constructors.
- `src/skcomplex/components/types.py` and `src/skcomplex/engine/compile`: `get_value` of the system view, which the
  compiler resolves in each place a law runs, instead of a namespace.
- `src/skcomplex/components/spaces`: the views of cells, `get_cells`, and the neighbourhoods as views.
- `src/skcomplex/engine/compile`: the census resolves paths instead of roles, reads states and constants as declared,
  bindings from space views, and components from one list. The layout no longer turns a changed constant into an
  adaptive state.
- Every gallery script, the README, the user guide, CONTRIBUTING, and the tests.
- The changelog lists every removed and renamed argument under "Breaking changes".
