## MODIFIED Requirements

### Requirement: State-dependent memories run on the synchronous and random schedules
A rule over a memory read at state-dependent group elements SHALL run on the synchronous and random schedules, and
SHALL be rejected with a named error on the checkerboard and colored schedules and when it asks for degrees. A space
that is no group space SHALL reject such a memory with a named error.

#### Scenario: Schedules and spaces that refuse the memory
- **WHEN** the self-indexed shift, built inline, is given the checkerboard or the colored schedule, asks for degrees,
  or is set on a space that is no group space
- **THEN** a named error is raised in each case

## REMOVED Requirements

### Requirement: Automata run on Cayley graphs of groups
**Reason**: The group spaces, `CayleySpace` and its neighbourhoods, are code of
`skcomplex.systems.computer_science.common.automata`, which moves to the gallery.

**Migration**: Import `CayleySpace` from the gallery module `shared.computer_science.automata`.

### Requirement: Group spaces declare what they offer
**Reason**: `CayleySpace` is code of `skcomplex.systems.computer_science.common.automata`, which moves to the gallery.

**Migration**: Import `CayleySpace` from the gallery module `shared.computer_science.automata`.

### Requirement: Named groups live in the automata systems
**Reason**: The named groups and the group spaces that take groups in their general form are code of
`skcomplex.systems.computer_science`, which moves to the gallery.

**Migration**: The gallery scripts of `docs/examples/computer_science/automata`, such as
`plot_grigorchuk_automaton.py`, define the named groups, and `shared.computer_science.automata` holds `CayleySpace`.

### Requirement: Groups are given by other presentations
**Reason**: `CayleySpace` and its balls are code of `skcomplex.systems.computer_science.common.automata`, which moves to
the gallery.

**Migration**: Import `CayleySpace` from the gallery module `shared.computer_science.automata`, and install the
`algebra` extra.

### Requirement: Automaton groups give level quotients
**Reason**: `CayleySpace` and its quotients are code of `skcomplex.systems.computer_science.common.automata`, which
moves to the gallery.

**Migration**: Import `CayleySpace` from the gallery module `shared.computer_science.automata`.

### Requirement: Group spaces stream as Cayley graphs
**Reason**: `CayleyVisual` is code of `skcomplex.systems.computer_science.common.automata`, which moves to the gallery.

**Migration**: Import `CayleyVisual` from the gallery module `shared.computer_science.automata`.

### Requirement: The CC automata are catalog systems
**Reason**: The ready-made systems become gallery scripts, and the catalog and the inventory are removed.

**Migration**: The scripts `plot_self_indexed_shift.py`, `plot_power_series_automaton.py`, and
`plot_subtraction_automaton.py` of `docs/examples/computer_science/automata` define these automata and assert their
checks.

### Requirement: The CC automata on free groups are catalog systems
**Reason**: The ready-made systems become gallery scripts, and the catalog and the inventory are removed.

**Migration**: The scripts `plot_muller_automaton.py`, `plot_surjective_linear_automaton.py`, and
`plot_life_in_a_tree.py` of `docs/examples/computer_science/automata` define these automata and assert their checks.

### Requirement: The EX automata are catalog systems
**Reason**: The ready-made systems become gallery scripts, and the catalog and the inventory are removed.

**Migration**: The scripts `plot_nilpotent_automaton.py`, `plot_involutive_automaton.py`,
`plot_group_difference_automaton.py`, and `plot_real_quadratic_automaton.py` of
`docs/examples/computer_science/automata` define these automata and assert their checks.

### Requirement: The EX subshifts and the adding machine are catalog systems
**Reason**: The ready-made systems become gallery scripts, and the catalog and the inventory are removed.

**Migration**: The scripts `plot_gap_subshift.py`, `plot_morse_subshift.py`, `plot_context_free_subshift.py`, and
`plot_adding_machine.py` of `docs/examples/computer_science/automata` define these systems and assert their checks.
