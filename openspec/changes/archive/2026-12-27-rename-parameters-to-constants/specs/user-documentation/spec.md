## MODIFIED Requirements

### Requirement: Each family has generated fact sheets and a comparison table
The family page of each family SHALL be generated from the code. It SHALL hold a comparison table with one row per
public class, giving what it adds, when to choose it, and its typical uses from its docstring, and a fact sheet per
class with its states, roles, constants, law kinds, the times, solvers, and backends that accept it from its tags,
and links to its reference section, its API entry, and the gallery examples that use or subclass it.

#### Scenario: The fact sheet of an element
- **WHEN** a reader opens the family page of elements
- **THEN** the fact sheet of `Element` lists the variables it takes with their specs, the solvers that accept
  it, and links to gallery examples that use it or its field realizations, such as the metabolic networks of biology

#### Scenario: A new class
- **WHEN** a contributor adds a public element class with the comparison and uses paragraphs
- **THEN** the table and the fact sheets show it with no edit of the generator

### Requirement: Arguments are described by meaning and units
Every entry of an `Args` section of the core SHALL say what the value means, with its units, range, or allowed values
where they apply, and SHALL NOT describe how the code stores or processes it.

#### Scenario: An argument with units
- **WHEN** a reader reads the argument `values` of `Element`
- **THEN** it says the value gives the initial value of each state and constant by name, such as a state
  `x` in `[0, oo)` in the units of the system, such as people or moles

### Requirement: Module docstrings name their concept in one plain line
The docstring of a private module of the core SHALL be one imperative line that names its concept in plain words. The
docstring of a package `__init__` SHALL be one imperative line, followed by at most one short paragraph that names the
kinds of thing the package holds.

#### Scenario: A private module
- **WHEN** a reader opens the module that defines `Element`
- **THEN** its docstring is the single line "Define the element whose states and constants its subclass declares."
