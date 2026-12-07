## MODIFIED Requirements

### Requirement: The documentation explains the system hierarchy
The documentation SHALL hold a systems page that explains `BaseSystem`, the composite `System`, general systems of the
core, and field realizations, with an executed example of a subclass that changes a ready-made system. The catalog
pages SHALL show, for each system, its class, its import path, its model parameters, and its capability tags.

#### Scenario: A catalog page
- **WHEN** a reader opens the page of `SIRSystem`
- **THEN** it shows `from skcomplex.systems.biology.epidemiology import SIRSystem`, the parameters, and the tags

### Requirement: A docstring summary names the kind of thing plainly
The summary line of every docstring of `skcomplex.core` SHALL be one line of at most 80 characters. The summary of a
public class SHALL start with "A" or "An" and name its kind, such as element, interaction, law, space, neighbourhood,
system, solver, spec, result, or error. The summary of a function SHALL be imperative. No summary line SHALL hold a term
of a scientific field from the list of the field-term test.

#### Scenario: A class summary
- **WHEN** a reader reads the summary line of `Element`
- **THEN** it reads "An element that holds named values of one thing or of a group of members."

#### Scenario: A summary that hides the kind
- **WHEN** the summary line of a public class of the core does not start with an article or does not name its kind
- **THEN** the test session fails and names the class and its summary line

#### Scenario: A field term in a summary
- **WHEN** the summary line of a public class or function of the core holds a field term such as "Species"
- **THEN** the test session fails and names the object and the term

### Requirement: The guide is a reference of the core components for builders
The user guide SHALL hold one hand-written reference page per family of the core: elements, interactions, laws,
spaces with their neighbourhoods and times, and systems. Every public class SHALL have a section on what it models, how
it combines, its limits and errors, and its field realizations, with runnable examples from two fields that use it
unchanged and import nothing from `skcomplex.systems`.

#### Scenario: The elements page
- **WHEN** a reader opens the elements page of the core components reference
- **THEN** the section of `Element` simulates an epidemic and a bank account with the same element class and an
  `Interaction` with a `RateLaw`, shows an error it raises with the message and the fix, and subclasses it into a
  field realization

#### Scenario: The examples run
- **WHEN** an example of a reference page raises an error it does not show or prints a wrong value
- **THEN** the test session fails and names the page and the block

#### Scenario: A class without a section
- **WHEN** a public class of a family has no section on its page
- **THEN** the test session fails and names the class and the page

#### Scenario: A recipe on a core page
- **WHEN** a code block of a family page of the core components imports a class from `skcomplex.systems`
- **THEN** the test session fails and names the page and the import

### Requirement: Each family has generated fact sheets and a comparison table
The family page of each family SHALL be generated from the code. It SHALL hold a comparison table with one row per
public class, giving what it adds, when to choose it, and its typical uses from its docstring, and a fact sheet per
class with its states, roles, parameters, law kinds, the times, solvers, and backends that accept it from its tags,
and links to its reference section, its API entry, and the catalog systems that use or subclass it.

#### Scenario: The fact sheet of an element
- **WHEN** a reader opens the family page of elements
- **THEN** the fact sheet of `Element` lists the variables it takes with their specs, the solvers that accept
  it, and links to catalog systems that use it or its field realizations, such as the metabolic networks of biology

#### Scenario: A new class
- **WHEN** a contributor adds a public element class with the comparison and uses paragraphs
- **THEN** the table and the fact sheets show it with no edit of the generator

### Requirement: Arguments are described by meaning and units
Every entry of an `Args` section of the core SHALL say what the value means, with its units, range, or allowed values
where they apply, and SHALL NOT describe how the code stores or processes it.

#### Scenario: An argument with units
- **WHEN** a reader reads the argument `values` of `Element`
- **THEN** it says the value gives the initial value of each state and parameter by name, such as a state
  `x` in `[0, oo)` in the units of the system, such as people or moles

### Requirement: Module docstrings name their concept in one plain line
The docstring of a private module of the core SHALL be one imperative line that names its concept in plain words. The
docstring of a package `__init__` SHALL be one imperative line, followed by at most one short paragraph that names the
kinds of thing the package holds.

#### Scenario: A private module
- **WHEN** a reader opens the module that defines `Element`
- **THEN** its docstring is the single line "Define the element whose states and parameters its subclass declares."

### Requirement: The guide holds a glossary, a decision guide for components, and a troubleshooting page
The user guide SHALL hold a glossary that defines every mathematical and library term the guide uses, including
component, a decision guide at `core_components/choosing_components.md` that leads from the features of a problem to
the core components that fit it, and a troubleshooting page with one section per public error class of the core that
shows code raising it, its message, and the fix.

#### Scenario: An error without a section
- **WHEN** a public error class of `skcomplex.core.errors` has no section on the troubleshooting page
- **THEN** the test session fails and names the class

#### Scenario: Choosing a component
- **WHEN** a reader starts the decision guide with a population that lives on a network and changes in discrete time
- **THEN** the guide leads to an `Element` with `size` on a `NetworkSpace` with an `UpdateLaw`, which steps in
  discrete time, and links their reference sections

### Requirement: The guide documents the shared recipes and where a new component goes
The core components guide SHALL hold a page on `skcomplex.systems.general`, the cross-domain recipes and general
systems that several fields share, with one section per public class of its concept subpackages in the template of
the family pages. The section SHALL name the core components the recipe is written with. The page SHALL state the
placement rule of `package-layout` word for word, with one worked example per step.

#### Scenario: A recipe and its primitives
- **WHEN** a reader opens the section of `ReactionInteraction` on the page of shared recipes
- **THEN** it imports the class from `skcomplex.systems.general.reactions`, runs an epidemic and a chemical reaction
  with it, and says that it is an `Interaction` whose `JumpLaw` changes are the stoichiometric vector

#### Scenario: Placing a new component
- **WHEN** a contributor reads the placement rule on the page of shared recipes
- **THEN** each step has an example, and an agent rule that economics and social both use leads to a concept
  subpackage of `skcomplex.systems.general`

#### Scenario: A shared recipe without a section
- **WHEN** a public class of a concept subpackage of `skcomplex.systems.general` has no section on the page
- **THEN** the test session fails and names the class
