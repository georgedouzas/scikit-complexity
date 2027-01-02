## MODIFIED Requirements

### Requirement: The guide is a reference of the core components for builders
The user guide SHALL hold one hand-written reference page per family of the core: elements, interactions, laws,
spaces with their neighbourhoods and times, and systems. Every public class SHALL have a section on what it models, how
it combines, its limits and errors, and its field realizations, with runnable examples from two fields that use it
unchanged and import nothing from `shared`.

#### Scenario: The elements page
- **WHEN** a reader opens the elements page of the core components reference
- **THEN** the section of `Element` simulates an epidemic and a bank account with the same element class and an
  `Interaction` with a `DynamicLaw` that has a `rate`, shows an error it raises with the message and the fix, and
  subclasses it into a field realization

#### Scenario: The examples run
- **WHEN** an example of a reference page raises an error it does not show or prints a wrong value
- **THEN** the test session fails and names the page and the block

#### Scenario: A class without a section
- **WHEN** a public class of a family has no section on its page
- **THEN** the test session fails and names the class and the page

#### Scenario: A recipe on a core page
- **WHEN** a code block of a family page of the core components imports a class from `shared`
- **THEN** the test session fails and names the page and the import

### Requirement: The guide holds a glossary, a decision guide for components, and a troubleshooting page
The user guide SHALL hold a glossary that defines every mathematical and library term the guide uses, including
component, a decision guide at `core_components/choosing_components.md` that leads from the features of a problem to
the core components that fit it, and a troubleshooting page with one section per public error class of the core that
shows code raising it, its message, and the fix.

#### Scenario: An error without a section
- **WHEN** a public error class of `skcomplex.errors` has no section on the troubleshooting page
- **THEN** the test session fails and names the class

#### Scenario: Choosing a component
- **WHEN** a reader starts the decision guide with a population that lives on a network and changes in discrete time
- **THEN** the guide leads to an `Element` with `size` on a `NetworkSpace` with a `DynamicLaw` that has an `update`,
  which steps in discrete time, and links their reference sections

### Requirement: Docstrings follow the scikit-learn layout
Every docstring of a public class or function of the core SHALL hold, in order, one summary line, one paragraph in plain
words with the formula when there is one, a line that links its section of the user guide, the arguments, a See Also
section, and an Examples section.

#### Scenario: The objective law
- **WHEN** a reader reads the docstring of `StaticLaw`
- **THEN** its body is one paragraph that says the system holds a relation among its states or minimises a scalar of
  them and names uses from several fields, and its See Also names `DynamicLaw`
