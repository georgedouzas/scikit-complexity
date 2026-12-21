## MODIFIED Requirements

### Requirement: The documentation offers two paths

The README and the user guide SHALL open by presenting two paths: start from a ready-made system of a gallery script,
or build a custom system from the core.

#### Scenario: First screen of the README

- **WHEN** a reader opens the usage section of the README
- **THEN** it links the gallery script of a ready-made system, and shows building a custom system from the core with
  code that runs

### Requirement: Custom systems are built from the core

Examples in the README and the user guide SHALL build custom systems from `skcomplex`, and SHALL import nothing from
`shared` or from a gallery script.

#### Scenario: Import from a field module

- **WHEN** a Python block of the README or the user guide imports anything from `shared` or from a gallery script
- **THEN** the documentation test fails and names the file and the line

#### Scenario: A field analysis in a guide page

- **WHEN** the guide page on quantum systems names `operator_measures`
- **THEN** it links the source of `docs/examples/shared/physics/quantum.py` and imports nothing from it, and the
  documentation test passes

#### Scenario: A field module in the prose

- **WHEN** the prose of the README or the user guide names a package `skcomplex.systems.<field>`
- **THEN** the documentation test fails and names the file and the line

#### Scenario: A custom system from the core alone

- **WHEN** a reader runs the first custom system of the README in a fresh interpreter
- **THEN** it simulates

### Requirement: The user guide is task-led
The user guide SHALL be ordered by what a modeler does: select a ready-made system in the gallery, change it, learn
the core components, build a custom system, check it, simulate it, analyse it, evaluate it, calibrate it, run
experiments, visualise it, and share it, followed by case studies and the glossary, decision guide, and troubleshooting
pages. Every current topic SHALL keep a section. Each section SHALL open with what the reader achieves, then show short
code, in the style of the README.

#### Scenario: Reading in order
- **WHEN** a reader follows the sections of the guide from the top
- **THEN** each section builds on the ones before it, and none needs a section that comes later

#### Scenario: No topic lost
- **WHEN** a reviewer compares the topics of the guide before and after the rewrite
- **THEN** every earlier topic has a section

### Requirement: The guide shows the values of its code
The documentation build SHALL run the Python blocks of the user guide and show the value of each top-level expression
below its block, with no `print` in the source. Strings SHALL show plain, and `None` and configurable objects SHALL show
nothing. A block that raises SHALL stop the build and name the block.

#### Scenario: Shown value
- **WHEN** a guide block ends with the expression `system.get_tags()` of a system that an earlier block builds
- **THEN** the built page shows the tags below the block

#### Scenario: Failing block
- **WHEN** a guide block raises an error during the documentation build
- **THEN** the build fails and names the page and the block

### Requirement: The prose is plain and lasting
The prose of the README, the guide, the docstrings, and the error messages SHALL use no semicolons and SHALL state no
hard-coded count of the gallery's systems, which goes stale. It SHALL say "in any field of science".

#### Scenario: Count in the prose
- **WHEN** a reviewer reads the README and the guide
- **THEN** no sentence states how many systems the gallery holds, except where generated from the gallery at build time

### Requirement: The documentation explains the system hierarchy
The documentation SHALL hold a systems page that explains `BaseSystem`, the composite `System`, and field realizations
in the gallery, with an executed example of a subclass that changes a system.

#### Scenario: A catalog page
- **WHEN** a reader looks for the catalog page of `SIRSystem`
- **THEN** no such page exists, and the gallery page of its example shows the script that defines it

#### Scenario: The systems page
- **WHEN** a reader opens the systems page
- **THEN** it shows `from skcomplex.systems import BaseSystem, System`, and its example of a subclass runs in the
  documentation build

### Requirement: A docstring summary names the kind of thing plainly
The summary line of every docstring of `skcomplex` SHALL be one line of at most 80 characters. The summary of a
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
unchanged and import nothing from `shared`.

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
- **WHEN** a code block of a family page of the core components imports a class from `shared`
- **THEN** the test session fails and names the page and the import

### Requirement: Each family has generated fact sheets and a comparison table
The family page of each family SHALL be generated from the code. It SHALL hold a comparison table with one row per
public class, giving what it adds, when to choose it, and its typical uses from its docstring, and a fact sheet per
class with its states, roles, parameters, law kinds, the times, solvers, and backends that accept it from its tags,
and links to its reference section, its API entry, and the gallery examples that use or subclass it.

#### Scenario: The fact sheet of an element
- **WHEN** a reader opens the family page of elements
- **THEN** the fact sheet of `Element` lists the variables it takes with their specs, the solvers that accept
  it, and links to gallery examples that use it or its field realizations, such as the metabolic networks of biology

#### Scenario: A new class
- **WHEN** a contributor adds a public element class with the comparison and uses paragraphs
- **THEN** the table and the fact sheets show it with no edit of the generator

### Requirement: Documents show every concept in runnable code
The README, the user guide, the generated family pages, and the gallery examples SHALL show every concept
they introduce with a concrete code block that runs in the test session or the documentation build. The prose SHALL be
short, precise, academic, and simple. It SHALL NOT be informal and SHALL NOT pile up terms that it does not define.

#### Scenario: A concept before its code
- **WHEN** a guide page introduces a distribution over the values of a trait
- **THEN** a runnable block that builds one follows the first paragraph that names it

#### Scenario: A semicolon in a document
- **WHEN** the prose of the README or of a user guide page outside its code blocks holds a semicolon
- **THEN** the test session fails and names the file and the line

### Requirement: Docstrings, guide, and catalog link to each other
Every reference section and tutorial SHALL link each core class it names to its API entry, every fact sheet SHALL link
the reference section and the gallery examples of its class, and every gallery example page SHALL link the core classes
it builds from. The documentation build SHALL fail on a broken link.

#### Scenario: From the catalog to the core
- **WHEN** a reader opens the gallery page of the SIR example
- **THEN** it links the core classes it builds from, each to its fact sheet or its section, and the source of each
  module of `shared` it imports

### Requirement: The test session guards the mechanical rules of docstrings
The test session SHALL check every module, public class, public function, and public method of `skcomplex` for a
summary line longer than 80 characters, and for a semicolon, a dash used as punctuation, or a banned phrase in the prose
of its docstring. Lines of doctest code and inline code SHALL be exempt.

#### Scenario: A long summary
- **WHEN** the summary line of a docstring of the core is longer than 80 characters
- **THEN** the test session fails and names the object and the length

#### Scenario: A semicolon in a docstring
- **WHEN** the prose of a docstring of the core holds a semicolon outside a line of doctest code
- **THEN** the test session fails and names the object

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
- **THEN** the guide leads to an `Element` with `size` on a `NetworkSpace` with an `UpdateLaw`, which steps in
  discrete time, and links their reference sections

### Requirement: Docstring examples are short and use real parts
The Examples section of a docstring of the core SHALL hold at most ten lines, output included, and the lines that import
names SHALL NOT count. It SHALL define no class only to have something to work on.

#### Scenario: A missing example part
- **WHEN** an example of a core docstring defines a class that is not the subject of the example
- **THEN** the test session fails and names the docstring

#### Scenario: An example that builds its system
- **WHEN** an example of a core docstring has five import lines and ten other lines
- **THEN** the test session accepts it, and an eleventh other line makes the session fail and name the docstring

## REMOVED Requirements

### Requirement: The guide documents the shared recipes and where a new component goes
**Reason**: The shared recipes of `skcomplex.systems.general` leave the package for the gallery package
`docs/examples/shared`, which the distribution does not contain.
**Migration**: The page of each gallery example links the source of the shared modules it imports, and the extension
page of the user guide keeps the placement rule of `package-layout`.
