# user-documentation Specification

## Purpose

Lead a reader to one of the two ways to use the library, a prebuilt system or a custom one, and let them find which components
work together before they simulate.

## Requirements

### Requirement: The documentation offers two paths

The README and the user guide SHALL open by presenting two paths: select a ready-made system from the catalog, or build
a custom system from the core.

#### Scenario: First screen of the README

- **WHEN** a reader opens the usage section of the README
- **THEN** it shows selecting and simulating a ready-made system by name, and building a custom system from the core,
  each with code that runs

### Requirement: Custom systems are built from the core

Examples in the README and the user guide SHALL build custom systems from `skcomplex.core`, and SHALL import ready-made
systems as classes from their subfield package `skcomplex.systems.<field>.<subfield>`. They MAY import an analysis of
one field and its result from the family package `skcomplex.systems.<field>.common.<family>` that holds it, and SHALL
import nothing else from field packages.

#### Scenario: Import from a field module

- **WHEN** a Python block of the README or the user guide imports anything but a system class from a package of
  `skcomplex.systems.<field>`, or anything but an analysis or its result from a family package of a field
- **THEN** the documentation test fails and names the file and the line

#### Scenario: A field analysis in a guide page

- **WHEN** the guide page on quantum systems imports `operator_measures` from
  `skcomplex.systems.physics.common.quantum` and names that package in its prose
- **THEN** the documentation test passes

#### Scenario: A field module in the prose

- **WHEN** the prose of the README or the user guide names a package of `skcomplex.systems.<field>` other than a
  subfield package or a family package of the field
- **THEN** the documentation test fails and names the file and the line

#### Scenario: A custom system from the core alone

- **WHEN** a reader runs the first custom system of the README in a fresh interpreter
- **THEN** it simulates, and no module of `skcomplex.systems.<field>` is loaded

### Requirement: A user can find compatible components

The user guide SHALL explain the order of choices for a system: time and space, elements, interactions, and solver. It SHALL
show how to read what an interaction needs and what an element carries, in code and on the compatibility page.

#### Scenario: Asking before building

- **WHEN** a reader follows the guide to choose an interaction for an element
- **THEN** the guide's code reads the interaction's requirements and the element's states, and shows the two agree

#### Scenario: Getting it wrong

- **WHEN** a reader follows the guide's example that binds an interaction to an element without the state it reads
- **THEN** the guide shows the report that names the role, the state, and the fix

### Requirement: The user guide is task-led
The user guide SHALL be ordered by what a modeler does: select a ready-made system, change it, learn the core
components, build a custom system, check it, simulate it, analyse it, evaluate it, calibrate it, run experiments,
visualise it, and share it, followed by case studies and the glossary, decision guide, and troubleshooting pages. Every
current topic SHALL keep a section. Each section SHALL open with what the reader achieves, then show short code, in the
style of the README.

#### Scenario: Reading in order
- **WHEN** a reader follows the sections of the guide from the top
- **THEN** each section builds on the ones before it, and none needs a section that comes later

#### Scenario: No topic lost
- **WHEN** a reviewer compares the topics of the guide before and after the rewrite
- **THEN** every earlier topic has a section

### Requirement: The README shows code only
The Python blocks of the README SHALL hold code only, with no `print` and no output written by hand, on GitHub and on
the documentation site. Blocks that build on earlier ones SHALL be marked as their continuation and render on the site.

#### Scenario: Continuation block on the site
- **WHEN** the documentation site renders a README block marked `python continuation`
- **THEN** it shows as highlighted Python code

### Requirement: The guide shows the values of its code
The documentation build SHALL run the Python blocks of the user guide and show the value of each top-level expression
below its block, with no `print` in the source. Strings SHALL show plain, and `None` and configurable objects SHALL show
nothing. A block that raises SHALL stop the build and name the block.

#### Scenario: Shown value
- **WHEN** a guide block ends with the expression `SIRSystem().get_tags()`
- **THEN** the built page shows the tags below the block

#### Scenario: Failing block
- **WHEN** a guide block raises an error during the documentation build
- **THEN** the build fails and names the page and the block

### Requirement: The prose is plain and lasting
The prose of the README, the guide, the docstrings, and the error messages SHALL use no semicolons and SHALL state no
hard-coded count of the catalog's systems, which goes stale. It SHALL say "in any field of science".

#### Scenario: Count in the prose
- **WHEN** a reviewer reads the README and the guide
- **THEN** no sentence states how many systems the catalog holds, except where generated from the catalog at build time

### Requirement: The documentation follows the scikit-learn split
The README, the user guide, every docstring example, and every gallery example SHALL use `simulate`, the analysis
functions, and the experiment functions.

#### Scenario: A gallery example
- **WHEN** a gallery example runs a system
- **THEN** it calls `simulate` and the analysis functions, and no `Simulation` or `*Analysis` class

### Requirement: Compatibility is documented per family from tags
The documentation SHALL hold one page per family, which are elements, interactions, laws, spaces, systems, solvers,
backends, analyses, and experiments, at `components/<family>.md`, generated by `docs/generate_components.py`. Each page
SHALL be generated from the tags, with a table of what each class declares or accepts and worked, executed examples of
a compatible and an incompatible combination with the error it raises. The single compatibility page SHALL be removed.

#### Scenario: Choosing a solver
- **WHEN** a reader opens the solvers page
- **THEN** it shows, for each solver, the tags it supports, and an example where a mismatched solver raises an error
  naming the tag

#### Scenario: The family pages in the navigation
- **WHEN** the documentation builds
- **THEN** the navigation holds a section "Components" with the nine family pages, and no page under `parts/` but the
  redirects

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

### Requirement: A docstring of a cross-domain component names uses from several fields
The body paragraph of every docstring of a public class and function of the core components, the analysis functions,
and the experiment functions SHALL say in plain words what the thing does, and SHALL name concrete uses from at least two
fields of science in one sentence.

#### Scenario: The declared element
- **WHEN** a reader reads the docstring of `Element`
- **THEN** one sentence names uses such as people infected in an epidemic and moles of a chemical species

#### Scenario: An analysis function
- **WHEN** a reader reads the docstring of `recurrence`
- **THEN** it says what a recurrence is in plain words and names uses from at least two fields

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

### Requirement: The guide shows how the components fit together
The reference SHALL open with a page that explains how elements, interactions, laws, spaces, times, and systems fit
together as the components of a system, with diagrams of their relations and of the run of a system from `prepare` to
a trajectory, and a worked example that builds one system step by step, running the code after every step.

#### Scenario: The diagrams render
- **WHEN** the documentation builds the page on how the components fit
- **THEN** its diagrams render as figures and the build reports no error

#### Scenario: The worked example
- **WHEN** a reader runs the blocks of the worked example in order
- **THEN** each block runs, and the last one simulates the finished system

### Requirement: Arguments are described by meaning and units
Every entry of an `Args` section of the core SHALL say what the value means, with its units, range, or allowed values
where they apply, and SHALL NOT describe how the code stores or processes it.

#### Scenario: An argument with units
- **WHEN** a reader reads the argument `values` of `Element`
- **THEN** it says the value gives the initial value of each state and parameter by name, such as a state
  `x` in `[0, oo)` in the units of the system, such as people or moles

### Requirement: Jargon is defined where it appears
A docstring or a document SHALL use a term of one field or of the library's internals only with a plain definition in
the same docstring or page, and SHALL call `prepare` and `run` the main public methods, never verbs.

#### Scenario: An undefined term
- **WHEN** a docstring names a class axis or an attractor
- **THEN** the same docstring says what it is in plain words

#### Scenario: The word verb
- **WHEN** a docstring of the core holds the word "verb" or "verbs"
- **THEN** the test session fails and names the object

### Requirement: Module docstrings name their concept in one plain line
The docstring of a private module of the core SHALL be one imperative line that names its concept in plain words. The
docstring of a package `__init__` SHALL be one imperative line, followed by at most one short paragraph that names the
kinds of thing the package holds.

#### Scenario: A private module
- **WHEN** a reader opens the module that defines `Element`
- **THEN** its docstring is the single line "Define the element whose states and parameters its subclass declares."

### Requirement: Documents show every concept in runnable code
The README, the user guide, the generated family and systems pages, and the gallery examples SHALL show every concept
they introduce with a concrete code block that runs in the test session or the documentation build. The prose SHALL be
short, precise, academic, and simple. It SHALL NOT be informal and SHALL NOT pile up terms that it does not define.

#### Scenario: A concept before its code
- **WHEN** a guide page introduces a distribution over the values of a trait
- **THEN** a runnable block that builds one follows the first paragraph that names it

#### Scenario: A semicolon in a document
- **WHEN** the prose of the README or of a user guide page outside its code blocks holds a semicolon
- **THEN** the test session fails and names the file and the line

### Requirement: The prose reads as natural human writing
Docstrings and documents SHALL use no semicolons and no dashes as punctuation: no em dash, no en dash, and no hyphen
between spaces. Hyphenated words, list markers, and code stay allowed. They SHALL NOT use stock openers, closers, or
filler words from a banned list. They SHALL vary sentence length, prefer precise verbs, use a paragraph where a list
adds nothing, and back every claim with code or a reference.

#### Scenario: A dash in prose
- **WHEN** the prose of a docstring of the core, the README, a user guide page, or a gallery example holds an em dash,
  an en dash, or a hyphen between spaces outside code
- **THEN** the test session fails and names the file or the object and the line

#### Scenario: A banned phrase
- **WHEN** such prose holds a banned phrase such as "it is worth noting", "delve", "leverage", "seamless", "robust",
  or "powerful" outside code and the titles of cited references
- **THEN** the test session fails and names the file or the object and the phrase

### Requirement: The guide teaches the workflows of a system end to end
The user guide SHALL hold one tutorial per workflow: build, check, simulate, analyse, evaluate, calibrate, experiment,
visualise, and share. Each tutorial SHALL follow one running example, show every public function or method of its
workflow with runnable code, and explain each result it prints.

#### Scenario: The calibrate tutorial
- **WHEN** a reader follows the calibrate tutorial
- **THEN** it fits the running example to data with every method of `calibrate`, prints the estimates and the
  diagnostics of each, and says when to choose each method

#### Scenario: The check tutorial
- **WHEN** a reader follows the check tutorial
- **THEN** it prepares the running example, reads its tags, and triggers the common validation errors, showing each
  message and the fix

### Requirement: Case studies run the whole workflow in several fields
The user guide SHALL hold at least two complete case studies from different fields. Each SHALL take one system through
building, checking, simulating, analysing, evaluating or calibrating, experimenting, and visualising, with data or a
known result to compare against, and every block SHALL run in the test session.

#### Scenario: An epidemic calibrated to case data
- **WHEN** a reader follows the epidemic case study
- **THEN** it builds an SIR system, calibrates it to published outbreak counts, checks the fit and the posterior, and
  runs scenarios of the calibrated system

#### Scenario: A phase transition
- **WHEN** a reader follows the lattice case study
- **THEN** it sweeps a spin lattice over temperature and locates the transition near the known critical value

### Requirement: Docstrings, guide, and catalog link to each other
Every reference section and tutorial SHALL link each core class it names to its API entry, every fact sheet SHALL link
the reference section and the catalog systems of its class, and every catalog system page SHALL link the core classes
it builds from. The documentation build SHALL fail on a broken link.

#### Scenario: From the catalog to the core
- **WHEN** a reader opens the catalog page of `SIRSystem`
- **THEN** it links the core classes and the shared recipes of `skcomplex.systems.general` it builds from, each to its
  fact sheet or its section

### Requirement: The test session guards the mechanical rules of docstrings
The test session SHALL check every module, public class, public function, and public method of `skcomplex.core` for a
summary line longer than 80 characters, and for a semicolon, a dash used as punctuation, or a banned phrase in the prose
of its docstring. Lines of doctest code and inline code SHALL be exempt.

#### Scenario: A long summary
- **WHEN** the summary line of a docstring of the core is longer than 80 characters
- **THEN** the test session fails and names the object and the length

#### Scenario: A semicolon in a docstring
- **WHEN** the prose of a docstring of the core holds a semicolon outside a line of doctest code
- **THEN** the test session fails and names the object

### Requirement: Documentation shows only the public interface
Docstrings, their examples, the README, the user guide, and the gallery SHALL use only public names. No example SHALL
call a private method or read a private attribute. A subclass MAY define a documented extension hook, such as
`_get_laws`, and no example SHALL call one.

#### Scenario: A docstring example calls a private method
- **WHEN** a `>>>` line of a docstring in `src/skcomplex` calls `obj._name(...)` or reads `obj._name`
- **THEN** the test session fails and names the file, the line, and the private name

#### Scenario: A guide page subclasses a hook
- **WHEN** an extension page defines `def _get_laws(self, namespace)` in a subclass
- **THEN** the documentation test passes, because defining a documented hook is not calling a private name

#### Scenario: A code block reads a private attribute
- **WHEN** a code block of the README or the user guide reads `system._parts`
- **THEN** the documentation test fails and names the page and the line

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

### Requirement: Moved pages redirect
A documentation page that moves SHALL keep its former URL as a redirect to its new URL that keeps the anchor, through
the `redirect_maps` of the `redirects` plugin in `properdocs.yml`. The strict build SHALL fail on a link to a missing
page or a missing anchor inside the documentation.

#### Scenario: A former family page
- **WHEN** a reader opens `parts/elements/#element` on the published site
- **THEN** the browser lands on `components/elements/#element`

#### Scenario: A former guide page
- **WHEN** a reader opens `overview/user_guide/core_components/choosing_parts/`
- **THEN** the browser lands on `overview/user_guide/core_components/choosing_components/`

#### Scenario: A broken anchor
- **WHEN** a page links `extend_the_library.md#where-a-new-part-goes` after the heading was renamed
- **THEN** the strict build fails and names the link

### Requirement: Docstrings follow the scikit-learn layout
Every docstring of a public class or function of the core SHALL hold, in order, one summary line, one paragraph in plain
words with the formula when there is one, a line that links its section of the user guide, the arguments, a See Also
section, and an Examples section.

#### Scenario: The objective law
- **WHEN** a reader reads the docstring of `ObjectiveLaw`
- **THEN** its body is one paragraph that says the system minimises a scalar of its states and names uses from several
  fields, and its See Also names `ConstraintLaw`

### Requirement: Docstring examples are short and use real parts
The Examples section of a docstring of the core SHALL hold three to six lines of code and SHALL define no class only to
have something to work on.

#### Scenario: A missing example part
- **WHEN** an example of a core docstring defines a class that is not the subject of the example
- **THEN** the test session fails and names the docstring

### Requirement: Formatting keeps docstring summaries on one line
The formatting of the repository SHALL never move part of a docstring summary onto a second line, so a formatted
source never fails the docstring checks because of the formatting.

#### Scenario: A summary longer than the line
- **WHEN** the formatting session runs on a module whose docstring summary is longer than the line
- **THEN** the summary stays on one line, and the checks name the module and the line of the long summary
