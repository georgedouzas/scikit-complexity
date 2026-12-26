## Purpose

Lets a user translate SBML kinetic models, such as the curated models of BioModels, into system modules built on the
core's laws and the general reactions, which compile, run, and analyse like hand-written systems.

## ADDED Requirements

### Requirement: SBML files are translated into system modules
`SbmlTranslator(path)` SHALL, when run, set `source_` to the Python source of a system module that uses only public
names of the library, and `system_` to the document libSBML reads from the file. It SHALL read SBML files of Level 2
and Level 3, and SHALL report the errors libSBML finds in the file in one named error.

#### Scenario: First-order decay
- **WHEN** a file with one species `A` of amount 10 and one reaction `A -> 0` with the kinetic law `k * A`, `k = 0.5`,
  is translated, saved, imported, and simulated until time 4
- **THEN** the amount of `A` at every saved time is within 1e-6 of `10 exp(-0.5 t)`

#### Scenario: Invalid file
- **WHEN** a file whose reaction names a species the file does not declare is translated
- **THEN** a `ValidationError` lists the error that libSBML reports, with its line

#### Scenario: Not an SBML file
- **WHEN** a user prepares the translator on a path that does not exist or does not end in `.xml` or `.sbml`
- **THEN** a `ValidationError` names the path and the suffixes it takes

### Requirement: Translated modules have one shape
A translated module SHALL hold one element class of the variables of the file, one system class named after the model
id or the given name, one function per kinetic law and per assignment rule, and one function that returns the
observables. The system class SHALL take every constant parameter, every constant compartment size, and every local
parameter, as `<reaction>_<parameter>`, as keyword arguments with the values of the file as defaults, and the mode of
its reactions.

#### Scenario: Parameters reach set_params
- **WHEN** the decay system is translated and a user calls `set_params(k=1.0)` before simulating it
- **THEN** the amount of `A` follows `10 exp(-t)` within 1e-6

#### Scenario: Local parameters keep their reaction
- **WHEN** two reactions of a file each declare a local parameter `k`
- **THEN** the system class takes them as `<first reaction>_k` and `<second reaction>_k`, and each kinetic law reads its
  own

#### Scenario: Reserved id
- **WHEN** a file declares a parameter with the id `solver` or `lambda`
- **THEN** the error names the parameter and says that its id clashes with the system module

### Requirement: Species are amounts in their compartments
Every species SHALL be a state that holds its amount, a formula SHALL read a species given in concentration as its
amount divided by the size of its compartment, and the module SHALL record the concentration of every species given in
concentration as the observable `<species>_concentration`. A species with a boundary condition SHALL change only by
rules and events, and a constant species SHALL be a parameter.

#### Scenario: Transport between compartments
- **WHEN** a reaction moves a species from a compartment of size 1 to a compartment of size 2 at the rate `k * A1`, with
  both species given in concentration
- **THEN** the total amount stays constant within 1e-9, and the concentration in the larger compartment rises at half
  the rate the concentration in the smaller one falls

#### Scenario: Boundary species
- **WHEN** a reaction consumes a species with a boundary condition
- **THEN** the species keeps its value, and the kinetic law reads it

### Requirement: Reactions become general reactions
Every reaction SHALL become a `ReactionInteraction` of `shared.general.reactions` whose reactants and
products carry the stoichiometry of the file and whose propensity is the kinetic law. In the mode `'jump'` the
reactions SHALL run as jumps of the kinetic law.

#### Scenario: Michaelis and Menten
- **WHEN** a file of the enzyme reactions `E + S <-> ES -> E + P` with mass action laws is translated and run
- **THEN** the trajectory matches SciPy's `solve_ivp` of the four rate equations within a relative tolerance of 1e-6,
  and the total enzyme stays constant within 1e-9

#### Scenario: Reactions as jumps
- **WHEN** the decay system with an amount of 100 items is simulated in the mode `'jump'` with a seed
- **THEN** every saved amount is a whole number, and the mean over 200 runs at time 1 is within 3 standard errors of
  `100 exp(-0.5)`

### Requirement: Rules and initial assignments become laws and functions
A rate rule SHALL become a `DynamicLaw` rate on its variable, an assignment rule a function that the laws read and an
observable under its id, and an algebraic rule a `StaticLaw` constraint whose target is the variable that no reaction,
rule, or constant fixes. An initial assignment SHALL set a start value from the constants, so that it follows a change
of the constants it reads.

#### Scenario: Rate rule on a compartment
- **WHEN** a compartment grows by the rate rule `dV/dt = r * V` and holds a species of fixed amount
- **THEN** the concentration observable of the species falls as `exp(-r t)` within 1e-6

#### Scenario: Assignment rule
- **WHEN** a parameter `total` has the assignment rule `A + B` and a kinetic law reads it
- **THEN** the trajectory records `total` at every frame equal to the sum of the amounts, and the run matches the run
  with `A + B` written in the kinetic law within 1e-9

#### Scenario: Initial assignment follows its parameter
- **WHEN** the start amount of `A` is the initial assignment `2 * a0` and a user calls `set_params(a0=3.0)`
- **THEN** the run starts with `A` at 6

#### Scenario: Algebraic rule
- **WHEN** a file holds the algebraic rule `0 = A + B - total` with `B` fixed by no reaction or rule
- **THEN** the trajectory holds `B` equal to `total - A` at every frame within 1e-8

### Requirement: Events reset values at crossings
An event whose trigger is one relation of two expressions SHALL become a `DynamicLaw` event whose guard is the
difference of the two sides, crossing upwards for `>` and `>=` and downwards for `<` and `<=`, and whose reset holds the
event assignments, evaluated at the crossing.

#### Scenario: Dose at a time
- **WHEN** an event with the trigger `time >= 5` sets the amount of `A` to 10 in the decay system
- **THEN** the trajectory records one crossing at time 5 within 1e-6, and the amount of `A` after it follows
  `10 exp(-0.5 (t - 5))` within 1e-6

#### Scenario: Threshold on a species
- **WHEN** an event with the trigger `A < 1` adds 5 to the amount of `A`
- **THEN** the amount of `A` never falls below 1 by more than the event tolerance of the solver

### Requirement: Reference models run like their references
Translated cases of the SBML Test Suite SHALL match the results of each case within its absolute and relative
tolerances, and a curated BioModels file SHALL match the published equations of its model.

#### Scenario: Cases of the test suite
- **WHEN** the committed cases of the semantic SBML Test Suite, with the tags of reactions, compartments, local
  parameters, function definitions, assignment rules, rate rules, algebraic rules, initial assignments, and events
  without delays, are translated and run at the times of their results
- **THEN** every variable each case reports is within the tolerances of the case

#### Scenario: Repressilator
- **WHEN** the BioModels file BIOMD0000000012, the repressilator of Elowitz and Leibler, is translated and run until
  time 1000
- **THEN** the six amounts are within a relative tolerance of 1e-6 of SciPy's `solve_ivp` of the six published
  equations, and the protein amounts oscillate

### Requirement: Untranslatable constructs are reported together
Running the translator on a file with constructs that have no counterpart SHALL raise one named error that lists every
such construct with its id. The constructs SHALL be those of events, reactions, formulas, rules, and packages that the
scenarios below name.

#### Scenario: Several constructs
- **WHEN** a file holds an event with a delay, a fast reaction, and a reaction without a kinetic law
- **THEN** the error names the event, both reactions, and the construct of each

#### Scenario: Events without a counterpart
- **WHEN** a file holds an event with a priority, an event whose trigger joins two relations with `and`, and an event
  whose trigger starts false
- **THEN** the error names the three events and the construct of each

#### Scenario: Reactions and formulas without a counterpart
- **WHEN** a file holds a species reference with variable stoichiometry, a conversion factor, and a kinetic law that
  calls `rateOf`
- **THEN** the error names the species reference, the conversion factor, and the reaction

#### Scenario: Rules without a counterpart
- **WHEN** a file holds two algebraic rules and one undetermined variable, and an initial assignment that reads a
  value an assignment rule sets
- **THEN** the error names both algebraic rules and the initial assignment

#### Scenario: Flux balance file
- **WHEN** a file requires the package `fbc`
- **THEN** the error names the package and says that metabolic networks load with `load_network` of the metabolism
  family

### Requirement: The translator needs the extra exchange
The translator SHALL load libSBML from the optional extra `exchange` when it is prepared, SHALL name `exchange` in its
tags, and SHALL raise `MissingExtraError` naming the translator, the extra, and the install command when the extra is
not installed. Importing the package SHALL NOT import libSBML.

#### Scenario: Extra missing
- **WHEN** a user prepares the translator in an environment without the `exchange` extra
- **THEN** a `MissingExtraError` says `pip install 'scikit-complexity[exchange]'`

#### Scenario: One extra for every file format
- **WHEN** a user installs `scikit-complexity[exchange]`
- **THEN** the translators of Vensim, XMILE, and SBML files and the FMU solver all run
