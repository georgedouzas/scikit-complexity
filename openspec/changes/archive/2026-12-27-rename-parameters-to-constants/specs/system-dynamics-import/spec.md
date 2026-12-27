## MODIFIED Requirements

### Requirement: System files are translated into system modules
`SystemDynamicsTranslator(path)` SHALL, when run, set `source_` to the Python source of a system module that uses only
public names of the library, and `settings_` to the `start`, `until`, `dt`, and `save_every` of the file's control
section. The translator SHALL build the source from the abstract system of PySD's translators, never from the code PySD
generates.

#### Scenario: Teacup runs like PySD
- **WHEN** the teacup system is translated from its Vensim file, saved, imported, and simulated with its settings
- **THEN** the temperature at every saved time is within 1e-6 of PySD's run of the same file with the same time step

#### Scenario: XMILE reads like Vensim
- **WHEN** the same SIR system is translated from a Vensim file and from an XMILE file
- **THEN** the two systems have the same states, constants, and interactions

### Requirement: Translated modules have one shape
A translated module SHALL hold one element class whose states are the stocks and whose constants are the constants, one
system class, the flow table `FLOWS`, one observable per auxiliary under the element, and the run settings as module
constants, and SHALL import only public names of the library.

#### Scenario: Auxiliaries are observables
- **WHEN** the SIR system is translated and simulated with the observables of its module
- **THEN** the trajectory records every auxiliary of the file under `<element>.<snake-case name>`

#### Scenario: Flows only become a stock-flow system
- **WHEN** a file whose every stock changes only through flow variables, such as the SIR system, is translated
- **THEN** the module defines the element class, the table `FLOWS`, and a subclass of `BaseSystem`, imports nothing
  from a gallery module or from `skcomplex.systems`, and its run matches PySD within 1e-6

#### Scenario: A remaining rate keeps the element shape
- **WHEN** a file whose stock changes by `(target - stock) / adjustment_time` with no flow variable is translated
- **THEN** the module defines an element class of the stocks and an `Interaction` with a `DynamicLaw` that has a
  `rate`, and no flow interaction
