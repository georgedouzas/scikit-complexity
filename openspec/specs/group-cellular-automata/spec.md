# group-cellular-automata Specification

## Purpose
Lets a user run cellular automata over finitely generated groups, given by finite presentations, Mealy automata, or
permutation or matrix generators, decide their injectivity and surjectivity on finite universes, study linear automata
and subshifts, and measure their information content.

## Requirements

### Requirement: Injectivity and surjectivity are decided on finite universes
`automaton` SHALL take a `System` with an `Interaction` whose `DynamicLaw` has a `neighborhood` in its `update_params`
as its source, and SHALL decide injectivity, surjectivity, and pre-injectivity of the automaton on finite quotients and
windows, find Garden of Eden patterns, and find the inverse of a reversible automaton.

#### Scenario: Life has a Garden of Eden
- **WHEN** a user checks the Game of Life on a 6 × 6 torus
- **THEN** it is reported not surjective, with a configuration that has no preimage

#### Scenario: Reversible rule
- **WHEN** a user asks for the inverse of the elementary shift automaton
- **THEN** the result is the shift in the opposite direction, and their composition is the identity

### Requirement: Linear automata are decided algebraically
A linear automaton SHALL be a `DynamicLaw` with a `neighborhood` and `rule='linear'` in its `update_params`, whose
coefficients are a group-ring element whose invertibility and surjectivity `automaton` decides algebraically, with its
matrix and its Laurent polynomial as the kinds `'matrix'` and `'polynomial'`.

#### Scenario: Laplacian over a finite field
- **WHEN** a user checks the discrete Laplacian on the cycle of length 5 over the field with 2 elements
- **THEN** the answer matches the invertibility of the corresponding circulant matrix

### Requirement: Subshifts constrain configurations
A subshift of finite type SHALL be a `Subshift`, the domain of a state. The kinds `'admissible'`, `'violations'`, `'count'`,
and `'sample'` of `automaton` SHALL check configurations against forbidden patterns, count admissible patterns, and
sample admissible configurations. A run SHALL check that every cell holds a value of the alphabet, and SHALL NOT enforce
admissibility.

#### Scenario: Golden mean shift
- **WHEN** a user counts admissible words of length n in the subshift that forbids `11`
- **THEN** the counts follow the Fibonacci numbers, and the entropy estimate approaches the log of the golden ratio

#### Scenario: A run does not enforce admissibility
- **WHEN** a system whose state has the domain of the subshift that forbids `11` runs from a configuration that holds `11`
- **THEN** the run completes, and the kind `'admissible'` reports that configuration as not admissible

### Requirement: Automata information is measured
The analysis layer SHALL estimate the entropy of configuration sets along windows, track the spatial entropy rate of
runs, and compute difference patterns of single-cell perturbations.

#### Scenario: Entropy decreases
- **WHEN** an elementary automaton runs from a random configuration on a large ring
- **THEN** the spatial entropy rate never increases from one step to the next beyond estimation error

### Requirement: A cellular automaton is a system
A cellular automaton SHALL be a `System` with an `Interaction` whose `DynamicLaw` has a `neighborhood` in its
`update_params`, and no class SHALL duplicate it. A `simulate` run of the system until 1 SHALL be one step of the map on
configurations, and several steps SHALL be a loop over such runs or one `simulate` run of the system.

#### Scenario: A step and a run agree
- **WHEN** a user simulates the system of a shift until 1 twice, the second run from the last frame of the first, and
  simulates the system of the same rule from that configuration until 2
- **THEN** the last frame of the simulation equals the result of the loop

#### Scenario: No class for an automaton
- **WHEN** a user lists the public names of `skcomplex`
- **THEN** none is a class of an automaton, of a linear automaton, or of a subshift

### Requirement: Local rules read at state-dependent group elements
A local rule on a group space SHALL read, at every site `g`, the cells at the products `g x(g) s` for the words `s` of
a memory set, where `x(g)` is the group element that the first read state holds as the number of its site. On a finite
group every product SHALL be a site. On a ball a product outside it, or reached through a site outside it, SHALL read
the fill value of the space, as SHALL a value that names no site.

#### Scenario: The self-indexed shift on a finite group
- **WHEN** the rule `τ(x)(g) = x(g · x(g))` runs one step on the symmetric group of degree 3
- **THEN** every cell takes the value of the cell at the product of its site and its value in the group

#### Scenario: Products leave a ball
- **WHEN** the same rule runs on a ball of the free group
- **THEN** a cell whose product lies outside the ball takes the fill value

#### Scenario: Equivariance on a finite group
- **WHEN** a configuration is translated by a group element before one step on a finite group
- **THEN** the image is the translate of the image of the configuration

### Requirement: States take values in truncated power series rings
A state SHALL take values in the ring `K[[t]]` of formal power series over the rationals, the reals, or a prime field,
truncated at a declared order, holding every series by its coefficients as components. The ring SHALL multiply series
by the Cauchy product truncated at the order, reduce coefficients modulo the characteristic, and convert coefficients to
and from Sage's power series ring of the same precision.

#### Scenario: Truncated product
- **WHEN** `1 + t` and `1 - t` are multiplied in the ring truncated at order 4
- **THEN** the coefficients of the product are `1, 0, -1, 0`

#### Scenario: Coefficients round-trip through Sage
- **WHEN** coefficients are converted to a Sage power series and back
- **THEN** they are unchanged

### Requirement: Local rules update states of several components
A function local rule SHALL read and set states of several components per cell, receiving one row of components per
cell for every neighbour, and returning one row per cell. Table and totalistic rules SHALL reject such states with a
named error.

#### Scenario: Power series automaton
- **WHEN** the automaton `τ(x)(n) = x(n) - t x(n + 1)` over the rationals runs three steps from a single 1
- **THEN** the cells hold the coefficients of `(1 - t σ)^3` applied to it, the binomial coefficients with alternating
  signs at the matching powers of `t`

### Requirement: State-dependent memories run on the synchronous and random schedules
A rule over a memory read at state-dependent group elements SHALL run on the synchronous and random schedules, and
SHALL be rejected with a named error on the checkerboard and colored schedules and when it asks for degrees. A space
that is no group space SHALL reject such a memory with a named error.

#### Scenario: Schedules and spaces that refuse the memory
- **WHEN** the self-indexed shift, built inline, is given the checkerboard or the colored schedule, asks for degrees,
  or is set on a space that is no group space
- **THEN** a named error is raised in each case

### Requirement: Power series rings check their order and field
A power series ring whose order is not a positive integer, or whose field is unknown, SHALL raise a named error.

#### Scenario: Invalid ring
- **WHEN** a state declares a power series ring of order 0, or over a field that is not the rationals, the reals, or a
  prime field
- **THEN** a named error is raised
