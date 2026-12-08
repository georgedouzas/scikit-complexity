# symbolic-analysis Specification

## Purpose

Lets a user write laws as Sage symbolic expressions, and gives the equations behind a system and their exact solution
where one exists, using Sage and Maxima.

## Requirements

### Requirement: Systems expose their equations
The analysis layer SHALL return the symbolic equations of a system with symbolic laws, one per state variable, as Sage
relations.

#### Scenario: Equations of a population
- **WHEN** a user asks for the equations of a logistic growth system
- **THEN** the result holds the Sage relation `diff(n(t), t) == r * n(t) * (1 - n(t) / K)`

### Requirement: ODE systems are solved exactly where possible
The analysis layer SHALL solve the equations of an ODE system as functions of time, with integration constants or with
the initial state of the system as initial conditions.

#### Scenario: Free particle
- **WHEN** a user solves a free particle in one dimension without initial conditions
- **THEN** the position is a linear function of time with two integration constants

#### Scenario: Harmonic oscillator with initial conditions
- **WHEN** a user solves a harmonic oscillator using the initial state of the system
- **THEN** the position is a combination of a sine and a cosine of `sqrt(k / m) * t` that matches the initial state

#### Scenario: Not an ODE
- **WHEN** a user solves a system that is not an ODE
- **THEN** a named error is raised that names the form

### Requirement: Sage expressions are accepted
Laws, energies, pair potentials, and boundaries SHALL be written as Sage symbolic expressions, without any optional
installation, and the symbols the framework gives a component SHALL be Sage symbols that carry the domains of their
variables. A NumPy scalar given as a law value SHALL become a Sage number, and a law value that is a NumPy array SHALL
raise a named validation error that names the law's target.

#### Scenario: Sage force
- **WHEN** a constant force is given as a Sage expression
- **THEN** the system compiles and simulates with the trajectory of the same force given as a number

#### Scenario: Symbols are Sage symbols
- **WHEN** a component's `laws` method receives its symbols
- **THEN** every scalar symbol is a Sage symbolic expression, and every vector state is a Sage vector with one
  component per dimension of the space

#### Scenario: NumPy scalar times a vector
- **WHEN** a rate law of a vector state `v` has the value `np.float64(2.0) * v * v`, which NumPy builds as an
  element-wise array
- **THEN** compiling raises a named validation error that names the state and asks to convert the NumPy scalar with
  `float`, instead of running the element-wise product

#### Scenario: NumPy scalar as a value
- **WHEN** a rate law has the value `np.float64(-0.5) * x` for a scalar state `x`, or the value `np.float64(1.0)`
- **THEN** the system compiles and its trajectory equals that of the same law written with Python floats

### Requirement: SymPy expressions are rejected
A law that receives a SymPy expression SHALL raise a named validation error that names the component and the law and
tells the user to write the expression in Sage.

#### Scenario: SymPy rate
- **WHEN** an interaction returns a rate law whose value is a SymPy expression
- **THEN** compiling raises a named validation error that names the interaction and suggests a Sage expression

### Requirement: Equations keep their written order
The analysis layer SHALL return the equations of higher-order states as relations of their highest derivatives, and
those of lagged states as relations of their past values.

#### Scenario: Pendulum equation
- **WHEN** a user asks for the equations of a pendulum with an angle of order 2
- **THEN** the result holds `diff(theta(t), t, 2) == -g sin(theta(t)) / l`, and no separate velocity equation

### Requirement: Equations of any order are solved exactly where possible
The analysis layer SHALL solve single equations of any order with initial values of every derivative, and systems of
them after reduction to first order.

#### Scenario: Small-angle pendulum
- **WHEN** a user solves `θ'' = -(g / l) θ` with `θ(0) = 0.1` and `θ'(0) = 0`
- **THEN** the solution is `0.1 cos(sqrt(g / l) t)`

#### Scenario: Third-order linear equation
- **WHEN** a user solves `x''' = -x'` with `x(0) = 0`, `x'(0) = 1`, and `x''(0) = 0`
- **THEN** the solution is `sin(t)`

### Requirement: No closed form is never reported as a solution
The analysis layer SHALL return a solution only when it contains no unevaluated transforms, integrals, or unknown
functions of time, and SHALL otherwise raise the named error that suggests numeric simulation.

#### Scenario: Nonlinear pendulum
- **WHEN** a user solves the pendulum with `sin θ`
- **THEN** a named error says that no closed form was found, instead of returning unevaluated transforms

### Requirement: Parameter signs reach the solver
Parameters SHALL give the symbolic solver their sign from their domain or, for real domains, from their current value.
A sign question that remains SHALL raise a named error that names the parameters and suggests declaring their domain.

#### Scenario: Plain positive numbers
- **WHEN** a user solves the small-angle pendulum with `g` and `l` given as plain positive numbers
- **THEN** the solution is returned without a sign question

### Requirement: Fixed points and their stability are derived
The analysis layer SHALL find the fixed points of ODE systems and maps, derive their Jacobians, and classify each fixed
point's stability from its eigenvalues, also for systems whose groups of at most 64 members read reductions, which it
expands into one equation per member.

#### Scenario: Lotka-Volterra centre
- **WHEN** a user analyses prey with exponential growth rate `r`, predators with mortality `d`, and predation with
  rates `a` for the prey and `b` for the predators
- **THEN** the interior fixed point has prey `d / b` and predators `r / a`, and its eigenvalues are purely imaginary,
  classified as a centre

#### Scenario: Logistic map period one
- **WHEN** a user analyses the logistic map at r = 2.5
- **THEN** the fixed point `1 - 1 / r` is classified as stable

#### Scenario: Hawks and doves as a group
- **WHEN** a user analyses replicator dynamics of hawks and doves, two members of a group, with `V < C`
- **THEN** a fixed point has the hawk share `V / C` and is classified as stable

#### Scenario: Group above the limit
- **WHEN** a user derives the Jacobian of a group of 1000 members that reads reductions
- **THEN** a named error is raised that states the limit of 64 members and suggests analysing a smaller group

### Requirement: Vector-field divergence is derived
The analysis layer SHALL derive the divergence of a system's vector field.

#### Scenario: Volume preservation
- **WHEN** a user derives the divergence of a frictionless harmonic oscillator
- **THEN** the divergence is 0

### Requirement: Poisson brackets decide conservation
`invariants` SHALL compute the Poisson brackets of expressions given as `Observable`s over the canonical
pairs of a system's `HamiltonianInteraction`s, and SHALL decide whether each expression is conserved, from its Poisson
bracket with the Hamiltonian for a Hamiltonian system and from its Lie derivative along the vector field otherwise. It
SHALL decide symbolically, or numerically at random states when simplification does not decide, and SHALL report which
method decided.

#### Scenario: Energy and angular momentum
- **WHEN** a user checks the energy, the angular momentum, and the first momentum component of the Kepler problem
- **THEN** the energy and the angular momentum are reported conserved, and the momentum component is reported not
  conserved with its rate of change

#### Scenario: Jacobi integral of a Lagrangian system
- **WHEN** a user checks the Jacobi integral of a restricted three-body problem written with `EulerLagrangeInteraction`
- **THEN** it is reported conserved from the Lie derivative along the vector field

#### Scenario: Brackets without canonical pairs
- **WHEN** a user asks for the Poisson brackets of a system with no `HamiltonianInteraction`
- **THEN** `AnalysisError` is raised that names `HamiltonianInteraction`

### Requirement: Symmetries are checked by the analysis
`noether` of `skcomplex.systems.physics.common.mechanics` SHALL take a symmetry as its `generator`, a function that
maps coordinates to their infinitesimal variations, with a `label` that names it in errors, given to the analysis rather than declared on the system, SHALL check it against the Hamiltonian of the
system's `HamiltonianInteraction`s or the summed Lagrangian of its `EulerLagrangeInteraction`s, and SHALL return the
Noether charge of the symmetry.

#### Scenario: Rotation invariance
- **WHEN** a user checks the rotation of the plane against the Kepler problem
- **THEN** the analysis confirms invariance, and the Noether charge equals the angular momentum

#### Scenario: Broken symmetry
- **WHEN** a user checks a translation of the first coordinate against Hénon-Heiles
- **THEN** the analysis reports no invariance and returns the first-order change of the Hamiltonian as the remainder

### Requirement: Fixed points keep per-member interaction parameters
The fixed-point analysis SHALL give every member of a group its own value of each parameter that an interaction bound
to the group declares with one value per member, in the equations, the Jacobian, the fixed points, and the
eigenvalues, as it does for the parameters of the group's element. It MUST NOT replace the values of the members by
that of the first member.

#### Scenario: One species of generalized Lotka-Volterra
- **WHEN** a user analyses `GeneralizedLotkaVolterraSystem` with one species, `b = [1.0]` and `a = [[-0.5]]`
- **THEN** the Jacobian is `b + 2 a x`, the fixed points are 0 and 2, and the point 2 has the eigenvalue -1 and is
  classified as a stable node

#### Scenario: Species with different growth rates
- **WHEN** a user analyses `GeneralizedLotkaVolterraSystem` with `b = [1.0, 2.0]` and `a = [[-1, 0], [0, -1]]`
- **THEN** the fixed points are `(0, 0)`, `(0, 2)`, `(1, 0)`, and `(1, 2)`, and at `(1, 2)` the eigenvalues are -1
  and -2, those of `diag(b + A x) + diag(x) A`, classified as a stable node

#### Scenario: Interacting species with different growth rates
- **WHEN** a user analyses the stability of `GeneralizedLotkaVolterraSystem` with `b = [1.0, 2.0]` and
  `a = [[-1, -0.5], [-0.5, -1]]` at the point `(0, 2)`
- **THEN** the eigenvalues are 0 and -2, those of `diag(b + A x) + diag(x) A`

### Requirement: Fixed points of periodic states cover one period
For a state whose rates are all periodic in it, by its declared period or by being unchanged under a shift of `2π`,
the fixed-point analysis SHALL return every fixed point in one period, each with its classification, and SHALL report
points that differ by whole periods once.

#### Scenario: Both branches of the Adler equation
- **WHEN** a user analyses `AdlerEquationSystem(detuning=0.5, epsilon=1.0)` without `points`
- **THEN** the fixed points are `-arcsin(Δω/ε)`, classified as an unstable node, and `π + arcsin(Δω/ε)`, equal to
  `7π/6` at these values, classified as a stable node

#### Scenario: Substituted parameters
- **WHEN** a user analyses the same system with its parameters substituted before solving
- **THEN** the fixed points are `-π/6` and `7π/6`, with the same classifications

#### Scenario: Outside the locking range
- **WHEN** a user analyses `AdlerEquationSystem(detuning=2.0, epsilon=1.0)` without `points`
- **THEN** no fixed point is returned

### Requirement: Found fixed points are real
The fixed points that the analysis finds SHALL be real at the parameter values: a root whose value has an imaginary
part above a relative tolerance of 1e-9 SHALL be dropped, and a real root written with complex numbers SHALL be kept.
Points given by the user MUST be analysed as given.

#### Scenario: Cusp outside the bistable region
- **WHEN** a user analyses `CuspFormSystem(beta1=0.5)` without `points`
- **THEN** one fixed point is returned, classified as a stable node

#### Scenario: Purely imaginary roots
- **WHEN** a user analyses `CuspFormSystem(beta1=0.0, beta2=-1.0)` without `points`
- **THEN** the one fixed point 0 is returned, classified as a stable node

#### Scenario: Three real roots in the irreducible case
- **WHEN** a user analyses `CuspFormSystem(beta1=0.1, beta2=1.0)` without `points`
- **THEN** three fixed points are returned, classified as a stable node, an unstable node, and a stable node

### Requirement: Fixed points include neighbour sums
The fixed-point analysis SHALL write every sum, mean, count, or normalized mean over the neighbours of a fixed graph
out for every member, so the Jacobian, the fixed points, and the eigenvalues include the coupling. A neighbour
reduction without an explicit symbolic form, or over neighbours that move, SHALL raise `AnalysisError` naming it, and
the analysis MUST NOT treat an unexpanded reduction as a constant.

#### Scenario: Tipping cascade near a fold
- **WHEN** a user analyses `TippingCascadeNetworkSystem` on the path of four elements with `c = [1.2, 0, 0, 0]` and
  `d = 0.17` at the point `x = [1.199, -0.633, -0.967, -0.997]`
- **THEN** the Jacobian is `diag(1 - 3 x_i^2) + d A`, symmetric, its largest eigenvalue is about -0.175, and the point
  is classified as a stable node

#### Scenario: Fixed points of a network without points
- **WHEN** a user analyses `TippingCascadeNetworkSystem` without `points`
- **THEN** fixed points are returned, each with a zero rate in every node's equation, and no `TypeError` is raised

#### Scenario: Neighbour maximum
- **WHEN** a user analyses a system whose rate law reads the maximum over the neighbours
- **THEN** `AnalysisError` is raised that names the maximum reduction

### Requirement: Points give group states by name
A point given to the fixed-point analysis SHALL accept a group state by its name with one value per member, as well
as one value per component name, and SHALL raise `AnalysisError` that names the state when the number of values is
not the number of members.

#### Scenario: Group state as a list
- **WHEN** a user gives the point `{'elements.x': [1.199, -0.633, -0.967, -0.997]}` for the four tipping elements
- **THEN** the result is that of the point with the keys `elements.x[0]` to `elements.x[3]`

#### Scenario: Wrong number of values
- **WHEN** a user gives three values of `elements.x` for four elements
- **THEN** `AnalysisError` is raised that names `elements.x` and its four members
