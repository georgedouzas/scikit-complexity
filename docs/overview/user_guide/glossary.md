# Glossary

The entries below define the mathematical and library terms of the user guide, in alphabetical order. Each entry ends
with a link to the page that uses it.

## Agent

An agent is a member of a group whose values an interaction changes by a law with an update, one member at a time.
Agents move, choose, trade, and die, which equations of averages cannot express.
[Agent-based systems](build_a_custom_system/agent_based_systems.md) builds them.

## Algebraic state

An algebraic state has no derivative of its own, because the equations of its system fix its value at every time. It
takes the `constraint` of a `StaticLaw`, such as $0 = g(x)$, or a linear program, never a rate. See
[StaticLaw](core_components/laws.md#staticlaw).

## Approximate Bayesian computation

Approximate Bayesian computation estimates a posterior without a likelihood. It draws params from the prior, runs
the system, and keeps the draws whose summaries lie close to the data. See
[Calibrate](calibrate.md#approximate-bayesian-computation).

## Attractor

An attractor is the set of states that the runs of a dissipative system settle on, such as a fixed point, a cycle, or
the strange set of a chaotic flow. Its dimension and its Lyapunov exponents describe it. See
[Analyse](analyse.md#invariants-of-dynamics).

## Backend

A backend turns the laws of a compiled problem into numeric functions. NumPy is the default, Numba compiles large
systems, and JAX writes functions that can be differentiated. See [Simulate](simulate.md#backends).

## Basin stability

Basin stability is the share of random initial states whose runs reach a given behaviour. It measures how stable the
behaviour is against large disturbances. See [Run experiments](run_experiments.md#basin-stability).

## Binding

A binding maps a variable of the data of a system to a system variable and a role of data, such as
`bindings={'temperature': ('forcing.F', 'drive')}`. A data variable without one binds to the system variable of its
name, with the role its kind and its times imply. See [Simulate](simulate.md#data-and-its-roles).

## Calibration

Calibration estimates the params of a system from data. A point fit returns one value per param, and a
posterior method returns samples of the posterior. See [Calibrate](calibrate.md).

## Chaos

A chaotic system is deterministic, yet two runs that start close together separate exponentially fast, so its long-term
path cannot be predicted. A positive Lyapunov exponent is its signature. See
[Analyse](analyse.md#chaos-and-long-term-behaviour).

## Co-simulation

Co-simulation runs the partitions of one system, each with its own solver, and exchanges their values at synchronisation
points. It joins components that no single solver runs, such as agents beside a differential equation. See
[Simulate](simulate.md#co-simulation).

## Compiler

The compiler reads the laws of a prepared system and builds one problem of a mathematical form, such as a system of
ordinary differential equations. A solver then advances that problem. See
[How the components fit](core_components/index.md#a-run).

## Component

A component is a building block of a system: an element, an interaction, a space, a neighbourhood, or a nested
system. Every component derives from `BaseComponent`, has a label, params, and capability tags, and has the method
`prepare`. See [How the components fit](core_components/index.md#the-components).

## Constant

A constant is a value that no law changes, such as the mass of a falling ball or the acceleration of gravity. An
element or an interaction holds it, and data can change it during a run. See [State](#state).

## Credible interval

A credible interval of level 90% holds the param with probability 0.9 under the posterior. A calibrated method
covers the true value at about that rate over many studies. See [Evaluate](evaluate.md#posterior-coverage).

## Data

Data are named variables over named dimensions, such as `time`, `member`, `sample`, and `step`, the model of xarray. A
dict of `name: (times, values)` or `name: value`, a pandas DataFrame indexed by time, an `xarray.Dataset`, and a
trajectory are all data. `prepare` takes the history of a run as data, and `simulate` takes the drivers of its
horizon. See [Simulate](simulate.md#data-and-its-roles).

## Deterministic

A deterministic system draws no random numbers, so one initial state gives one run. Its tag `randomness` is
`deterministic`, the opposite of `stochastic`. See [Run experiments](run_experiments.md#ensembles).

## Domain

The domain of a state is the set of values it may take, such as the real numbers, the integers, or the numbers from
zero up. A role names the domains it accepts, and a state of another domain does not fit it. See
[Check a system](check.md#tags).

## Dotted name

A dotted name joins the label of a component and the name of one of its values, such as `prey.x` or `predation.a`. A
trajectory, data, and an experiment name states and constants this way. See
[Simulate](simulate.md#the-trajectory).

## Element

An element is one of the entities a system is made of, such as a ball, a molecule, a person, or a firm. It holds
values, the properties that describe it. See [Elements](core_components/elements.md).

## Ensemble

An ensemble repeats the runs of a stochastic system with independent random streams. The spread of its outcomes shows
what chance alone can do. See [Run experiments](run_experiments.md#ensembles).

## Field realization

A field realization is a subclass of a core component that names it in the words of one field and fixes its arguments,
such as a compartment of an epidemic written as an `Element` with one value. The gallery writes its systems this way.
See [Systems](core_components/systems.md).

## Fixed point

A fixed point is a state where every rate is zero, so a run that starts there stays there. Its stability says whether
nearby states move toward it, away from it, or around it. See [Analyse](analyse.md#fixed-points-and-stability).

## Frame

A frame is one recorded instant of a run, with the time, the states, and the constants. The horizon of the run gives
the frame times, while the solver may take smaller steps between them. See [Simulate](simulate.md#the-trajectory).

## Gillespie algorithm

The Gillespie algorithm runs random events exactly in continuous time. It draws the time of the next event from the
total rate and picks the event in proportion to its rate. See [Simulate](simulate.md#random-runs).

## Group

A group holds many members of one element class, such as
`Element('walkers', states={'x': 0.0}, constants={'n_members': 1000})`, or one per site of a lattice or node of a network with `space=`. Laws may add and remove members as the run goes. See
[Element](core_components/elements.md#element).

## Horizon

The horizon of a run is its end time, with frames at the default spacing of its form, or the array of its frame
times, such as `np.arange(21.0)`. `simulate` takes it, and every system that is not static needs one. See
[Simulate](simulate.md#params-of-a-run).

## Identifiability

A param is identifiable when the data fix its value. Practical identifiability asks this of the data at hand, by
refitting noisy copies or by profiling the likelihood. See [Evaluate](evaluate.md#practical-identifiability).

## Interaction

An interaction acts on elements and changes their values through its laws, such as hunting that lowers the prey and
feeds the predators. Its laws name the values they act on by path, such as `system.get_value('hares.n')`, and it can
hold values of its own. See [Interactions](core_components/interactions.md).

## Invariant

An invariant is a quantity that must stay constant along a run, such as the energy of a frictionless oscillator. A run
given an invariant checks it at every frame and raises an error when it drifts beyond its tolerance. See
[Simulate](simulate.md#observables-and-invariants).

## Jacobian

The Jacobian of a system is the matrix of the derivatives of its rates with respect to its states. Its eigenvalues at
a fixed point decide the stability of that point. See [Analyse](analyse.md#fixed-points-and-stability).

## Jump

A jump is a random event that changes states by a fixed amount at a random time, such as one birth or one reaction.
Jump laws run under the Gillespie algorithm. See [Simulate](simulate.md#random-runs).

## Kind of data

A kind of data is what an analysis consumes, such as a series, a jump path, a field, agent snapshots, a network, or an
ensemble of runs. An analysis reads its kind from a trajectory or from measured arrays alike. See
[Analyse](analyse.md#kinds-of-data).

## Kind of element

The kind of an element says how many members it holds and where they sit, such as `element`, `group`, or
`site-group`. A role accepts some kinds and rejects the others. See
[Check a system](check.md#what-an-interaction-needs).

## Label

A label is the name of a component, unique among the components of its system. Roles bind elements by label, and dotted
names start with it. See [Check a system](check.md#two-components-with-one-label).

## Law

A law is a rule that values follow. A `DynamicLaw` says how values change over time, by a rate, a noise, an update,
jumps, or events, such as `DynamicLaw(target=x.diff(t, 2), rate=-g)` for a falling ball. A `StaticLaw` gives a
condition the values meet at every moment, either an equation or a quantity to minimise. Interactions hold laws, and
`prepare` turns them into equations. See [Laws](core_components/laws.md).

## Law kind

The law kind of an interaction is the kind of law it sets, such as `rate`, `update`, or `jump`. The law kinds of a
system decide its mathematical form and its default solver. See [Check a system](check.md#tags).

## Likelihood

The likelihood of params is the probability of the observed data under them. Calibration maximises it or samples
the posterior it implies. See [Calibrate](calibrate.md#the-losses).

## Loss

A loss scores how far a candidate set of params lies from the data, such as the sum of squared residuals. A
calibration method minimises it or reads it as a likelihood. See [Calibrate](calibrate.md#the-losses).

## Lyapunov exponent

A Lyapunov exponent is the average rate at which two nearby paths separate along one direction. A positive exponent
means chaos, a negative one contraction, and zero a direction along which paths neither separate nor approach. See
[Analyse](analyse.md#chaos-and-long-term-behaviour).

## Main public methods

The main public method of a component is `prepare`, which checks it against what it works on and returns the component
itself. A system has a second one, `simulate`, which returns a trajectory. See [How the components
fit](core_components/index.md#the-main-public-methods).

## Markov chain Monte Carlo

Markov chain Monte Carlo draws samples of a posterior with a random walk whose long-run distribution is the posterior.
The No-U-Turn Sampler follows the gradient of the likelihood to move faster. See
[Calibrate](calibrate.md#markov-chain-monte-carlo).

## Mass action

The law of mass action makes the rate of a reaction proportional to the product of the amounts of its reactants.
Epidemiology calls the same assumption homogeneous mixing. See
[ReactionNetworkSystem](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#reactionnetworksystem).

## Member

A member is one instance of the element class of a group, such as one cell of a lattice or one agent of a flock. Each
member holds its own copy of the values of the class. See [Element](core_components/elements.md#element).

## Neighbourhood

A neighbourhood says which members of a space count as neighbours of each member, such as the four nearest sites of a
lattice or every point within a radius. Interactions over neighbours read it. See
[Spaces and neighbourhoods](core_components/spaces.md).

## Nested system

A nested system is a system held inside another as one of its components. Its elements are reached by paths such as
`village/farmers`, and it becomes a partition when its laws fit one form. See [Simulate](simulate.md#co-simulation).

## Observable

An observable is a named value computed from the states at every frame, such as the total population. The trajectory
records it beside the states. See [Simulate](simulate.md#observables-and-invariants).

## Observer

An observer receives the frames of a run as they come. The recorder keeps them as a trajectory, and other observers
check invariants or stream the run to a viewer. See [Observe](observe.md).

## Ordinary differential equation

An ordinary differential equation gives the rate of change of each state as a function of the states and time. A
system of rate laws in continuous time compiles to one. See [Simulate](simulate.md#solver-and-backend).

## Orbit diagram

An orbit diagram shows the values a state visits after a transient, for every value of a param. One value means
a steady state, a few a periodic cycle, and many a cycle that does not repeat. See
[Run experiments](run_experiments.md#orbit-diagrams).

## Param

A param is an argument a system or a component was built with, as `get_params` returns it: the start value of a state,
a constant, or another argument, such as `solver`. Its nested name joins the label of the component and its own name
with two underscores, such as `predators__x`, and `set_params` changes it. In a system class, a new value of a param
builds the components again. See [Change it](change_it.md#params).

## Partition

A partition is a group of the components of a system that runs with its own solver during co-simulation. Each nested
system whose laws fit one form becomes one. See [Simulate](simulate.md#co-simulation).

## Phase space

A phase space pairs every position of a lattice with a value on one or more class axes, such as a velocity. A density
on it describes a population, such as the molecules of a gas, by how much of it sits in each cell. See
[PhaseSpace](core_components/spaces.md#phasespace).

## Posterior

The posterior is the distribution of the params given the data and the prior. A posterior method of calibration
returns samples of it. See [Calibrate](calibrate.md#approximate-bayesian-computation).

## Posterior predictive check

A posterior predictive check simulates data from posterior draws and asks whether they look like the observed data.
The share of observed points inside the simulated band measures it. See
[Evaluate](evaluate.md#posterior-predictive-checks).

## Prior

The prior is the distribution of the params before the data are seen. A bound `(low, high)` reads as a uniform
prior. See [Calibrate](calibrate.md#approximate-bayesian-computation).

## Propensity

The propensity of a random event is its rate, the expected number of firings per unit of time. Under mass action it is
the rate constant times the product of the reactant amounts. See [Simulate](simulate.md#random-runs).

## Recipe

A recipe is a component or a system written with the public classes of the library, such as a reaction network or a
stock and flow model. The gallery shares its recipes between scripts in the package
[`shared`](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md), which is
not installed with the library.

## Recurrence

A recurrence is a pair of times at which the states of a run lie close to each other. The share of recurrences that
form diagonal lines, the determinism, is close to 1 for a periodic series. See
[Analyse](analyse.md#series-of-a-run-and-of-the-records).

## Residual

A residual is the difference between a simulated value and an observed one at the same time. Losses and measures of
fit are built from residuals. See [Evaluate](evaluate.md#a-run-against-the-records).

## Role

A role is a constructor argument of an interaction class, such as `predator` or `prey`, that holds the label of an
element as a plain string. The laws read the element by the path that starts with it, such as `f'{self.prey}.n'`, so
the library finds the role from the paths, and `get_requirements()` names the kinds of element and the states each role
reads. See
[Check a system](check.md#what-an-interaction-needs).

## Role of data

The role of a data variable says what it does to a run. Start data set a state before the run, drive data set a
variable as the run goes, and compare data hold observations that calibration scores and the learning option pulls the
run toward. A constant drives by default, a state given at one time starts, and a state or an observable given over
time compares. See [Simulate](simulate.md#data-and-its-roles).

## Scenario

A scenario is a named variant of a system, such as an intervention, run under the same random draws as the baseline.
See [Run experiments](run_experiments.md#scenarios).

## Section

A section reduces a flow to a map by keeping its states at chosen moments. A Poincaré section keeps the moments when a
state crosses a value, and a stroboscopic section samples once per period of a periodic force. See
[Analyse](analyse.md#sections).

## Sensitivity analysis

Sensitivity analysis ranks the inputs of a model by their effect on an output, one at a time or by splitting the
variance of the output. See [Run experiments](run_experiments.md#sensitivity).

## Solver

A solver advances a compiled problem in time, such as the LSODA method for ordinary differential equations or the
Gillespie algorithm for jumps. The tags of a system choose the default solver. See
[Simulate](simulate.md#solver-and-backend).

## Space

A space places the members of a group and says who neighbours whom, such as a lattice, a network, or continuous space.
See [Spaces and neighbourhoods](core_components/spaces.md).

## State

A state is a value that some law changes as a system runs, such as the height of a falling ball. A value that no law
changes is a constant. The starting value of a state is the value its element holds, such as `10.0` in
`Element('ball', states={'x': 10.0})`. See [How the components fit](core_components/index.md#the-components).

## Steady state

A steady state is a state that a run reaches and keeps, so its rates are zero there. It is a fixed point that
attracts nearby runs. See [Run experiments](run_experiments.md#orbit-diagrams).

## Stiff

A stiff system mixes fast and slow time scales, so an explicit solver needs tiny steps to stay stable. Implicit methods
such as BDF take large steps instead. See [Simulate](simulate.md#solver-and-backend).

## Stochastic

A stochastic system draws random numbers, so one initial state gives many possible runs. A `random_state` makes one of
them reproducible. See [Simulate](simulate.md#random-runs).

## Stoichiometry

The stoichiometry of a reaction is the number of units of each species it consumes and produces. Its stoichiometric
vector is the change of every amount when the reaction fires once. See
[ReactionInteraction](https://github.com/georgedouzas/scikit-complexity/blob/main/docs/examples/shared/general/README.md#reactioninteraction).

## Surrogate

A surrogate is a system learned from data that runs, forecasts, and is analysed like a system written by hand. See
[Analyse](analyse.md#equations-learned-from-data).

## Sweep

A sweep runs a system once per row of a design of param values and collects the outputs in one table. See
[Run experiments](run_experiments.md#sweeps).

## System

A system composes elements, interactions, nested systems, and a space into one model, which `prepare` compiles and
`simulate` runs. A system class builds its components from its params. See [Systems](core_components/systems.md).

## System class

A system class is a subclass of `BaseSystem` that builds its components from its params and sets the defaults of its
other params, such as `solver`. The call to `simulate` gives the horizon. Every script of the gallery defines one. See
[BaseSystem](core_components/systems.md#basesystem).

## Tag

A tag records a capability of a component, such as the time its laws imply, its law kinds, the domains of its states, or
its randomness. The tags of a system join those of its components and choose its solver. See
[Check a system](check.md#tags).

## Time

The time of a system says whether it flows continuously, steps in discrete increments, or is solved once without time.
It follows from the kinds of the laws: rates flow, updates step, and objectives and constraints alone are static. See
[Check a system](check.md#what-an-interaction-needs).

## Trajectory

A trajectory holds the frames of a run, with the times, the states, and the constants of every frame. `simulate`
returns it. See [Simulate](simulate.md#the-trajectory).

## Variational inference

Variational inference fits a simple distribution, such as a multivariate normal, to the posterior instead of sampling
it. It is fast but can miss a skewed posterior. See [Calibrate](calibrate.md#variational-inference).

## Virtual population

A virtual population is a set of rows of params whose runs look like real observations, drawn from priors and kept
when their outputs lie in plausible ranges. See [Calibrate](calibrate.md#virtual-populations).
