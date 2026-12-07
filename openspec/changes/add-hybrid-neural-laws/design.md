# Design

## Context

- `add-learning-foundation` is a prerequisite. It adds `learned_function` and `learned_weights` in
  `components/laws/utils/_learned.py`, whose weights are array parameters of the interaction that states the law,
  observed runs as the data of systems, an `xarray.Dataset` or any type `as_dataset` reads with one run per `sample`,
  a group's values over `member`, and NaN for missing samples, the losses `'squares'`, `'log'`, and `'likelihood'`, the
  shared `_OptaxLoop` of `GradientDescentSolver`, and `identify(data, system=..., method='gradient',
  method_params=...)` with its frozen `IdentificationResult`, whose key `trained` of `method_params` names parameters as
  `get_params` names them. The Diffrax solver, tolerances,
  and adjoint are module constants that the solver, `identify`, and `calibrate(method='variational')` read.
- `system-data-and-run-query` makes data reach a run by roles: start sets a state before the run, drive sets a
  parameter as the run goes, or with one value when the variable has no `time`, and compare scores a state or an
  observable against the data.
- A group is one `Element` with `size=N`, whose per-member values are arrays with one entry per member. `get_params`
  lists every value of an element as `<element>__<name>`, so per-member covariates and effects are set and named like
  any parameter.
- `DosingInteraction` (`systems/biology/common/pharmacokinetics/_dosing.py`) doses a state by infusions, a rate law
  with `pulse_train`, so it already lowers to JAX. The NumPy path respects the breakpoints of pulses, but the Diffrax
  calls of the JAX path do not pass them to the step size controller, so a short infusion can be stepped over. A bolus
  that resets a state is an `EventLaw`, which has no JAX form.
- Pharmacokinetics lives in `systems/biology/physiology` (`_pharmacokinetics.py`), with shared components in
  `systems/biology/common/pharmacokinetics`. There is no `biology/pharmacology` subfield and none is created.

## Goals / Non-Goals

**Goals:**
- Shared and per-member parameters in one `identify` call, with the prior of the effects as a penalty.
- Differentiable dosing on JAX.
- Probes of hybrid laws, covariate maps, latent neural ODEs, and learned functions on lattices.

**Non-Goals:**
- A second law function for networks or a second fitting function. Both come from `add-learning-foundation`.
- Amortised encoders of variational autoencoders. The latent form of 2602.03215 is fitted here by maximum a posteriori
  effects per patient, which is the empirical Bayes estimate that NLME practice uses.
- Estimating the variances of the random effects. They are given as priors. Their estimation belongs with the Bayesian
  methods of `calibrate`.
- The PBPK surrogate of 2310.09167. The reference form of `oral_iv_pk_hybrid` is a reduced compartmental model, which
  the paper names as an option.
- Graph networks of chemical structure. Descriptors are given as numbers per compound.

## Decisions

### Placement

| Component | Placement step | Where | Domains that use it |
| --- | --- | --- | --- |
| Breakpoints of pulse inputs and drive data on JAX | 2, solver support | `core/engine/solvers/_gradient_descent.py` and the shared Diffrax constants | pharmacology (doses), ecology (stocking), engineering (pulsed inputs), epidemiology (vaccination campaigns) |
| The key `individual` of `method='gradient'` and the field `effects` of `IdentificationResult` | 2, a setting of a method of an experiment over any system | `core/experiments/_identify.py` | pharmacology (patients), ecology (sites), epidemiology (regions), psychology and economics (subjects and firms) |
| `TacrolimusPopulationPKSystem` | 3, one system | `biology/physiology/_tacrolimus.py` | biology |
| `OralIVPKHybridSystem` | 3, one system | `biology/physiology/_oral_iv_pharmacokinetics.py` | biology |
| `GrowingNeuralCellularAutomatonSystem` | 3, one system | `computer_science/automata/_neural_cellular_automaton.py` | computer science |

### Doses on JAX

- Doses are infusions of the existing `DosingInteraction`, rate laws that JAX already lowers. The schedule of every
  patient, its dose times and amounts, is drive data of the dose parameter of the interaction over `member` and
  `time`, held since its last time, so dosing needs no option of its own. Bolus resets by an
  `EventLaw` stay on the NumPy path, since a reset has no JAX form and a short infusion approximates a bolus
  as closely as needed.
- The breakpoints of `pulse` and `pulse_train` inputs, which the compiled problem already collects for the SciPy
  integrators, and the times of drive data, are passed as `jump_ts` to `diffrax.PIDController` through the shared Diffrax constants, so
  `GradientDescentSolver`, `identify`, and `calibrate` never step across the start or the end of an infusion.

### Mixed effects in identify

- The key `individual` of the `method_params` of `identify(method='gradient')` is a dict from per-member values of a
  group element, named as `get_params` names them, such as `patients__eta_CL`, to the standard deviation of their
  Gaussian prior. They need no declaration, since every value of an element is a parameter and `individual` makes them
  trained. `identify` checks the key with its other settings, with an error that names `identify`, `method_params`,
  `individual`, and the parameter. The loss of the shared loop adds `sum(eta^2) / (2 sigma^2)` divided by the number of
  samples, so its minimum is the maximum a posteriori estimate. A group compiles once for any size, so all members
  solve in one call. A second function or a mixed-effects method was rejected: the fit is the gradient fit with a
  penalty, so it is one more setting of the one method.
- **Data of a population.** The observed concentrations are compare data of the observable `Cc` over `member` and
  `time`, NaN where a patient has no sample. The doses are drive data of the dose of `DosingInteraction` over `member`
  and `time`. The covariates are data over `member` without `time`, which drive the per-member covariate parameters
  with one value each. One run is one occasion, and several occasions are runs along `sample`.
- `IdentificationResult` gains `effects`, a dict from each individual parameter to one value per member, and
  `estimates` keeps only the shared values.
- `validation` keeps the meaning it has for every method of `identify`: the last share of the times of every run is
  held out, so the error of the later samples of every patient is reported. Members held out are new members, fitted
  as below.
- Prediction for new patients is `identify` with `'trained': ()` and `individual` in `method_params`, on the identified
  system with its group set to the new patients through `set_params`, which keeps the shared values and needs no
  method on the result.
- A covariate map is a `learned_function` of per-member covariates inside a law, so it needs no option. Its weights
  are shared parameters named in `trained`.

### Systems

- **Placement.** Both pharmacokinetic systems go in `systems/biology/physiology`, where pharmacokinetics lives, each in
  its own module. Both dose through `DosingInteraction` of `biology/common/pharmacokinetics`. Components that both
  share, such as a first-order transfer chain of compartments, go to `biology/common/pharmacokinetics` beside it, and
  components that only one uses stay in its module.
- **`tacrolimus_population_pk`.** One `BaseSystem` with `form='linear'`, `'saturable'`, or `'latent'`, `n_patients`,
  `hematocrit`, and `random_state`, whose `_prepare` sets `system_`. The element `patients`, of size `n_patients`, holds
  the amounts `A1` to `A4`, `Ac`, and `Ap`, which the laws make states, and the per-member covariates `CYP` and `ST`
  and effects `eta_Ktr`, `eta_CL`, `eta_Vc`, `eta_Q`, and `eta_Vp`, drawn in `_prepare` from `random_state` with the
  values of the supplementary tables of 2602.03215. The rate constants are parameters of the transfer and elimination
  interactions, which read the effects of every member. Doses are a `DosingInteraction` into `A1`
  every 12 hours, an infusion of 0.1 hours with a per-member dose. The observable is `Cc = 1000 Ac / Vc`. The latent
  form holds a depot that receives the doses, latent states whose rate is a `learned_function` of the latent states,
  the depot, the covariates, and per-member effects, and a linear readout as `Cc`. Primitives: `rates`, `time-inputs`,
  `groups`, `draws`, `observables`, and `learned-functions` for the latent form.
- **`oral_iv_pk_hybrid`.** One `BaseSystem` with `form='reference'` or `'learned'`, `n_compounds`, and
  `random_state`. The element `compounds`, of size `n_compounds`, has per-member descriptors and two arms, intravenous (central and peripheral)
  and oral (gut, liver, central, and peripheral). The absorption rate, the absorbed fraction, and the hepatic and renal
  clearances follow from the descriptors through a fixed smooth map in the reference form and through one
  `learned_function` in the learned form, whose weights are a parameter of the interaction that states the rates and
  whose last layer at zero gives the typical rates. Areas under the curves are
  states with the concentration as rate, and the observable `F` is their dose-scaled ratio. Primitives: `rates`,
  `time-inputs`, `groups`, `observables`, and `learned-functions`.
- **`growing_neural_cellular_automaton`.** Added from the survey of complex adaptive systems, since the neural
  cellular automata that Hartl, Levin, and Pio-Lopez (2025, arXiv 2509.11131) review need exactly `learned_function`
  on the sites of a lattice. One `BaseSystem` with `n_channels=16`, `hidden=128`, `size`, `fire_rate=0.5`, `target`, and
  `random_state`. One element placed on a `LatticeSpace` with `space=`, one member per site, holds the channels, of
  which the first four are colour and alpha. One interaction states an `UpdateLaw` that perceives every channel through `convolve` with the identity and the two Sobel kernels, feeds the
  perception to one `learned_function` of two layers whose last layer starts at zero, multiplies the change by a
  `bernoulli` draw of each cell with probability `fire_rate`, and keeps a cell alive when the largest alpha in its 3 by
  3 neighbourhood, a `maximum` reduction, exceeds 0.1 before and after the step. Training is the growing experiment of
  Mordvintsev et al.: from one seed cell, a fixed number of steps, and the squared error of the colour and alpha
  channels against the target at the last step, by `identify(data, system=..., method='gradient',
  method_params={'trained': ['update__weights'], ...})` on the unrolled run, whose data start the seed cell and compare
  the colour and alpha channels with the target at the last step, one observed run. The sample-pool and damage experiments are left out. The default target
  is a synthetic ring of colours drawn by the system and labelled as such. Primitives: `lattices`,
  `nonlocal-operators`, `updates`, `draws`, `reductions`, `learning`, and `learned-functions`.
- The inventory primitive is `learned-functions` of `add-learning-foundation`. This change adds no primitive.

## Risks / Trade-offs

- [Fits of 200 patients over many epochs are slow in tests] → Tests use smaller groups and fewer epochs with relaxed
  thresholds, and the full scenarios run in the gallery examples, which the docs build caches.
- [Maximum a posteriori effects ignore their uncertainty] → The result documents it, and the Bayesian methods of
  `calibrate` give posteriors when needed.

## Open Questions

- `identify(method='gradient')` of `add-learning-foundation` refuses random draws in update laws, while the fire mask
  of the neural cellular automaton is a `bernoulli` draw in its update law. Either the gradient method accepts draws
  that do not depend on the trained parameters, sampled once per epoch from `random_state`, or the mask becomes a
  deterministic function of a seeded noise parameter driven by data. To be decided before task 5.3.

- Resizing the group of an identified system to new patients through `set_params` draws new effects from
  `random_state`, which `'trained': ()` then refits. Whether the fit should start the new effects at zero instead is to
  be decided with task 3.3.

- Should a general latent ODE element move to `systems/general` once a second field needs one? Today only the latent
  form of tacrolimus uses it.
