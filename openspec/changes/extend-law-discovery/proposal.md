# Proposal

## Why

`identify(data, method='sindy')` and `identify(data, method='dmd')` of `skcomplex.core.experiments` learn a runnable
system from trajectories, but only in their plainest form. SINDy differentiates noisy series by finite differences and
fits one library with one regression, so it fails on the noisy and stochastic data of 2607.15077 and 2605.30432. Mode
decomposition gives modes and eigenvalues but no Koopman eigenfunctions, no check of which of them are real, and no
way to choose a dictionary from the data (2306.12962). No function learns the interaction law of a group from particle
trajectories, although the core runs such groups and 2611.08314 shows that a body-ordered, equivariant expansion
recovers the law, body order by body order, from few runs.

The archived refactor `simplify-user-specs` folded the former analyses of sparse identification and mode decomposition
into the experiment `identify(data, *, method, method_params, variables, scoring, validation, ...)`, and
`add-learning-foundation` makes it return a frozen `IdentificationResult` for every method. This change is rebased on
both: every new option is a setting of `method_params` of its method, and every new output is a value of `fitted` of
the `IdentificationResult`.

## What Changes

- `identify(method='sindy')` gains settings in `method_params`, all on PySINDy:
  - `weak`, with `subdomains` and `test_degree`, a weak form, which integrates the library against test functions
    instead of differentiating the series
  - `ensemble`, with `drop_terms`, which bags samples or library terms and returns the inclusion probability of every
    term, seeded by the `random_state` of `identify`
  - `parameters`, with `parameter_degree`, a parametric library whose coefficients depend on named conditions that
    differ between the observed runs
  - `inputs`, the variables that are control inputs, as `'dmd'` takes them today, which enter the library and become
    values of the system bounded by the range of the observed inputs, which drive data of `simulate` set
  - experiment results of `ensemble` and `sweep` as data, read as observed runs through `observe` of
    `add-learning-foundation`, one run per design point or per replicate
- `identify(method='sindy')` gains the setting `learned` and reads the `system` that `add-learning-foundation` lets
  `identify` take: it evaluates the trained learned functions of that system at the states of the data and fits a
  sparse library to their outputs, so the missing term of a universal differential equation is recovered as an
  equation and the result's system, prepared again, runs the symbolic law in its place. This is the second step of the
  workflow of Rackauckas et al. (2001.04385), after `identify(method='gradient')` of `add-learning-foundation` trains
  the network.
- `embedding` gains the kinds `'tica'` and `'vamp'`, with `lag` and `dimension` in `kind_params`, the slow coordinates
  of time-lagged independent component analysis and of the variational approach to Markov processes, with their
  implied timescales, on deeptime.
- `identify(method='dmd')` gains Koopman eigenfunctions, their error on held-out pairs, and a readout of the original
  variables from the observables, so the lifted system records them as observables. It gains the setting `delays` for
  time-delay observables, and its setting `dictionary` takes a list of candidates, of which it keeps the one of
  smallest error on the held-out samples, with scikit-learn transformers.
- New method `'cluster_expansion'` of `identify` learns one shared acceleration law of the members of a group from
  particle trajectories. The law is permutation invariant and rotation equivariant, split by body order, and fitted by
  Bayesian ridge regression with scikit-learn. Its `IdentificationResult` holds the contribution of every body order in
  `fitted` and a `System` of the group whose interactions state the learned law as rate laws, ready to `prepare` and
  `simulate`. Making a system from data stays one function, as for every other surrogate method.
- New system `OnlineOfflineActivityNetworkSystem` in `social/spreading`, a stochastic process of online engagement and
  offline participation on a network with its mean-field limit, the probe of the multi-run weak form.
- **BREAKING:** the `features` of `identify(method='sindy')` name the terms of the chosen library, which may not be
  monomials, and `fitted` of `'sindy'` gains `inclusion`, `parameters`, and `inputs`. `fitted` of `'dmd'` gains
  `eigenfunctions`, `eigenfunction_errors`, `valid`, `readout`, and `dictionary_errors`.
- No overlap with `add-conditional-transfer-and-discrete-sindy`, which adds the setting `discrete` of `'sindy'` for
  maps. This change adds no discrete fit and leaves the requirement "Surrogates are systems" to that change. The weak
  form, ensembles, parametric libraries, and inputs are fitted in continuous time, and combining them with
  `discrete=True` is left to a later change once both exist.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `data-driven-dynamics`: weak, ensemble, parametric, control, multi-run, and learned-term settings of
  `identify(method='sindy')`, slow coordinates by TICA and VAMP, Koopman eigenfunctions, delays, and dictionary choice
  of `identify(method='dmd')`, and many-body interaction laws by the method `'cluster_expansion'`, all as added
  requirements.
- `model-library`: the system `OnlineOfflineActivityNetworkSystem`.

## Impact

- Code: `src/skcomplex/core/experiments/_identify.py` (`METHOD_PARAMS`, `_identify_sparse`, `_identify_modes`, and
  the private helpers they share), `src/skcomplex/core/analysis/_embedding.py`, a new
  `src/skcomplex/core/experiments/_cluster_expansion.py`, and a new module in `src/skcomplex/systems/social/spreading/`.
- Dependencies: `deeptime>=0.5.0` (0.5.0, released 2026-11-07, LGPL-3.0, wheels for Python 3.10 to 3.14) becomes a
  runtime dependency for TICA and VAMP. PySINDy, PyDMD, and scikit-learn are already runtime dependencies.
- Lands after `system-data-and-run-query`, which makes `identify` read the data of systems with their `time`
  coordinate instead of `dt`, and turns schedules into drive data.
- Depends on `add-learning-foundation`: observed runs are data along `sample` whose conditions are the parameters of
  the parametric library and whose drive variables are the control inputs, `observe` turns experiment results into
  runs, `identify` takes the keyword `system` and returns `IdentificationResult`, and `learned_function` and
  `identify(method='gradient')` train the networks whose terms the learned-term setting recovers. The names used here
  are those of that change.
- Lands after or beside `add-conditional-transfer-and-discrete-sindy`. Both edit `METHOD_PARAMS['sindy']` and
  `_identify_sparse`, so the second to land rebases its edits on the first.
- Builds on `add-many-body-neighbour-roles`, which is archived and implemented: the system of a `'cluster_expansion'`
  above body order 2 states its k-body terms with the reduction
  `hyperedges(..., size=k, neighborhood=Neighborhood('radius', {'radius': r}))`, and its probes
  `ManyBodyAlignmentSwarmSystem` and `BirdSwarmSystem` exist in `biology/collective_behaviour`.
- Docs: the Equations learned from data section of the user guide, gallery examples, and the inventory.
