## Context

`network_measures(source, *, kind='summary', kind_params=None, random_state=None)` in
`src/skcomplex/core/analysis/_networks.py` dispatches on `kind` over `KINDS`, which lists the settings of every kind
with their defaults. The kind `'communities'` takes its algorithm as the setting `method`, checked against `METHODS`.
`_communities` wraps NetworkX.

The constitution has no spec: a variant is a string option of its owner with its settings in `<option>_params`, a
quantity family is one function with `kind` and `kind_params`, and a value returned to users is a frozen `*Result`.
Every new option here follows that rule.

`emergence(source, *, kind='causal', kind_params=None, variables=None)` in `src/skcomplex/core/analysis/_emergence.py`
computes the gain of `'causal'` in `_causal` from a square matrix that `_square` normalises by row, with
`_effective_information` and `_coarse_matrix`. A partition is given or found by the setting `method`, `'greedy'` or
`'exhaustive'`. `scaling(kind='allometric')` in `_scaling.py` already runs `scipy.stats.bootstrap` with the settings
`n_resamples` and `confidence_level` of `kind_params` and the keyword `random_state`, and stores the interval as
`interval`.

Agent systems with a shared pool exist, such as `PolymerAssemblyPoolSystem` in `systems/biology/evolution/_assembly.py`,
a ready-made system whose `_prepare` sets `system_`, a `System` of one element whose members a rule adds and removes,
and one interaction that draws from it every step. The engine enlarges the arrays of a group as members are added, so
a pool needs no capacity.

`partial_information` in `_partial_information.py` decomposes the information that sources hold about a target with
dit, with the minimum and the minimum mutual information redundancies. `surrogate_test` in `_surrogates.py` shuffles
every variable independently and compares a scalar field of an analysis on the data and on the surrogates.

`information` in `_information.py` estimates transfer entropy with plugin and nearest neighbour estimators, and
`embedding` gives delay embeddings. `network_measures` reads NetworkX graphs and adjacency arrays.

## Goals / Non-Goals

**Goals:**
- A causal network of time series by the standard methods, PCMCI, convergent cross mapping, Granger tests, and transfer
  entropy, as one analysis whose graph the network measures read.
- Core-periphery detection with the same frame handling as the other kinds of `network_measures`.
- A bootstrap of the gain that reuses SciPy and the settings names `scaling` already uses.
- Causal Emergence 2.0 over a path of scales, with the emergent complexity of 2503.13395.
- The group measures of emergent coordination of 2510.05174 and the null models it tests them against.

**Non-Goals:**
- Continuous coreness models (Rombach et al.) and multi-core models (Kojaku and Masuda). One discrete model and the
  k-core cover the papers in hand.
- Significance of the core against null graphs. `motifs` already holds null ensembles, and a later change can reuse
  them.
- Re-searching the partition on every resample. The bootstrap measures the uncertainty of the gain of one partition.
- Bootstraps of `'criteria'` and `'closure'`.
- The singular-value heuristics of Causal Emergence 2.0 (its SI S3) and higher-order macrostates, which are not
  partitions.
- Synergy of orders above two in `'synergy-capacity'`. The paper computes order two, and the coalition gain covers
  order three.
- PCMCI+ with contemporaneous links, latent confounders (LPCMCI), and causal effect estimation. They are methods of
  tigramite that can join `causal_network` later.

## Decisions

- **Borgatti and Everett, discrete, in the core.** The model finds the core set `C` that maximises the Pearson
  correlation between the upper triangle of the weighted adjacency and the ideal pattern `delta_ij = 1` when `i` or
  `j` is in `C`. The search starts from the nodes ranked by strength, takes the best prefix of that ranking, then
  swaps single nodes while the correlation grows, with ties broken by a seeded generator. The coreness of a node is its
  position in the final ranking scaled to `[0, 1]`. The k-core method takes the nodes of the largest `core_number` of
  NetworkX as the core and that number as the coreness. Both report the same correlation as `quality`, so the two
  methods compare.
- **Result fields.** `NetworkMeasuresResult` gains `core` (a boolean array per frame in node order), `coreness` (per
    frame), and `quality` (an array over frames). The kind reads the setting `method` of `kind_params`,
  `'borgatti-everett'` by default or `'k-core'`, and the keyword `random_state`. `KINDS` lists
  `'core-periphery': {'method': 'borgatti-everett'}`, and an unknown method raises `AnalysisError` that lists the
  methods of the kind, as the setting `method` of `'communities'` does. No default of an existing kind changes.
- **Bootstrap by SciPy.** The counts matrix is expanded into paired arrays of source and target states, one row per
  observed transition. `scipy.stats.bootstrap` resamples the pairs with `paired=True`, `method='percentile'`, and the
  statistic rebuilds the counts with `np.add.at` and returns the gain of the fixed partition. The p-value is the
    fraction of `bootstrap_distribution` at or below zero. A matrix whose entries are not whole numbers raises
  `AnalysisError`, since probabilities carry no sample size. `EmergenceResult` gains `gains`, `interval`, and
  `p_value`. `KINDS['causal']` gains `n_resamples` (0, the default, for none) and `confidence_level` (0.95), and
  `emergence` gains the keyword `random_state`, as `scaling` and `network_measures` take it.
- **Surviving by serving as an agent system.** `SurvivingByServingSystem(BaseSystem)` lives in a new module
  `systems/biology/evolution/_serving.py`, and its `_prepare` sets `system_`. The pool is an `Element` of unit vectors
  in five dimensions whose members rules add and remove, with the generating agent, `Annotated[int, Member('agents')]`,
  and the raw type of every vector as values. The agents are an `Element` with `n_members=` members, whose values are
  the requirement vectors, the coefficients `a` and `b`, the modification vector `R`, the credit, the uncredited count,
  and one row of cumulative transfer counts to every other agent, the network the paper reads. The four phases of an
  episode run in the order of the paper, source, ageing, transformation, evaluation, inside one rule of the whole
  system, `UpdateLaw(s, episode)`, that one interaction states, since each phase reads what the one before left. The
  rule draws from `system.rng`. Defaults follow Table 1 of the paper: `T_ada = 30`, `n = 4`, `sigma_ada = 0.05`, two raw
  types, two evaluators, five dimensions, and the threshold 0.48 of its first run.
- **Libraries surveyed.** `cpnet` 0.0.21 (2022-07-11) implements Borgatti and Everett and several other models but is
  past the 24-month limit of the constitution. NetworkX 3.7 (2026-09-21) has `core_number` and `rich_club_coefficient`
  but no Borgatti and Everett model. `graph-tool` is not on PyPI. So the discrete model is a short private function
  over NumPy, and the k-core comes from NetworkX. SciPy 1.18.1 (2026-08-21) gives the bootstrap.

- **Causal network.** `causal_network(source, *, method='pcmci', method_params=None, variables=None, max_lag=5,
  level=0.05, random_state=None)` in `core/analysis/_causal_network.py` reads trajectories, arrays, or the observed
  runs of `add-learning-foundation`, data along `sample`. The settings that only one method reads are in
  `method_params`, listed with their defaults in `METHOD_PARAMS`: `'pcmci'` takes `test`, `'ccm'` takes `embedding`
  and `libraries`, and `'granger'` and `'transfer'` take none beyond the keywords. A setting the method does not take
  raises `AnalysisError` naming the method and the setting. It returns a frozen `CausalNetworkResult` with `labels`,
  `strengths` and `p_values` of shape `(variables, variables, max_lag + 1)`, `links`, the significant links as
  `(source, target, lag)` tuples, and `graph`, a NetworkX `DiGraph` with the strongest significant lag and its strength
  on every edge, which `network_measures` reads. It declares `AnalysisTags(DataKind.SERIES)`.
    - `'pcmci'` runs `tigramite.pcmci.PCMCI.run_pcmci` with the conditional independence test of the setting `test`,
      `'parcorr'` for linear links (`ParCorr`) or `'cmi'` for nonlinear ones (`CMIknn`), at `max_lag` and
      `pc_alpha=None`, and keeps the links whose p-value is below `level`, the method of Runge et al. (1702.07007).
    - `'ccm'` runs `pyEDM.CCM` for every ordered pair with the embedding dimension of the setting `embedding` (chosen by
      `embedding` of the core with false nearest neighbours when `None`) and the library sizes of the setting
      `libraries`, and reports as strength the cross-map skill at the largest library and as p-value the share of seeded
      surrogates of `surrogate_test` (method `'shift'`) whose skill reaches it, after Sugihara et al. (2012) and
      Datseris and Parlitz (7.3.1). The skill at every library size is kept in `skills`, so convergence is visible. CCM
      gives no lag, so `lag` is 0.
  - `'granger'` fits a vector autoregression of order `max_lag` with `statsmodels.tsa.api.VAR` and tests every pair by
    `test_causality` with the other variables conditioned on, reporting the F statistic as strength.
  - `'transfer'` estimates the transfer entropy of every ordered pair with the estimators of `information` at every lag
    up to `max_lag` and tests it against `'shift'` surrogates.
  - Runs of observed data are pooled without joining two runs, as the group measures pool them.
- **Libraries and licences.** Checked on PyPI on 2026-11-10. tigramite 5.2.10.1 (2026-01-14) needs numpy, scipy, and
  six, ships a pure Python wheel, and is the reference implementation of PCMCI by its authors. Its licence is
  GPL-3.0, while this library is MIT. Decided on 2026-11-10: the user accepted the GPL-3.0 licence and tigramite is a
  runtime dependency, since the core imports it and licence does not decide placement. Users who redistribute the
  library with tigramite installed take on the terms of the GPL for the combined work, which the installation page
  states. pyEDM 2.5.7 (2026-08-29) needs numpy, scipy, scikit-learn, pandas, and matplotlib, ships a pure Python
  wheel, and is the implementation of empirical dynamic modelling by Sugihara's group. Its licence permits copying,
  modification, and distribution for educational, research, and non-profit purposes only, and asks commercial users to
  contact the University of California, San Diego. statsmodels 0.15.0 (2026-08-27) is BSD-3-Clause.
- **Placement of the causal network.** Step 2: an analysis of the core that reads series by their tags. Its users are
  climate (teleconnections, the application of 1702.07007), ecology (sardine and anchovy, the case of CCM), neuroscience
  (effective connectivity), economics (lead and lag), and epidemiology (drivers of incidence).
- **Placement of the new kinds.** `'scales'`, `'synergy-capacity'`, `'coalition'`, and the surrogate methods are kinds
  and settings of analyses of the core that read trajectories and matrices by their tags, step 2 of the placement
  rule. They are cross-domain: Markov models of neural, genetic, and ecological dynamics and cellular automata for
  `'scales'`, and groups of agents, neurons, firms, and animals for the synergy, coalition, and null models.
- **Causal Emergence 2.0 as a kind of `emergence`.** `kind='scales'` reads a transition matrix and the settings
  `path`, `primitives`, `weighting`, `method`, and `horizon` of `kind_params`, where `method` chooses the search as it
  does for `'causal'`. `path` is a sequence of partitions from the micro scale,
  each a coarsening of the one before, or `None` to search. The causal primitives at a scale are computed with a
  uniform distribution of causes, as the paper does. `primitives='determinism-specificity'` (the default) gives
  `CP = determinism + specificity - 1`, the effectiveness of CE 1.0, and `'sufficiency-necessity'` gives
  `CP = sufficiency + necessity - 1`, with `suff(e, c) = P(e | c)` and `nec(e, c) = 1 - P(e | C, not c)` averaged over
  transitions weighted by `P(e | c)`.
- **Consistency.** A partition is consistent when random walkers dropped on every micro state and coarse-grained
  follow the macro chain for `horizon` steps (5 by default), measured as the summed Kullback-Leibler divergence, which
  must be zero up to 1e-12. Inconsistent partitions are skipped by the search and rejected in a given path with
  `AnalysisError` naming the step.
- **Search of the path.** The endpoint is the consistent partition of largest CP, and among ties the one with most
  blocks. Up to 10 states the search is exhaustive over partitions. Above, it merges greedily the pair of blocks whose
  merge keeps consistency and gives the largest CP, which `_greedy` already does for effective information. The path
  is the longest chain of consistent coarsenings from the micro scale to the endpoint that the search found.
- **Results.** `EmergenceResult` gains `scale_values` (CP per scale), `contributions` (the micro CP followed by the
  gains `dCP_i` of every step), `path`, and `complexity`, the entropy `-sum p_i log2 p_i` of the positive gains of the
  macro steps normalised to sum to one. The total causal emergence is the existing `gain`, the CP of the endpoint minus
  that of the micro scale.
- **Group synergy and coalitions.** `kind='synergy-capacity'` reads the series of `N` agents from a trajectory or from
  the observed runs of `add-learning-foundation`, data along `sample`, pooling the transitions of all runs without
  joining two runs, as the paper pools its games, discretised by the existing estimators, and for every pair computes
  the synergy of `{X_i(t), X_j(t)}` about `(X_i(t + lag), X_j(t + lag))` with `partial_information`, and returns the
  median over pairs as `value` and the matrix of pairs. `kind='coalition'` reads the agents and a macro signal given by
  the setting `partition` as in `'criteria'`, computes `I3` for every triplet and `G3 = I3 - max` of its pairs, and
  returns the median of `G3` and of `I3`. Both read the setting `redundancy`, `'mmi'` by default as the paper's
  robustness check, or `'imin'`.
- **Surrogate methods.** `surrogate_test` takes `method`, `'shuffle'` by default so existing calls keep their result,
  and `method_params`, the settings of the method. `'shift'` rolls every variable by an independent uniform lag, which
  keeps its autocorrelation and breaks alignment. `'swap'` permutes the variables at every time independently, which
  keeps the values of each time and breaks the identities of the agents. `'block'` shuffles blocks of `length` samples
  of every variable, the one setting of `method_params`, 10 by default. These are the column-shift, row-shuffle, and
  block-shuffle nulls of 2510.05174. With observed runs, every null is drawn within each run, so no surrogate mixes two
  runs.

## Risks / Trade-offs

- [PCMCI with `CMIknn` is slow for many variables and long series] → `'parcorr'` is the default, the docstring gives
  the cost, and the nonlinear test is a slow test.
- [CCM reports spurious links between strongly synchronised series, Datseris and Parlitz 9.3.2] → The docstring says
  so, and the surrogate p-value guards against links of autocorrelation alone.

- [The swap search finds a local optimum] → It starts from the strength ranking, which is optimal for many graphs,
  and the planted-core test checks it. The docstring states that the search is local.
- [Memory of expanded transitions] → One pair per transition. Counts in the millions use a few tens of megabytes. The
  guide states this.

- [Exhaustive search over partitions grows as the Bell numbers] → The exhaustive search stops at 10 states, 115975
  partitions, as `'causal'` does, and the greedy search runs above.
- [Plug-in synergy of many pairs is biased] → The surrogate tests give the null for the same estimator, which is how the
  paper uses the measure.

## Migration Plan

None. No default of an existing kind or function changes.

## Decisions on licences

- pyEDM is licensed for educational, research, and non-profit use only. The user accepted it as a runtime dependency
  on 2026-11-10, as with the GPL-3.0 of tigramite. The release notes and the installation page state both licences.
