# Design

## Context

`information` in `src/skcomplex/core/analysis/_information.py` lists its kinds in `KINDS`, and the pairwise kinds in
`PAIRWISE`. `_compute_pair(kind, first, second, params, base, same=...)` sees only the two columns of a pair, and
`_transfer_entropy` computes the plug-in form from four joint entropies of `_joint_entropy`, or the nearest-neighbour
form through `_knn_transfer`, which calls `ennemi.estimate_mi(target, source, cond=past, k=k)` and already passes a
matrix of conditioning columns.

`identify` in `src/skcomplex/core/experiments/_identify.py` checks `method_params` against `METHOD_PARAMS`, whose
`'sindy'` entry is `{'degree': 2, 'threshold': 0.1, 'alpha': 0.05}`. `_identify_sparse` fits `pysindy.SINDy` with
`STLSQ` and `PolynomialLibrary`, scores the rates estimated by its differentiation method, and builds the system with
`_build_system` and the rate laws of `_get_sparse_laws`. `_identify_reservoir` already returns a system of one
`UpdateLaw`, whose time is discrete. PySINDy 2.1.0 is installed and has `DiscreteSINDy(optimizer, feature_library)`,
whose `fit(x, t)` fits `x_{t+1}` from `x_t` and whose `predict` gives the next samples. See proposal.md for the
motivation.

## Goals / Non-Goals

**Goals:**
- Conditional transfer entropy as the setting `conditions` of `'transfer'`, with its estimators.
- A discrete-time fit of sparse identification that gives a runnable map.

**Non-Goals:**
- Conditional local transfer entropy in `local_information`, and conditional mutual information as a kind of its own.
- A greedy search of the conditioning set, such as the PCMCI of Runge et al. The user names the conditions.
- The options of `extend-law-discovery`, the weak form, ensembles, parametric libraries, and control inputs, with
  `discrete=True`. That change can combine them once both exist.

## Decisions

- **Decided (user, 2026-12-07): a setting of `'transfer'`, not a new kind.** The constitution makes one quantity
  family one function with a `kind` and `kind_params`, and conditional transfer entropy is transfer entropy with more
  conditioning columns, so it is the setting `conditions` of `kind='transfer'`, not a kind `'conditional-transfer'`:
  `information(x, kind='transfer', kind_params={'conditions': ['z']})`. `KINDS['transfer']` gains
  `'conditions': None`, so its defaults become `{'history': 1, 'lag': 1, 'method': 'plugin', 'n_neighbors': 3,
  'conditions': None}`. An absent or `None` `conditions` is the plain transfer entropy, so the results and tests of
  `'transfer'` do not change. To condition on every other series, the direct transfer entropy, a user lists their
  labels; no value of `conditions` stands for "every other series", which would be a value that switches a variant.
  The change keeps its folder name, since the name of a change is not part of the API.
- **The pair sees all columns.** `_compute_pair` gains the matrix of all columns and the labels, so it can stack the
  past `history` values of the conditions beside the past of the target. The plug-in form becomes
  `_transfer_entropy(..., conditions=...)` with the condition histories joined to `past` in the same four entropies,
  so plain transfer entropy is the case of no conditions and stays one function. The nearest-neighbour form stacks the
  same columns into `cond` of `ennemi.estimate_mi`.
- **Conditions by label.** `conditions` names labels of the series, as `variables` does, and a column index is not
  accepted, so a trajectory and an array read alike. An unknown label raises `AnalysisError` naming `conditions` and the
  labels, and an empty list is the plain transfer entropy. Entries whose source or target is a named condition are NaN,
  as the diagonal is.
- **`discrete` as a setting of `'sindy'`.** The method is the same sparse regression on the same library, and only
  the left-hand side changes, so `METHOD_PARAMS['sindy']` gains `'discrete': False` rather than a new method. With
  `discrete=True`, `_identify_sparse` fits `pysindy.DiscreteSINDy` with the same `STLSQ` and `PolynomialLibrary`, scores
  `predict` against the next held-out samples, and builds one `UpdateLaw` per state from the same monomials, through a
  helper shared with `_get_sparse_laws` that only swaps the law class. The system starts at the first sample of the
  first run, as the continuous fit does.
- **Threshold note.** The docstring of `identify` says once that `threshold` drops every coefficient below it in
  absolute value, so the default 0.1 drops the damping terms of 0.1 of the examples of Brunton et al. (2016), and that
  a smaller threshold keeps them. The default does not change, since that would change existing fits.
- **No new library.** `ennemi` and PySINDy are runtime dependencies and give both estimators and the discrete fit, so
  the constitution's survey has nothing to add.

## Risks / Trade-offs

- [Plug-in counts of conditional transfer entropy need `n_symbols^(2 history + n_conditions + 1)` cells, and are
  biased upward on short series with many conditions] → The docstring states the growth once and points to
  `method='knn'` for continuous values.
- [Nearest-neighbour estimates with many conditioning columns lose precision] → The scenarios use one condition, and
  the docstring states the limit with the growth of the plug-in form.
- [`DiscreteSINDy` reads `t` only to label samples, and `dt` then sets the step of the update law] → The discrete
  system steps once per sample of spacing `dt`, as the reservoir does, which a test checks.
