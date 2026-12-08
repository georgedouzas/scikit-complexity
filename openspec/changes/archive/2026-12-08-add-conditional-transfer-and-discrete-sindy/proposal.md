# Proposal

## Why

Issue #126 reports two gaps in the analysis of series.

1. Conditional (direct) transfer entropy, equation 9.26 of Jensen, is not available, so a link that a common driver
   or an intermediate series explains cannot be told apart from a direct one:

   ```python
   information(x, kind='conditional-transfer')      # AnalysisError: unknown kind
   information(x, kind='transfer', conditions=[2])  # TypeError: unexpected keyword 'conditions'
   ```

2. Sparse identification assumes continuous time. On the logistic map it returns a meaningless rate law:

   ```python
   z = np.empty(300); z[0] = 0.3
   for t in range(299): z[t+1] = 3.7*z[t]*(1-z[t])
   sparse_identification(z[:, None], dt=1.0, degree=2).coefficients  # [[-0.484, 1.908, -1.603]]
   ```

   Expected: a `discrete=True` option that fits `x_{t+1} = Θ(x_t) ξ` and recovers `3.7 x - 3.7 x^2`. Minor: the
   default threshold of 0.1 drops the 0.1 damping terms of Brunton et al., so a note in the docstring would help.

Both still reproduce on the current code, after the archived refactor `simplify-user-specs`. `sparse_identification`
is now the experiment `identify(data, method='sindy')` of `skcomplex.core.experiments`, with its settings in
`method_params`:

```python
information(x, kind='conditional-transfer')
# AnalysisError: information has kind='conditional-transfer'. Use one of mutual, auto-mutual, transfer, ...
information(x, kind='transfer', conditions=[2])
# TypeError: information() got an unexpected keyword argument 'conditions'
information(x, kind='transfer', kind_params={'conditions': [2]})
# AnalysisError: information of kind 'transfer' does not read 'conditions' in kind_params. ...
identify(z[:, None], dt=1.0, method_params={'degree': 2}, variables=['x'])['coefficients']
# [[-0.484, 1.908, -1.603]] over the features ['1', 'x', 'x^2'], with score_r2 0.168
identify(z[:, None], dt=1.0, method_params={'degree': 2, 'discrete': True}, variables=['x'])
# ValidationError: identify has the setting discrete in `method_params`, which the method 'sindy' does not take.
```

The installed PySINDy 2.1.0 already has `pysindy.DiscreteSINDy`, which on the same series with the same optimizer
gives `[[0.0, 3.7, -3.7]]`.

## What Changes

- The kind `'transfer'` of `information` gains the setting `conditions` in `kind_params`, a list of labels of other
  series, `None` by default. With it, the transfer entropy from every series to every series is conditioned on the
  past `history` values of the named series, `H(Y_t | Y_past, Z_past) - H(Y_t | Y_past, Z_past, X_{t-lag})`, as in
  `information(x, kind='transfer', kind_params={'conditions': ['z']})`. Without it, or with `None`, the kind is the
  plain transfer entropy of today. It takes `method='plugin'` or `'knn'`, as the plain transfer entropy does. No new
  kind is added: conditional transfer entropy is the same quantity family, so it is a setting of `'transfer'`.
- `identify(method='sindy')` gains the setting `discrete`, false by default. With `discrete=True` it fits the map
  `x_{t+1} = Θ(x_t) ξ` of one sample with `pysindy.DiscreteSINDy`, scores the predicted next samples, and returns a
  system of update laws that steps once per sample, as the reservoir does.
- The docstring of `identify` states that the default `threshold` of 0.1 drops every coefficient below 0.1 in absolute
  value, such as the damping terms of 0.1 of the examples of Brunton et al. (2016), and that a smaller threshold
  keeps them.
- Not breaking. Calls without the new kind or setting give the same results.
- This change does not overlap `extend-law-discovery`, which adds weak, ensemble, parametric, control, and
  learned-term options to sparse identification but no discrete-time fit. Its `features` and `coefficients` stay
  compatible with the discrete fit, which reuses the polynomial library.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `complexity-measures`: conditional transfer entropy as the setting `conditions` of the transfer entropy, as an added
  requirement.
- `data-driven-dynamics`: sparse identification of maps, as an added requirement, and the requirement that surrogates
  are systems, which today ties sparse identification to continuous time.

## Impact

- Code: `src/skcomplex/core/analysis/_information.py` and `src/skcomplex/core/experiments/_identify.py`, with
  `tests/core/analysis/test_information.py` and `tests/core/experiments/test_identify.py`.
- Docs: the Time series and information section and the Equations learned from data section of
  `docs/overview/user_guide/analyse.md`.
- Dependencies: none. `ennemi` already takes several conditioning columns, and PySINDy, a runtime dependency, has
  `DiscreteSINDy`.
