# Proposal

## Why

Issue #124: `surrogate_test` only shuffles, and it takes no `kind`. Its parameters are `source`, `analysis`,
`attribute`, `variables`, `n_surrogates`, `alternative`, and `random_state`. A shuffle keeps the values of every
variable and destroys its autocorrelation, so it cannot test a series for nonlinearity, and it rejects independence
for any two autocorrelated series. The issue asks for `kind='shuffle'|'fourier'|'aaft'|'iaaft'`, the phase-randomised
surrogates of Theiler et al. (1992) and the amplitude-adjusted ones of Schreiber and Schmitz (1996). The Time series
chapter randomises the FFT phases by hand.

The problem still reproduces on the current code, after the archived refactor `simplify-user-specs`:

```python
surrogate_test(np.random.default_rng(0).normal(size=(100, 1)), analysis=lambda a: a, attribute='x', kind='fourier')
# TypeError: surrogate_test() got an unexpected keyword argument 'kind'
```

## What Changes

- `surrogate_test` gains `kind` and `kind_params`, in the way `information` and `embedding` take them.
  - `'shuffle'`, the default, permutes every variable on its own, as today.
  - `'fourier'` keeps the amplitude of every Fourier coefficient of every variable and draws its phases uniformly,
    so a surrogate keeps the power spectrum and the autocorrelation.
  - `'aaft'` rescales a Gaussian series to the ranks of the data, randomises its phases, and puts the values of the
    data back in the order of the result, so a surrogate keeps the values exactly and the spectrum approximately.
  - `'iaaft'` iterates the matching of the spectrum and of the values `n_iterations` times, 100 by default, or until
    the order no longer changes.
  - The setting `joint`, false by default, of the three Fourier kinds draws one set of phases shared by every
    variable, which keeps their cross-spectra (Prichard and Theiler, 1994). With `joint=False` every variable gets
    its own phases, which keeps the autocorrelation of each and breaks the links between them.
- `SurrogateTestResult` and the docstrings state which properties the surrogates of each kind keep.
- Not breaking. A call without `kind` gives the same surrogates for the same seed as today.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `trajectory-analysis`: surrogate tests of a measure with shuffled, phase-randomised, and amplitude-adjusted
  surrogates. No requirement covers `surrogate_test` yet, so the delta adds requirements.

## Impact

- Code: `src/skcomplex/core/analysis/_surrogates.py`, and `tests/core/analysis/test_surrogates.py`.
- Docs: the `surrogate_test` paragraph of the Higher-order information section of
  `docs/overview/user_guide/analyse.md`, with a runnable test of nonlinearity.
- Dependencies: none. NumPy's `numpy.fft.rfft` and `irfft` give the transforms. As the user asked, current libraries
  were surveyed for a substitute to `pyunicorn`, and none qualifies: the closest, `neurokit2` 0.3.0 (2026-11-01, MIT),
  gives only the shuffle and a univariate IAAFT, with no phase randomisation, AAFT, or shared phases. The survey and
  the verdict on each library are recorded in design.md.
