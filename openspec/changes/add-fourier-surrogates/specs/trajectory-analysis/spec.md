## ADDED Requirements

### Requirement: Surrogate tests choose the kind of surrogate
`surrogate_test` SHALL take a `kind` of surrogate, `'shuffle'` by default, `'fourier'`, `'aaft'`, or `'iaaft'`, and
its settings in `kind_params`. It SHALL raise `AnalysisError` for an unknown kind or a setting the kind does not
read, naming the kinds or the settings it accepts. With `'shuffle'` it SHALL permute every variable on its own, and
SHALL give the same surrogates for a seed as before the kind existed.

#### Scenario: Unknown kind
- **WHEN** a user calls `surrogate_test` with `kind='bootstrap'`
- **THEN** it raises `AnalysisError` that lists `'shuffle'`, `'fourier'`, `'aaft'`, and `'iaaft'`

#### Scenario: Default kind unchanged
- **WHEN** a user tests the O-information of three copies of a coin flip against 19 surrogates with seed 0 and no kind
- **THEN** the p-value is 0.05, and the surrogates equal those of `kind='shuffle'` with the same seed

### Requirement: Phase-randomised surrogates keep the power spectrum
With `kind='fourier'` every surrogate SHALL keep the amplitude of every Fourier coefficient of every variable and SHALL
draw its phases uniformly at random, keeping the mean, and with an even length the Nyquist coefficient, real. With
`'aaft'` and `'iaaft'` every surrogate SHALL hold exactly the values of the data in a new order, and `'iaaft'` SHALL
match the spectrum of the data more closely than `'aaft'`.

#### Scenario: Spectrum kept
- **WHEN** a user draws Fourier surrogates of 1000 samples of an AR(1) series with coefficient 0.8
- **THEN** the periodogram of every surrogate equals that of the series within 1e-8 relative error

#### Scenario: Values kept
- **WHEN** a user draws AAFT and IAAFT surrogates of the same series
- **THEN** the sorted values of every surrogate equal the sorted series, and the mean relative error of the IAAFT
  periodogram is below that of AAFT

### Requirement: Amplitude-adjusted surrogates test nonlinearity
A surrogate test with `kind='iaaft'` SHALL reject linear Gaussian dynamics for a nonlinear series and SHALL not reject
it for a linear Gaussian process, when the analysis returns a statistic of time-reversal asymmetry.

#### Scenario: Logistic map rejected
- **WHEN** a user tests the mean cubed increment of 1000 iterates of the logistic map at `r = 4` against 99 IAAFT
  surrogates with a two-sided alternative
- **THEN** the p-value is 0.01

#### Scenario: Linear process kept
- **WHEN** the same test runs on 1000 samples of an AR(1) series with coefficient 0.8 for 20 seeds
- **THEN** every p-value is above 0.05

### Requirement: Phases are drawn per variable or jointly
The Fourier kinds SHALL take the setting `joint`, false by default. With `joint=False` every variable SHALL get phases
of its own, which breaks the links between variables. With `joint=True` one set of phases SHALL go to every variable,
which keeps their cross-spectra.

#### Scenario: Cross-correlation kept or broken
- **WHEN** a user draws Fourier surrogates of two series where the second is the first delayed by 3 samples plus noise
- **THEN** with `joint=True` the circular cross-correlation at delay 3 of every surrogate equals that of the data
  within 1e-8, and with `joint=False` its mean over 99 surrogates lies within 0.1 of 0
