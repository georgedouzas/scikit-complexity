## ADDED Requirements

### Requirement: The (c, d)-entropy of distributions
`entropy` SHALL compute the `(c, d)`-entropy of Hanel and Thurner of samples or probabilities,
`(e r / c) sum_i Gamma(1 + d, 1 - c ln p_i) - r` with `r = 1 / (1 - c + c d)`, in nats, for `0 < c <= 1`, `d > -1`,
and `1 - c + c d > 0`, and SHALL reject other exponents with a named error that states the range.

#### Scenario: Shannon class
- **WHEN** a user computes the `(c, d)`-entropy with `(1, 1)` of the probabilities `[0.5, 0.25, 0.125, 0.125]`
- **THEN** it equals `1 + (7/4) ln 2`, the Shannon entropy in nats plus 1, within 1e-9

#### Scenario: Tsallis class
- **WHEN** a user computes the `(c, d)`-entropy with `(0.5, 0)` of the same probabilities
- **THEN** it equals `(S_q + 1) / q` for the Tsallis entropy `S_q` of index `q = 0.5`, within 1e-9

#### Scenario: Exponents out of range
- **WHEN** a user computes the `(c, d)`-entropy with `c = 1.5`, or with `d = -2`
- **THEN** an `AnalysisError` states the range of `c` and `d`

### Requirement: Scaling exponents of a growing phase space
`scaling` SHALL estimate the exponents `(c, d)` of the entropy class from series of `ln W(N)` at given sizes `N`, as
the intercept `1 - c` and the slope `d` of the least-squares line of the ratio `W / (N W')` against `1 / ln W` over
the sizes of the fit, which Thurner's limits `c = 1 - lim W / (N W')` and `d = lim ln W (W / (N W') + c - 1)` imply,
and SHALL return the ratio at every size.

#### Scenario: Exponential growth
- **WHEN** a user estimates the exponents of `ln W = N ln 2` for every whole `N` from 10 to 1000
- **THEN** it gives `c = 1` within 0.01 and `d = 1` within 0.01

#### Scenario: Algebraic growth
- **WHEN** a user estimates the exponents of `ln W = 3 ln N` for `N` from 10 to 10^6
- **THEN** it gives `c = 2/3` within 1e-3 and `d = 0` within 1e-3

#### Scenario: Stretched exponential growth
- **WHEN** a user estimates the exponents of `ln W = N^0.5` for `N` from 100 to 10^6
- **THEN** it gives `c = 1` within 0.01 and `d = 2` within 0.01

#### Scenario: Ageing random walk
- **WHEN** a user estimates the exponents of `ln W = k(t) ln 2` for the number `k(t)` of decisions of Thurner's ageing
  walk with `beta = 0.5`, a walker that after `t` steps keeps a new direction for `ceil(t^beta)` steps, at its
  decision times up to 10^7, with the fit over the sizes from 10^5
- **THEN** it gives `c = 1` within 0.01 and `d = 2` within 0.05, Thurner's class `(1, 1 / (1 - beta))`

#### Scenario: Too few sizes
- **WHEN** a user estimates the exponents from fewer than three sizes
- **THEN** an `AnalysisError` asks for more sizes
