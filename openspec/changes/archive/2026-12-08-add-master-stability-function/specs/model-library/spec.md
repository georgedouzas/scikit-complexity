## ADDED Requirements

### Requirement: Kuramoto natural frequencies follow a chosen distribution
`KuramotoSystem` SHALL take the string option `frequencies`, `'normal'` by default, `'lorentzian'`, `'uniform'`, or
`'given'`, with its settings in `frequencies_params`. The drawn options SHALL draw the natural frequencies around
`omega` with `sigma` as the standard deviation, the half width at half maximum, or the half width of the interval.
`'given'` SHALL take one frequency per oscillator as `frequencies_params={'values': ...}`.

#### Scenario: Normal frequencies are unchanged
- **WHEN** `KuramotoSystem(n_oscillators=50, random_state=0)` is prepared with and without `frequencies='normal'`
- **THEN** both hold the same natural frequencies as before this change

#### Scenario: Lorentzian transition
- **WHEN** `KuramotoSystem` runs with 2000 oscillators, `frequencies='lorentzian'`, `sigma = 0.5`, and `K` equal to half
  and twice the critical coupling `K_c = 2 sigma`
- **THEN** the time-averaged order parameter after the transient stays below 0.1 at half and exceeds 0.6 at twice

#### Scenario: Uniform frequencies
- **WHEN** `KuramotoSystem` is prepared with 1000 oscillators, `frequencies='uniform'`, `omega = 1`, and `sigma = 0.5`
- **THEN** every natural frequency lies in `[0.5, 1.5]`

#### Scenario: Given frequencies
- **WHEN** `KuramotoSystem` is prepared with 3 oscillators, `frequencies='given'`, and
  `frequencies_params={'values': [0.1, 0.2, 0.3]}`
- **THEN** `rotation.omega` holds `[0.1, 0.2, 0.3]`, and 4 values raise `ValidationError` naming `n_oscillators`

### Requirement: Kuramoto frequencies reject values that are no option
`KuramotoSystem` SHALL raise `ValidationError` naming the options for a `frequencies` that is no option, an array
included.

#### Scenario: Unknown frequencies
- **WHEN** `KuramotoSystem` is prepared with `frequencies='cauchy'`, or with `frequencies=[0.1, 0.2, 0.3]`
- **THEN** it raises `ValidationError` naming the options `'normal'`, `'lorentzian'`, `'uniform'`, and `'given'`

### Requirement: One Kuramoto system covers the delayed and the undelayed coupling
`KuramotoSystem` SHALL take `tau = 0` for the coupling without delay and `tau > 0` for the delayed coupling, and SHALL
raise `ValidationError` for a negative `tau`.

#### Scenario: No delay
- **WHEN** `KuramotoSystem(n_oscillators=5, tau=0.0)` is prepared
- **THEN** its system has one element of 5 members and the mean-field coupling, and no delayed coupling

#### Scenario: Negative delay
- **WHEN** `KuramotoSystem(tau=-1.0)` is prepared
- **THEN** it raises `ValidationError`, whose message names `tau`
