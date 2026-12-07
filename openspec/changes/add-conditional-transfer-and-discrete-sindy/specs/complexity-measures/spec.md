## ADDED Requirements

### Requirement: Conditional transfer entropy
`information(kind='transfer')` SHALL take the setting `conditions` in `kind_params`, a list of labels of the series,
and with it SHALL give, from every series to every other, the transfer entropy conditioned on the past `history`
values of the named series, by plug-in counts or by nearest neighbours. Without the setting, or with `None`, it SHALL
give the plain transfer entropy, and no kind `'conditional-transfer'` SHALL exist.

#### Scenario: Common driver explained away
- **WHEN** a user computes, by nearest neighbours in nats, the transfer entropy of 20,000 steps where
  `z_t = 0.9 z_(t-1) + e_t` and `x_t` and `y_t` are each `z_(t-1)` plus independent noise of standard deviation 0.5
- **THEN** the transfer from `x` to `y` without `conditions` is above 0.02, and the transfer from `x` to `y` with
  `kind_params={'conditions': ['z']}` lies within 0.005 of 0

#### Scenario: Direct link kept
- **WHEN** a user computes the same measure for `y_t = 0.5 y_(t-1) + 0.4 x_(t-1) + e_t` with `x` white and a third
  independent white series `z` as the condition
- **THEN** the conditional transfer from `x` to `y` lies within 0.02 nats of `0.5 ln(1 + 0.16)`


#### Scenario: Plain transfer unchanged
- **WHEN** a user computes `information(x, kind='transfer')` with and without `kind_params={'conditions': None}`
- **THEN** both give the transfer entropy of before this setting

### Requirement: Conditions of the transfer entropy are checked
An entry of the transfer entropy whose source or target is a named condition SHALL be NaN, and a condition that is no
label of the source SHALL raise `AnalysisError` that names `conditions` and lists the labels.

#### Scenario: Unknown condition
- **WHEN** a user names a condition that is no label of the source
- **THEN** `information` raises `AnalysisError` that names `conditions` and lists the labels

#### Scenario: Entries of conditions
- **WHEN** a user computes the transfer entropy of three series with `kind_params={'conditions': ['z']}`
- **THEN** every entry whose source or target is `z` is NaN
