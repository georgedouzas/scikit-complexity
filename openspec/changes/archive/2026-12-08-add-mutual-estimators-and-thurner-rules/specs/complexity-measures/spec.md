## ADDED Requirements

### Requirement: Mutual information of real series
The mutual information of `information` SHALL take the `method` the joint kinds take, plug-in counts of symbols by
default, the closed form of a fitted Gaussian, or the nearest-neighbour estimate of Kraskov, Stögbauer, and Grassberger
with `n_neighbors` neighbours, and SHALL give for every pair of series the value the total correlation of the two gives
with the same method. The information of a real series with itself SHALL be infinite.

#### Scenario: Correlated Gaussians
- **WHEN** a user computes the mutual information of 20,000 samples of two Gaussians with correlation 0.6, with the
  Gaussian method and with the nearest-neighbour method
- **THEN** both give `-log2(1 - 0.36) / 2`, 0.322 bits, within 0.01 off the diagonal

#### Scenario: Plug-in default
- **WHEN** a user computes the mutual information of symbol series without a method
- **THEN** the result equals the plug-in counts of before

#### Scenario: Unknown method
- **WHEN** a user computes the mutual information with `method='binning'`
- **THEN** an `AnalysisError` names the methods `'plugin'`, `'gaussian'`, and `'knn'`
