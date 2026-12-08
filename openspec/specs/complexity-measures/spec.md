# complexity-measures Specification

## Purpose
Measures the randomness, regularity, and structure of any series, symbol sequence, distribution, or field with
entropies and complexities, and the storage and transfer of information between series.

## Requirements

### Requirement: Generalized entropies of distributions
The analysis layer SHALL compute Rényi entropies of any order and Tsallis entropies of any index from samples or
probabilities, equal to the Shannon entropy in the limit of order or index 1, and their time-dependent values over an
ensemble with the Kullback-Leibler divergence to a reference law.

#### Scenario: Uniform distribution
- **WHEN** a user computes the Rényi entropies of orders 0, 0.5, 1, 2, and infinity of a uniform law on 8 outcomes
- **THEN** every order gives 3 bits within 1e-12

#### Scenario: Tsallis limit
- **WHEN** a user computes the Tsallis entropy with index 1 + 1e-9 of the occupation of a lattice gas and of the wealth
  classes of an exchange economy
- **THEN** each equals the Shannon entropy of the same probabilities in nats within 1e-6

#### Scenario: H-theorem of a relaxing ensemble
- **WHEN** a user computes the divergence to the stationary law of the ensemble histogram of a lazy Ehrenfest urn and of a
  birth-death chain started away from stationarity
- **THEN** the divergence never increases between frames by more than its sampling error, and ends below 0.01 bits

### Requirement: Regularity entropies of series
The analysis layer SHALL compute approximate, sample, multiscale, and spectral entropies of a series, with the
embedding dimension, the tolerance as a fraction of the standard deviation, and the scales as parameters.

#### Scenario: White noise
- **WHEN** a user computes the sample entropy with dimension 2 and tolerance 0.2 of 10,000 Gaussian white noise values
- **THEN** the result lies within 0.1 of 2.2 nats

#### Scenario: Periodic orbits on two domains
- **WHEN** a user computes the sample entropy of the Van der Pol limit cycle and of the logistic map at r = 3.2
- **THEN** both results lie below 0.05

#### Scenario: Multiscale signature
- **WHEN** a user computes the multiscale entropy over scales 1 to 10 of white noise and of 1/f noise
- **THEN** the entropy of white noise falls with the scale while that of 1/f noise stays within 15 percent of its
  value at scale 1

#### Scenario: Spectral entropy
- **WHEN** a user computes the normalized spectral entropy of a pure sine of a whole number of periods and of white noise
- **THEN** the sine gives less than 0.1 and the noise more than 0.9

### Requirement: Ordinal patterns span series and fields
The analysis layer SHALL compute permutation entropies of series with an embedding delay and of two-dimensional fields
with ordinal patterns of a given window, their Rényi and Tsallis forms, and the statistical complexity that places
data on the complexity-entropy plane with its bounding curves.

#### Scenario: Complexity-entropy plane
- **WHEN** a user places the logistic map at r = 4, Gaussian white noise, and a pure sine on the plane with patterns of
  length 6
- **THEN** the noise has entropy above 0.99 and complexity below 0.02, the logistic map has complexity above 0.3, and
  every point lies between the minimum and maximum complexity curves

#### Scenario: Fields of two domains
- **WHEN** a user computes the two-dimensional permutation entropy of an Ising lattice at temperature 10 and of the
  Gray-Scott spot pattern, ranking equal values at random
- **THEN** the hot lattice gives above 0.98 and the spot pattern a value lower than the hot lattice by at least 0.1

### Requirement: Information storage and transfer
The analysis layer SHALL compute active information storage of a series, and transfer entropy between series both from
symbols by plug-in counts and from continuous values by nearest-neighbour estimates, with history lengths and a lag.

#### Scenario: Periodic storage
- **WHEN** a user computes the active information storage of the repeated sequence `0011` with history 2
- **THEN** the result is 1 bit, and an independent fair coin gives below 0.01 bits

#### Scenario: Linear Gaussian transfer
- **WHEN** a user computes the continuous transfer entropy from `x` to `y` of 20,000 steps of the coupled
  autoregressive pair `y_t = 0.5 y_(t-1) + 0.4 x_(t-1) + e_t`, with `x` white
- **THEN** the result lies within 0.02 nats of the Granger value `0.5 ln(1 + 0.16)`, and the reverse direction lies
  below 0.01 nats

#### Scenario: Directed coupling of two domains
- **WHEN** a user computes transfer entropies of two logistic maps coupled one way, symbolized, and of a Rössler
  oscillator driving a detuned one, continuous with a target history of 2
- **THEN** in both the transfer from the driver exceeds the reverse transfer by a factor of at least 5

### Requirement: Higher-order information of many variables
The analysis SHALL compute total correlation, dual total correlation, O-information, and the O-information gradient of each variable, for discrete data and with Gaussian estimators.

#### Scenario: Synergy of XOR
- **WHEN** the O-information of X, Y, and Z = X xor Y with fair independent bits is computed
- **THEN** it equals -1 bit within the estimator error, a synergistic system

#### Scenario: Redundancy of copies
- **WHEN** the O-information of three copies of one fair bit is computed
- **THEN** it equals +1 bit, a redundant system

### Requirement: Partial information decomposition
The analysis SHALL decompose the information two sources give about a target into redundant, unique, and synergistic parts, with the redundancy measure as a keyword, wrapping `dit`.

#### Scenario: AND gate
- **WHEN** the decomposition of Z = X and Y with fair bits uses the minimum mutual information redundancy
- **THEN** redundancy is about 0.311 bits, synergy 0.5 bits, and unique parts are zero

### Requirement: Local information measures
The analysis SHALL return local, pointwise entropy, mutual information, and transfer entropy, whose means equal the global measures.

#### Scenario: Local means
- **WHEN** local mutual information is computed on a long sample of correlated Gaussians
- **THEN** its mean equals the global mutual information within 1e-9

### Requirement: Emergence criteria of a macro feature
The analysis SHALL compute the ΦID criteria Ψ, Δ, and Γ of a macro feature of a micro system, and SHALL test the closure of a coarse-graining by comparing how well macro and micro series predict the macro future.

#### Scenario: Emergent parity
- **WHEN** the parity of many noisy bits that persist as a whole is the macro feature, as in Rosas et al. (2020)
- **THEN** Ψ is positive

#### Scenario: Closed coarse-graining
- **WHEN** the closure of a lumpable chain's block coarse-graining is tested
- **THEN** the macro series is closed within the estimator error

### Requirement: Epsilon-machines of discrete series
The analysis SHALL reconstruct the ε-machine of a discrete series, with its causal states, transitions, statistical
complexity, and entropy rate. A history whose older extensions do not share its law of the next symbol does not fix
the causal state, and the machine SHALL NOT keep it as a state. Its transitions SHALL follow the longer history, and
the visits of the states SHALL be the stationary law of the machine.

#### Scenario: Golden mean process
- **WHEN** the ε-machine of a long sample of the golden mean process is reconstructed
- **THEN** it has two causal states and a statistical complexity within 0.01 of 0.918 bits

#### Scenario: Even process
- **WHEN** the ε-machine of 50,000 symbols of the even process, whose runs of 0 between two 1s have even lengths, is
  reconstructed with every longest history from 2 to 6
- **THEN** it has two causal states, a statistical complexity within 0.01 of `H(1/3)`, 0.918 bits, and an entropy rate
  within 0.01 of 2/3 bit, for every longest history

#### Scenario: Synchronizing processes keep their machines
- **WHEN** the ε-machines of fair coin flips, of the period-three sequence `0, 0, 1`, and of a two-state Markov source
  are reconstructed
- **THEN** they have one, three, and two causal states, as before

### Requirement: Partitions coarse-grain states and transitions
The analysis SHALL coarse-grain discrete micro states into macro states by a partition, given as an integer label per
state or a function of the state, and SHALL apply it to discrete trajectories and to transition matrices. The macro
transition matrix SHALL aggregate micro transitions within each block, weighted by the uniform or the stationary
distribution over the block as a keyword selects, and every macro row SHALL sum to one.

#### Scenario: Lumpable chain
- **WHEN** a four-state chain whose states {0, 1} and {2, 3} move as blocks is coarse-grained by the partition
  `[0, 0, 1, 1]`
- **THEN** the macro transition matrix equals the block transition matrix within 1e-12, with either weighting

#### Scenario: Partition of a trajectory
- **WHEN** a discrete trajectory is coarse-grained by a labelling function
- **THEN** each frame holds the label of its micro state, and the macro matrix estimated from it equals the
  coarse-graining of the micro matrix within the sampling error

### Requirement: Effective information of transitions
The analysis SHALL compute the effective information of a transition matrix, the mutual information in bits between a
uniform intervention on the current state and the next state, together with its determinism and degeneracy, so that the
effective information equals determinism minus degeneracy. States without observed transitions SHALL be dropped with a
named warning that names them.

#### Scenario: Deterministic permutation
- **WHEN** the effective information of an `n`-state permutation matrix is computed
- **THEN** it equals `log2 n` within 1e-12, with determinism `log2 n` and degeneracy 0

#### Scenario: Fully noisy chain
- **WHEN** the effective information of a matrix whose rows are all uniform is computed
- **THEN** it is 0 within 1e-12

### Requirement: Causal emergence of a coarse-graining
The analysis SHALL report the causal emergence of a partition as the effective information of the macro transition
matrix minus that of the micro one, and SHALL search partitions by greedily merging the pair of blocks with the largest
gain until no merge increases it, returning the partition and its gain. Below a documented state count it SHALL offer an
exhaustive search.

#### Scenario: Emergence from noisy micro states
- **WHEN** an eight-state chain whose first seven states move uniformly among themselves and whose eighth state is
  absorbing is analysed, as in Hoel, Albantakis, and Tononi (2013)
- **THEN** the micro effective information is `3 - (7/8) log2 7 ≈ 0.544` bits, the partition that merges the first
  seven states has a macro effective information of 1 bit and so a causal emergence of about 0.456 bits, and the greedy
  search returns that partition

#### Scenario: No emergence in a permutation
- **WHEN** the greedy search runs on a permutation matrix
- **THEN** it returns the identity partition with zero gain

### Requirement: Rényi block entropies and entropy rates of symbols
The block, rate, and excess kinds of `entropy` SHALL take a Rényi `measure` with an `order` of 0 or more or infinity,
giving the Rényi entropies of the empirical law of the words of length 0 to `dimension`, the rate as their last
difference, and the excess entropy from that rate. Order 1 SHALL equal the Shannon values, and the default measure
SHALL keep the Shannon results. The Tsallis measure SHALL be rejected with a named error.

#### Scenario: Fair coin
- **WHEN** a user computes the Rényi rates of orders 0, 0.5, 2, and infinity with `dimension` 6 of 200,000 fair
  independent bits
- **THEN** orders 0, 0.5, and 2 give 1 bit within 0.005 and order infinity gives 1 bit within 0.05

#### Scenario: Golden mean shift
- **WHEN** a user computes the Rényi rates of orders 0, 0.5, 1, and 2 with `dimension` 6 of 200,000 symbols of the
  golden mean shift under its maximal-entropy measure
- **THEN** every order gives `log2((1 + sqrt 5) / 2)` bits within 0.005

#### Scenario: Biased Markov chain
- **WHEN** a user computes the Rényi rates of orders 0.5 and 2 with `dimension` 6 of 200,000 steps of the chain with
  transition matrix `[[0.9, 0.1], [0.4, 0.6]]`
- **THEN** each equals `log2(lambda_max(P^alpha)) / (1 - alpha)` within 0.01, 0.795 and 0.298 bits, and they differ

#### Scenario: Shannon limit
- **WHEN** a user computes the block entropies of a symbol sequence with the Rényi measure of order 1 and with the
  default measure
- **THEN** both give the same values within 1e-12

#### Scenario: Topological entropy
- **WHEN** a user computes the Rényi block entropies of order 0 of a sequence
- **THEN** each equals the base-2 logarithm of the number of distinct words of its length

#### Scenario: Tsallis measure rejected
- **WHEN** a user asks for the block entropies with `measure='tsallis'`
- **THEN** an `AnalysisError` states that the block kinds read the Shannon and Rényi measures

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
