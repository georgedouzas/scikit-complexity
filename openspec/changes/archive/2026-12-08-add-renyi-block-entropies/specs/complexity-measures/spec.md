## ADDED Requirements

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
