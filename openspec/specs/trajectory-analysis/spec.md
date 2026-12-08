# trajectory-analysis Specification

## Purpose

Gives a user field-agnostic measures of complex dynamics on trajectories and data: chaos, distributions, events, time
series, information, spatial structure, and networks.

## Requirements

### Requirement: Lyapunov exponents measure chaos
The analysis layer SHALL compute the Lyapunov spectrum of continuous systems and maps from their tangent dynamics.

#### Scenario: Lorenz attractor
- **WHEN** a user computes the largest Lyapunov exponent of the Lorenz-63 system with σ = 10, ρ = 28, β = 8/3
- **THEN** the result lies within 0.05 of 0.906

#### Scenario: Logistic map
- **WHEN** a user computes the Lyapunov exponent of the logistic map at r = 4
- **THEN** the result lies within 0.01 of ln 2

### Requirement: Orbit diagrams and basins come from sweeps
The analysis layer SHALL build orbit diagrams over a parameter range and basin stability estimates over initial
conditions, from experiment sweeps.

#### Scenario: Period doubling
- **WHEN** a user builds the orbit diagram of the logistic map for r in [2.8, 4]
- **THEN** the diagram has one point per r below 3, two between 3 and 3.449, and four between 3.449 and 3.544

### Requirement: Heavy tails are fitted and tested
The analysis layer SHALL compute log-binned histograms, complementary cumulative distributions, maximum-likelihood
power-law fits of continuous or discrete samples with their lower cutoff, an optional upper cutoff, and bootstrap
goodness of fit, comparisons with exponential, log-normal, stretched exponential, and truncated power-law tails, Hill
estimates, and Gini coefficients.

#### Scenario: Recover an exponent
- **WHEN** a user fits 10,000 samples drawn from a power law with exponent 2.5 above 1
- **THEN** the fitted exponent lies within 0.1 of 2.5 and the goodness-of-fit p-value exceeds 0.1

#### Scenario: Discrete samples
- **WHEN** a user fits 10,000 integer samples drawn from a discrete power law with exponent 2.5 above 1
- **THEN** the fitted exponent lies within 0.1 of 2.5 with the exact discrete likelihood

#### Scenario: Truncated tail
- **WHEN** a user compares the fits of 10,000 samples of a power law with exponent 1.5 and an exponential cutoff at 100
- **THEN** the truncated power law is preferred over the pure power law with a p-value below 0.05

#### Scenario: Gini of equal wealth
- **WHEN** a user computes the Gini coefficient of equal values
- **THEN** the result is 0

### Requirement: Events are detected in series
The analysis layer SHALL detect events, runs of a series above a threshold or relaxations that happen between drive
steps, and report their sizes, durations, and waiting times.

#### Scenario: Avalanche sizes
- **WHEN** a user detects avalanches in a series of topplings per drive step
- **THEN** each avalanche's size equals the sum of topplings over its consecutive nonzero steps

### Requirement: Time-series measures characterise memory and diffusion
The analysis layer SHALL compute autocorrelation, power spectra, mean squared displacement over all lags with its
exponent over a chosen range, detrended fluctuation of any order, Hurst exponents by detrended fluctuation or rescaled
range, and rolling variance, autocorrelation, skewness, and spectral reddening as early-warning indicators.

#### Scenario: Brownian motion
- **WHEN** a user computes the mean squared displacement of 1000 simulated Brownian particles
- **THEN** the scaling exponent lies within 0.05 of 1

#### Scenario: White noise memory
- **WHEN** a user computes the Hurst exponent of white noise
- **THEN** the result lies within 0.05 of 0.5

#### Scenario: Persistent and integrated noise
- **WHEN** a user computes the detrended fluctuation exponent of fractional Gaussian noise with Hurst exponent 0.7 and
  of a random walk
- **THEN** the first lies within 0.05 of 0.7 and the second within 0.05 of 1.5

#### Scenario: Same early warning on two tipping points
- **WHEN** a user computes early-warning indicators of a noisy harvested population approaching its fold and of a noisy
  lake phosphorus system approaching its fold
- **THEN** in both the Kendall trends of variance and lag-1 autocorrelation exceed 0.5

### Requirement: Information measures quantify structure
The analysis layer SHALL compute Shannon entropy, Kullback-Leibler divergence, block entropies, entropy rate, excess
entropy, mutual information, transfer entropy, permutation entropy with an embedding delay, and Lempel-Ziv complexity,
from symbols or from series symbolised by bins, quantiles, or ordinal patterns of any length.

#### Scenario: Periodic sequence
- **WHEN** a user computes the entropy rate and excess entropy of the repeated sequence `0011`
- **THEN** the entropy rate is 0 and the excess entropy is 2 bits

#### Scenario: Direction of information flow
- **WHEN** a user computes transfer entropy between a random binary series `x` and `y` that copies `x` with a lag of one
- **THEN** the transfer entropy from `x` to `y` is close to 1 bit and from `y` to `x` close to 0

#### Scenario: Long ordinal patterns
- **WHEN** a user symbolises white noise with ordinal patterns of length 12
- **THEN** two distinct rank patterns never share a symbol

#### Scenario: Lempel-Ziv of a long sequence
- **WHEN** a user computes the normalized Lempel-Ziv complexity of 10^5 fair coin flips
- **THEN** the result lies within 0.1 of 1 and the call returns within one second

### Requirement: Spatial and network structure is measured
The analysis layer SHALL label clusters on grids with their size distribution, compute spatial correlation functions
and box-counting dimensions, and compute degree distributions, clustering, path lengths, components, and centralities
of network snapshots.

#### Scenario: Percolation threshold
- **WHEN** a user labels clusters of site percolation on a 200 × 200 grid at occupation probabilities around 0.5927
- **THEN** the probability of a spanning cluster crosses one half within 0.02 of 0.5927

#### Scenario: Sierpinski dimension
- **WHEN** a user computes the box-counting dimension of a Sierpinski triangle image
- **THEN** the result lies within 0.05 of log 3 / log 2

### Requirement: Repeated Lyapunov spectra reuse their compiled tangent dynamics
`lyapunov_spectrum` SHALL compile the tangent dynamics of a system structure once, with the parameters as an argument,
so repeated calls on systems of the same structure do not compile again.

#### Scenario: A sweep of a one-dimensional map
- **WHEN** a user computes the spectrum of the logistic map for 10 values of `r` with 2000 iterations each, after one
  call
- **THEN** the 10 calls take less than 1 second together, and each exponent equals the exponent of a fresh call

### Requirement: Orbit diagrams and basins run as vectorised ensembles
`orbit_diagram` and `basin_stability` SHALL accept `vectorized=True` to run their sweep as one simulation of a
replicated system, with the same results as the sweep of separate runs.

#### Scenario: Vectorised period doubling
- **WHEN** a user builds the orbit diagram of the logistic map for 200 values of r in [2.8, 4] with `vectorized=True`
- **THEN** its points equal those of the serial sweep within 1e-12

#### Scenario: Vectorised basins
- **WHEN** a user estimates the basin stability of a bistable system over 200 initial conditions with
  `vectorized=True`
- **THEN** the fractions equal those of the serial runs with the same seed

### Requirement: Lyapunov spectra of laws with absolute values
`lyapunov_spectrum` SHALL differentiate `abs(x)` as `sign(x)`, so laws with absolute values have a spectrum.

#### Scenario: Sprott jerk system
- **WHEN** a user computes the spectrum of `SprottJerkSystem` until 200
- **THEN** it returns three finite exponents whose sum is negative

### Requirement: Scaling laws across sizes
`scaling(runs, kind='allometric')` SHALL fit the exponent of a quantity against system size across a set of runs,
read as a mapping from size to samples, and SHALL return the exponent with a bootstrap confidence interval.

#### Scenario: Known exponent
- **WHEN** a quantity generated as `N^1.15` times lognormal noise across 50 sizes is fitted
- **THEN** the 95% confidence interval contains 1.15

### Requirement: Fixed points come in a fixed order
`stability` SHALL return fixed points sorted by their values in the order of the state names, the same in every
process, and exact solutions SHALL convert to floats without solver noise.

#### Scenario: Logistic map
- **WHEN** the fixed points of the logistic map are found in two fresh processes
- **THEN** both return the same points in the same order, and the point at 0 is exactly 0.0

### Requirement: Aperiodic orbits have period 0
`orbit_diagram` SHALL report a period of 0 for a parameter value whose kept values never repeat within the rounding.

#### Scenario: Chaotic logistic map
- **WHEN** an orbit diagram of the logistic map keeps 64 values at r equal to 3.9
- **THEN** its period is 0, while r equal to 3.2 gives 2

### Requirement: Lattices coarse grain over blocks
`coarse_grain` SHALL coarse grain a lattice configuration over blocks of a given side, by majority with a tie rule or
by mean, for one snapshot or every frame of a trajectory.

#### Scenario: Majority over 3 by 3 blocks
- **WHEN** a 9 by 9 spin lattice coarse grains with `blocks=3` and `rule='majority'`
- **THEN** the result is 3 by 3 and every cell holds the sign of the sum of its block

#### Scenario: Mean over blocks
- **WHEN** a lattice coarse grains with `rule='mean'`
- **THEN** every cell holds the mean of its block

#### Scenario: Blocks that do not divide the lattice
- **WHEN** a 10 by 10 lattice coarse grains with `blocks=3`
- **THEN** an error names the side and the block size

### Requirement: Orbit diagrams scan many values quickly
`orbit_diagram` SHALL scan the logistic map over 1200 parameter values with 1000 transient steps in a few seconds when
it runs vectorized, and its docstring SHALL point large scans to the vectorized run.

#### Scenario: Scan time
- **WHEN** the vectorized scan runs on a laptop
- **THEN** it finishes in under 10 seconds with the same orbits as separate runs

### Requirement: Stable fits report the S0 location
`fit_law(law='stable')` SHALL report the location in the S0 parametrisation, and SHALL report a skewness of 0 when the
index is 2.

#### Scenario: Index near 1
- **WHEN** samples of stable laws of index 0.98 and 1.02 with S0 location 0 are fitted
- **THEN** both fitted locations are close to 0

#### Scenario: Gaussian data
- **WHEN** normal samples are fitted
- **THEN** the index is close to 2 and the skewness is 0

### Requirement: Branching ratio estimates are quiet
`events(kind='branching')` SHALL print nothing to standard output, and SHALL pass the messages of its estimator on as
Python warnings.

#### Scenario: Captured output
- **WHEN** a branching ratio is estimated while standard output is captured
- **THEN** nothing is captured

### Requirement: Box counting checks grids and counts points
`scaling(kind='box-counting')` SHALL raise an `AnalysisError` for a grid thinner than its largest box, and SHALL count
an array of points at every box size.

#### Scenario: Thin grid
- **WHEN** a grid of shape `(1, 512)` is box counted with boxes larger than 1
- **THEN** an `AnalysisError` names the side that is too short

#### Scenario: Points of a Sierpinski triangle
- **WHEN** 50000 chaos game points of the Sierpinski triangle are box counted as points
- **THEN** the dimension is close to log 3 / log 2

### Requirement: Detrended fluctuation windows are unique
`scaling(kind='detrended-fluctuation')` SHALL use default window sizes without duplicates.

#### Scenario: Default windows
- **WHEN** the fluctuation of a short series is estimated with the default windows
- **THEN** the reported window sizes are strictly increasing

### Requirement: Lyapunov spectra of fields
`lyapunov(kind='spectrum')` SHALL compute the spectrum of a spectral or lattice field system, above the member limit of
symbolic expansion as well as below it.

#### Scenario: Kuramoto Sivashinsky
- **WHEN** the spectrum of a Kuramoto Sivashinsky system of length 22 is computed
- **THEN** its largest exponent is close to 0.04

#### Scenario: Default modes
- **WHEN** the spectrum of `KuramotoSivashinskySystem()` with 128 modes is computed
- **THEN** it returns exponents instead of an error about the member limit

### Requirement: Dispersion of spectral derivatives
`stability(kind='dispersion')` SHALL linearise `partial` derivatives of any order as well as Laplacians.

#### Scenario: Kuramoto Sivashinsky growth rate
- **WHEN** the dispersion relation of `KuramotoSivashinskySystem()` is computed
- **THEN** the growth rate at every wavenumber `q` is `q^2 - q^4`

### Requirement: Defect charges sum to zero on periodic lattices
`defects` SHALL give every edge one wrapped angle difference whose reverse is its negative, so the charges on a
periodic lattice sum to 0.

#### Scenario: Half period ties
- **WHEN** the levels of a Hodgepodge run with 100 levels are mapped to phases `2 pi s / 100` and their defects are found
- **THEN** the total charge is 0

### Requirement: Interaction graph of a fixed space
`Trajectory.get_network(frame)` SHALL return, for a system with no changing network, the nodes and edges of the
neighbourhood its interactions read: the neighbour pairs of a lattice, or the pairs of agents within the interaction
radius of a continuous space at that frame. A system with neither SHALL raise a `KeyError` that names both cases.

#### Scenario: Ising lattice graph
- **WHEN** the network of a run of `IsingSystem(5)` is read at frame 0
- **THEN** it has 25 nodes and 50 edges, each site joined to its four von Neumann neighbours

#### Scenario: Vicsek graph changes
- **WHEN** the network of a Vicsek run is read at two frames
- **THEN** every edge joins two agents within the interaction radius across periodic edges, and the edge sets differ

### Requirement: Pairs and degrees within a radius
`neighbors(source, kind='radius', r_max=)` SHALL return, for every frame, the pairs of agents within `r_max` of each
other, across the periodic edges of the box, and the degree of every agent.

#### Scenario: Pairs across a periodic edge
- **WHEN** two agents sit at 0.1 and 9.9 of a periodic box of side 10 and `r_max=0.5`
- **THEN** they form one pair and each has degree 1

### Requirement: Attractors of finite deterministic systems
`automaton(system, kind='attractors')` SHALL map every configuration of a finite automaton or Boolean network in one
vectorised pass, and SHALL return the transient length and the attractor of every configuration, and the cycles with
their lengths and basin sizes. It SHALL raise an `AnalysisError` that names the count above `2^24` configurations.

#### Scenario: Rule 90 on a ring
- **WHEN** the attractors of `ElementaryAutomatonSystem(rule=90, n_cells=8)` are found
- **THEN** the basin sizes sum to 256 and every cycle length divides the known periods of rule 90 on a ring of 8

#### Scenario: Yeast cell cycle
- **WHEN** the attractors of `YeastCellCycleSystem` are found
- **THEN** the largest basin holds the stationary G1 state, as Li and coauthors report

### Requirement: Damage spreading in Boolean networks
`automaton(kind='difference')` SHALL accept a Boolean network and return the Hamming distance between two copies that
start from configurations differing at given nodes.

#### Scenario: Ordered network heals
- **WHEN** a network with `k=1` starts two copies one node apart
- **THEN** the distance stays small over time

### Requirement: Power spectra take a segment length
`spectrum(kind='power', segment_length=n)` SHALL estimate the power spectral density with Welch segments of `n`
samples, or of the whole series when it is shorter, with 1024 as the default, and SHALL raise an `AnalysisError` for a
segment length below 2.

#### Scenario: Finer frequencies from longer segments
- **WHEN** the spectrum of a series of 10^5 samples is computed with `segment_length=8192`
- **THEN** it has 4097 frequencies, against 513 with the default

#### Scenario: Segment too short
- **WHEN** `segment_length=1` is given
- **THEN** an `AnalysisError` names `segment_length`

### Requirement: Phases have a mean rotation frequency
`rotation_number` of kind `'phase'` SHALL return, for every phase series of a trajectory or an array, the mean
frequency, the slope of the unwrapped phase against time fitted by least squares after a transient. It SHALL unwrap
every step into one period around an expected step, and SHALL take the period from the state, `2π` when the state
declares none, or a `period` setting.

#### Scenario: Phase slips of the Adler equation
- **WHEN** a user takes the rotation number of `difference.phi` of `AdlerEquationSystem` with detuning 2 and coupling
  1, run to 200
- **THEN** the mean frequency is within 1e-2 of `sqrt(3)`

#### Scenario: Locked phase
- **WHEN** the same system runs with detuning 0.5 and coupling 1
- **THEN** the mean frequency is within 1e-3 of 0

#### Scenario: Wrapped phase of a group
- **WHEN** a user takes the rotation number of `oscillators.theta` of `KuramotoSystem` with 50 oscillators at four
  times the critical coupling, after a transient of 50
- **THEN** it returns one frequency per oscillator, labelled `oscillators.theta[i]`, and at least 40 of them are
  within 1e-2 of their median

### Requirement: Maps have a winding number
`rotation_number` SHALL return the winding number of every series, its mean frequency divided by the period, in turns
per iteration for a map and per unit time for a flow, or the mean frequency divided by a `reference` frequency when
one is given.

#### Scenario: Rigid rotation
- **WHEN** a user takes the rotation number of `map.theta` of `CircleMapSystem` with `K = 0` and `Omega = 0.3`, run
  for 1000 iterations with `period=1`
- **THEN** the winding number is within 1e-9 of 0.3

#### Scenario: Mode locking
- **WHEN** a user takes the rotation number of the circle map with `K = 0.9` for `Omega = 0.1` and for `Omega = 0.5`,
  with `period=1` and the expected step `Omega`
- **THEN** the winding numbers are within 1e-3 of 0 and of 1/2

#### Scenario: Ratio to a drive
- **WHEN** a user takes the rotation number of a phase that turns at 1.5 radians per unit time with `reference=3`
- **THEN** the winding number is within 1e-6 of 0.5

### Requirement: Phase-plane angles have a mean rotation frequency
`rotation_number` of kind `'plane'` SHALL read a pair of series `(x, v)`, or one state and its derivative named by the
state alone, and SHALL measure the angle `atan2(-(v - v0), x - x0)` around a centre `(x0, v0)`, by default the time
mean of the pair, so a clockwise turn in the phase plane has a positive frequency. It SHALL return its mean frequency
and winding number as the kind `'phase'` does.

#### Scenario: Harmonic motion
- **WHEN** a user takes the rotation number of kind `'plane'` of the columns `cos(2 t)` and `-2 sin(2 t)` sampled
  every 0.01 up to 100
- **THEN** the mean frequency is within 1e-6 of 2

#### Scenario: Van der Pol limit cycle
- **WHEN** a user takes the rotation number of kind `'plane'` of `oscillator.x` of `VanDerPolSystem` with `mu = 0.1`
  and no force, after a transient of 100
- **THEN** it reads `oscillator.x` and `oscillator.x'`, and the mean frequency is within 1e-2 of 1

#### Scenario: Wrong number of series
- **WHEN** a user takes the rotation number of kind `'plane'` of three series
- **THEN** it raises `AnalysisError`, whose message says that the kind reads a pair `(x, v)` or one state with a
  derivative

### Requirement: Master stability function of a flow or a map
`lyapunov` of kind `'master-stability'` SHALL follow the orbit of one uncoupled copy of a flow or a map from its
initial state, with the tangent dynamics `J_g − α J_h` for every `α` of the setting `alphas`, re-orthonormalised by QR,
and SHALL return the largest transverse exponent per `α` in `exponents`, with the values of `α` in `alphas`.

#### Scenario: Identity coupling shifts the spectrum
- **WHEN** a user takes the master stability function of the Lorenz-63 system with `σ = 10`, `ρ = 28`, `β = 8/3`,
  the identity as `J_h`, and `alphas = [0, 1, 2]`
- **THEN** the exponents are within 0.05 of `0.906`, `-0.094`, and `-1.094`

#### Scenario: Rössler flow coupled through x
- **WHEN** a user takes the master stability function of `RosslerSystem` with `a = b = 0.2` and `c = 5.7`, coupled
  through `rossler.x`, for `alphas = [0, 1, 10]`, averaged over 300 time units after a transient of 50
- **THEN** the exponent at `α = 0` is within 0.03 of the largest Lyapunov exponent of the flow, the exponent at `α = 1`
  is below -0.2, and the exponent at `α = 10` is above 0.05

#### Scenario: Coupled maps
- **WHEN** a user takes the master stability function of the logistic map at `r = 4` with the function
  `coupling=lambda x: [[4 - 8 * x[0]]]`, the derivative of the map itself, as for a coupled map lattice, for
  `alphas = [0, 0.5]`
- **THEN** the exponents are within 0.01 of `ln 2` and of `ln 2 + ln 0.5`, which is 0

### Requirement: The coupling of the master stability function is a matrix, names, or a function
The setting `coupling` SHALL take `J_h` as a square matrix over the state components in the order of the state, as
the dotted names of the coupled components, which stand for a diagonal matrix with ones on those components, or as a
function of the state vector that returns the matrix. A matrix of another size SHALL raise `AnalysisError`, naming
the size it needs and the state components.

#### Scenario: Names and matrix agree
- **WHEN** a user takes the master stability function of `RosslerSystem` once with `coupling=['rossler.x']` and once
  with `coupling=np.diag([1, 0, 0])`
- **THEN** both give the same exponents within 1e-12

#### Scenario: Matrix of the wrong size
- **WHEN** a user gives a 2 by 2 coupling matrix for a flow of three components
- **THEN** it raises `AnalysisError`, whose message names the size 3 and the components `rossler.x`, `rossler.y`, and
  `rossler.z`

#### Scenario: Missing settings
- **WHEN** a user takes the kind `'master-stability'` without `coupling` or without `alphas`
- **THEN** it raises `AnalysisError`, whose message names the missing setting

### Requirement: A sweep of the master stability function compiles once
The kind `'master-stability'` SHALL compile the tangent dynamics of a system once, with `α` as a parameter, so that the
exponents of every `α` of a call reuse one compiled function.

#### Scenario: Many values of the coupling
- **WHEN** a user takes the master stability function of the Rössler flow for 50 values of `α`, after one call
- **THEN** the tangent dynamics compile once for the 50 values, and every exponent equals that of a call with that
  `α` alone within 1e-12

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

### Requirement: Winding number of an angle field along a ring
`defects` SHALL give, with `kind='winding'`, the winding of an array of angles of shape `(N,)` or `(frames, N)`, read
as values on a closed ring: one value per frame, the sum of the differences of neighbouring angles, each wrapped into
`[-period/2, period/2)`, with the last angle followed by the first, divided by a whole turn `2 pi`. The default kind
`'points'` SHALL keep the point defects of two-dimensional fields unchanged.

#### Scenario: One full turn
- **WHEN** `defects(-2 * np.pi * np.arange(64) / 64, period=2 * np.pi, kind='winding')` runs
- **THEN** the windings are `[-1]`

#### Scenario: Opposite pulses
- **WHEN** a ring of 128 angles holds one pulse of winding `+1` and one of winding `-1` and its winding is read
- **THEN** the windings are `[0]`

#### Scenario: Constant field
- **WHEN** the winding of a ring of 64 equal angles is read
- **THEN** the windings are `[0]`

#### Scenario: Twisted states of a recorded run
- **WHEN** the winding of an array of shape `(3, 50)` whose rows are the twisted states `2 pi q k / 50` for `q` of 0,
  2, and -3 is read with `period=2 * np.pi`
- **THEN** the windings are `[0, 2, -3]`

#### Scenario: Axes without head and tail
- **WHEN** the winding of a ring of axes that turn by half a turn around it is read with `period=np.pi`
- **THEN** the windings are `[0.5]`, the charge `defects` gives a `+1/2` point defect

#### Scenario: Points kind unchanged
- **WHEN** `defects` reads a two-dimensional field without `kind`
- **THEN** it returns the same positions and charges as before, and empty windings

### Requirement: Winding along a contour matches the enclosed charge
The winding of the angles of a two-dimensional field read in order along a closed contour of its sites SHALL equal
the sum of the charges that `defects` gives, with the same period, for the plaquettes inside the contour.

#### Scenario: Vortex inside a square contour
- **WHEN** the angles of a periodic field with one `+1` and one `-1` vortex are read along the border of a square
  that holds only the `+1` vortex
- **THEN** the winding is `1`, and along the border of a square that holds both vortices it is `0`

### Requirement: Defects take their kind settings in kind_params
`defects` SHALL take `kind` and `kind_params`, with the setting `periodic` of `'points'` in `kind_params`, `True` by
default, and SHALL NOT take `periodic` as a keyword of its own. The kind `'winding'` SHALL take no setting.

#### Scenario: Periodic setting of the points kind
- **WHEN** `defects` reads a two-dimensional field with `kind_params={'periodic': False}`
- **THEN** it returns the positions and charges that `periodic=False` gave before this change

#### Scenario: Setting the winding kind does not read
- **WHEN** `defects(np.zeros(8), kind='winding', kind_params={'periodic': False})` runs
- **THEN** it raises an `AnalysisError` that names `periodic`

### Requirement: Invalid input to the winding kind
`defects` with `kind='winding'` SHALL raise an `AnalysisError` that names the shape for an array of more than two
dimensions or with fewer than two angles per ring, and for a period that is not positive.

#### Scenario: Three-dimensional array
- **WHEN** `defects(np.zeros((2, 3, 4)), kind='winding')` runs
- **THEN** it raises an `AnalysisError` that names the shape `(2, 3, 4)`
