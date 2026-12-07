## MODIFIED Requirements

### Requirement: Ready-made systems are classes
Every ready-made system SHALL be a class on `BaseSystem`, or on a general system of `skcomplex.systems.general`, in the
module of its subfield. It SHALL take its model parameters and settings as constructor arguments, with no `until` or
`dt` and no setting as a class attribute, and SHALL give its tuned horizon as the private class attribute `_horizon`,
its topics as `_topics`, and its references in its docstring. `all_systems()` SHALL find every such class and no
general system.

#### Scenario: Browse the catalog
- **WHEN** a user calls `all_systems(field='biology')` or `all_systems(field='biology/ecology')`
- **THEN** the result holds the name and class of every system of that field or subfield, each class gives its field
  through `get_field()`, and its docstring lists its references in a References section, as scikit-learn keeps
  references in docstrings

#### Scenario: General systems are bases, not entries
- **WHEN** a ready-made system derives from `ReactionNetworkSystem`, `DynamicalSystem`, `NetworkDynamicalSystem`,
  `ReactionDiffusionSystem`, or `StockFlowSystem` of `skcomplex.systems.general`
- **THEN** `all_systems()` lists the ready-made system and none of those general systems

#### Scenario: Settings are constructor arguments
- **WHEN** a reviewer reads a ready-made system class
- **THEN** its constructor takes `observables`, `invariants`, and `random_state`, which `simulate` reads, it takes no
  `until` or `dt`, and no class attribute holds a setting, while `_horizon` holds only its tuned default horizon

#### Scenario: Create by name
- **WHEN** a user builds `LotkaVolterraSystem(a=0.2)`, imported from `skcomplex.systems.biology.ecology`
- **THEN** the result is a system that `simulate` runs like the same system built from its components, to the tuned
  horizon its class keeps in `_horizon`

#### Scenario: Behaviour kept across the move
- **WHEN** a ready-made system that tuned `until=20.0` and `dt=0.1` before this change is simulated with no arguments
  after it
- **THEN** its frames are the times 0, 0.1, ..., 20, and the trajectory equals the one before this change on a fixed
  seed

### Requirement: Substitution fractals
The library SHALL provide the Koch curve as an L-system with a turtle, the Cantor set as a segment substitution, and
the Sierpiński triangle and carpet as polygon substitutions, as system classes whose generations are the
simulation's steps (Thurner et al. 2018 §3.5.2, Trzaska 2023 §3.5).

#### Scenario: Koch curve
- **WHEN** `KochCurveSystem().prepare().simulate(horizon=5)` is called
- **THEN** the word at the last frame has 1024 symbols `F`, the curve's total length is `(4/3)^5` within 1e-12, and
  the box-counting dimension of its raster at resolution 2048, over boxes of 16 to 256 cells, is
  `log 4 / log 3 ≈ 1.262` within 0.05

#### Scenario: Cantor set
- **WHEN** `CantorSetSystem().prepare().simulate(horizon=8)` is called
- **THEN** `trajectory['cantor.size']` is `2^n` at generation `n`, and the total length is `(2/3)^n` within 1e-12 at
  every frame

#### Scenario: Sierpiński carpet
- **WHEN** `SierpinskiSubstitutionSystem(shape='carpet').prepare().simulate(horizon=4)` is called
- **THEN** the patch holds 4096 squares and their area is `(8/9)^4` of the unit square within 1e-12

#### Scenario: Gallery analysis
- **WHEN** the gallery example of any of the three systems runs
- **THEN** its analysis figure plots the log measure against the generation with the exact line, and the log box count
  against the log box size with the slope of the similarity dimension

### Requirement: Elman simple recurrent network
The library SHALL provide Elman's simple recurrent network (Gros 2015 §10.5.1, Eq. 10.18, and Elman 1990) as a
system class under discrete time in epochs. It SHALL nest the discrete map
`s(t) = σ(A s(t-1) + D x(t) + b)`, `y(t) = σ(W s(t) + c)` with adaptive shaped parameters, and train it with a
`GradientDescentSolver` on the squared error of predicting the next input, on the data of `prepare`, by default
Elman's temporal XOR stream.

#### Scenario: Temporal XOR
- **WHEN** `ElmanNetworkSystem(random_state=0).prepare().simulate(horizon=200)` trains 4 hidden units with Adam on a
  stream of 3000 bits
- **THEN** after 200 epochs the metric `xor_error`, the mean squared error of the predictions of every third bit, is
  below 0.05, the metric `random_error` of the predictions of the other bits stays above 0.2, and
  `solver/loss` at the last frame is below its value at frame 0

#### Scenario: Elman's original rule
- **WHEN** `ElmanNetworkSystem` is created with `truncation=1`
- **THEN** it trains with the previous hidden states as constant context inputs, and `xor_error` still falls below
  `random_error` within 500 epochs

#### Scenario: Gallery example of the Elman network
- **WHEN** the gallery runs `docs/examples/computer_science/neural_networks/plot_elman_network.py`
- **THEN** it records at most 300 frames, its thumbnail is the time series view of the loss and the two metrics, in
  which `xor_error` falls toward 0 while `random_error` stays near 0.25, and below the screenshot a Matplotlib figure
  shows the mean squared prediction error at each position of the bit triple before and after training, with the
  third position alone near 0 after training

#### Scenario: Training data of the user
- **WHEN** `ElmanNetworkSystem().prepare(data)` is given its own inputs and targets over `sample` and `step`
- **THEN** the network trains on that data instead of the temporal XOR stream
