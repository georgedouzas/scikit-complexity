# Design

## Context

Analyses in `src/skcomplex/core/analysis/` are functions that return a frozen `*Result` and declare `TAGS` as an
`AnalysisTags`. Series are read by `_read_samples` in `_base.py`, which accepts a trajectory, an array, or several runs.
`sweep` and `ensemble` in `core/experiments` return dicts of scores, one entry per run, as `cross_validate` does, and
keep no trajectory. A system is prepared and simulated with `system.prepare(data).simulate(horizon, data)`, which
returns a `TrajectoryResult`. `early_warning` lives in `systems/physics/climate/_early_warning.py`
and reads `rolling` from the core. The continuous normal forms are in
`systems/mathematics/dynamical_systems/_normal_forms.py`, `RampedStochasticFoldSystem` in
`systems/physics/climate/_tipping_types.py`, `StommelSystem` in `systems/physics/oceanography/_thermohaline.py`, and
`IsingSystem` in `systems/physics/statistical_mechanics/_spins.py`. jax and optax are runtime dependencies.

`add-learning-foundation` is a prerequisite. It adds Equinox as a runtime dependency, observed runs as the data of systems,
an `xarray.Dataset` or any type `as_dataset` reads with one run per `sample`, irregular times per run as NaN, and
conditions as variables without `time`, `observe`, which samples a trajectory or a list of trajectories at given or
random times and returns observed runs, `split_runs`, and the private `_OptaxLoop`, the one training loop of the
library, with validation and early stopping. `observe` reads no experiment result, so training libraries are lists of
trajectories of prepared clones.

## Goals / Non-Goals

**Goals:**

- One classifier function for bifurcation type, tipping, and tipping probability, since the three papers differ only
  in their labels and inputs.
- One indicator function for the three indicators of 2311.10710 with their Fisher bounds.
- Training libraries built from the trajectories of systems, observed with `observe`, not from a generator inside the
  core.

**Non-Goals:**

- The trained ewstools models, which need TensorFlow.
- Estimator classes with `fit` and `predict`. Reuse goes through the `classifier` setting. The library adds no
  scikit-learn adapter classes, as `add-learning-foundation` records.
- The quantum Fisher information and transitions in more than one parameter.
- Moving `early_warning` into the core.

## Decisions

- **Modules.** `core/analysis/_transition_classifier.py` holds `TransitionClassifierResult` and
  `transition_classifier`. `core/analysis/_phase_indicator.py` holds `PhaseIndicatorResult` and `phase_indicator`. Both
  are exported from `skcomplex.core.analysis` and declare `AnalysisTags(DataKind.SERIES)`. A new package for learned
  analyses was considered and rejected, since every analysis module is flat in `core/analysis`.
- **Signature of the classifier.**
  `transition_classifier(source, *, training=None, labels=None, classifier=None, variables=None, times=None,
  model='cnn_lstm', length=500, censor=True, validation=0.1, epochs=200, patience=None, random_state=None,
  output=None)`. `source` and `training` are anything `_read_samples` reads, a list of trajectories, or observed runs,
  the data of systems along `sample`, whose `output` variable gives the series of every run. `labels` is a sequence of
  one label per training run, or the name of a variable without `time` of the observed runs, such as `kind`, which
  holds the label of every sample. The validation series are held out with `split_runs(kind='runs')`.
  The result holds `classes`, `probabilities` (series by classes), `prediction`, `training_accuracy`,
  `validation_accuracy`, `losses`, `validation_losses`, `brier` (NaN unless the labels are binary), and `classifier`.
- **Preprocessing.** Every training series is censored to a random window of length drawn in `[length / 10, length]`,
  normalised by its mean absolute value, and padded with zeros at the start to `length`, as in 2303.09669. Series to
  classify are normalised and padded the same way, without censoring. With `times`, or with observed runs whose times are
  uneven, the gaps between samples form a second channel, which is how 2407.18693 handles irregular sampling. Without
  them the gaps channel is omitted. Irregular training libraries come from `observe` with random times per run.
- **Models.** `'cnn_lstm'` is a small equinox module: `eqx.nn.Conv1d` with max pooling, two `eqx.nn.LSTMCell` layers
  scanned with `jax.lax.scan`, dropout, and `eqx.nn.Linear`. It is trained on the shared `_OptaxLoop` of
  `add-learning-foundation` with Adam on the softmax cross entropy in mini-batches, with keys split from
  `random_state`, and stops early on the validation loss with `patience`. A scikit-learn classifier is cloned and fitted on the
  flattened padded windows. The private class `_SequenceClassifier` wraps both behind `predict_proba`, so `classifier`
  in the result is reused the same way. Writing the network in flax was rejected because flax is not a dependency and
  Equinox is the network library of the foundation.
- **Labels for tipping.** Labels are given by the user. The gallery and tests label rate-induced tipping by whether the
  final state lies in the other basin, read with `basin_stability` or a threshold on the last value, and label
  bifurcation types by `kind`: the library is the list of trajectories of clones of `DiscreteNormalFormSystem`, one per
  kind and seed, read by `observe`, with `kind` added as a variable without `time` of every sample. A reader of the
  results of `sweep` was rejected, since `sweep` returns scores and `skcomplex.core.data` reads no experiment result.
- **Signature of the indicator.** `phase_indicator(source, *, parameter=None, output=None, parameters=None,
  kind='confusion', model=None, width=1, warmup=0, random_state=None)`. With observed runs, the samples at a
  parameter value are the frames after `warmup` of the `output` variable of all runs whose variable without `time`
  named by `parameter` holds that value, such as the runs of an `IsingSystem` at every temperature observed into one
  dataset. With an array of shape (values, samples, ...) the values come from `parameters`. The default model is a
  scikit-learn `LogisticRegression` for the classifying kinds and `Ridge` for the prediction kind, on flattened samples.
  `width` is the number `l` of neighbouring values on each side of the confusion bipartition. The result holds
  `parameters`, `indicator`, `critical`, `fisher_bound`, and `model`. Derivatives along the parameter are central
  differences with `numpy.gradient`.
- **Fisher bound.** `fisher_bound` is the square of the bound on the square root of the Fisher information: `I1 / σ`
  for the supervised kind, `2 I2 / Δγ` for the confusion kind with `width=1`, and `I3` for the prediction kind. For a
  wider bipartition the confusion bound uses the distance between the means of the two sets.
- **Systems.** `DiscreteNormalFormSystem` goes in its own module `_discrete_normal_forms.py` of
  `mathematics/dynamical_systems`, with `kind`, `mu`, `ramp` (start and end, or `None` for a fixed parameter), `sigma`,
  `degree` of the random higher-order terms, and `random_state`, the seed of those terms, which is a model parameter
  and not the seed of a run. `FoxCardiacAlternansSystem` goes in
  `biology/physiology/_fox_alternans.py` and `WesterhoffBusinessCycleSystem` in
  `economics/macroeconomics/_westerhoff_cycle.py`. Each is a ready-made system whose `_prepare` sets `system_`, a
  `System` of one `Element` and one interaction that states `UpdateLaw` values, so its time is discrete without a
  setting. The noise is drawn in the law with `normal` of `skcomplex.core.components.laws.utils`, and the ramp is a
  function of the time `t` that the interaction reads, as `RampedFoldInteraction` of `RampedStochasticFoldSystem`
  writes its ramp. The Westerhoff map reads the previous income as the past value `y(t=t - 1)`, recorded as
  `'economy.y[-1]'`, so no second state is written.
- **Placement.** Both functions are analyses that read series by their tags, step 2 of the placement rule, in
  `skcomplex.core.analysis`. Domains: climate and oceanography (tipping), ecology (regime shifts), physiology (cardiac
  alternans), economics (business cycles), statistical physics (phase transitions). The three systems are one system
  each, step 3, in their subfields.

- **Rolling indicators.** `rolling` gains `'kurtosis'` (the standardised fourth moment, 3 for Gaussian windows),
  `'return-rate'` (`1 / a1` of the least squares AR(1) fit of the window), `'standard-deviation'`, and
  `'coefficient-of-variation'`, the indicators of Dakos et al. (2012, `references/papers/Dakos et al. - 2012 - Methods
  for Detecting Early Warnings of Critical Transitions.pdf`, Table 1). `bandwidth`, in units of time, subtracts the
  Gaussian kernel smoothing of the whole series before the windows, as that paper filters its records, and is
  independent of `detrend`, the linear trend of every window. Both are kinds and settings of an existing analysis of
  the core, step 2, used by climate, ecology, physiology, finance, and the learned classifiers here. SciPy's
  `ndimage.gaussian_filter1d` and `stats.kurtosis` compute them, so no dependency is added.

## Risks / Trade-offs

- [Training time in tests] → Tests use a few hundred short runs, a scikit-learn model or a few epochs of the CNN-LSTM,
  and mark the full CNN-LSTM probe of the Fox and Westerhoff scenarios as slow. The gallery example trains a small
  library.
- [Classifier accuracy depends on the library size] → Scenarios ask for the most probable class in most runs, not for
  the accuracies of the papers, and the user guide states the library sizes of the papers.
- [Nondeterminism of JAX on some platforms] → Training runs on the CPU in double precision with fixed keys, and the
  reproducibility test compares within a tolerance of 1e-10.
- [Confusion indicator cost] → It trains one classifier per parameter value. The default model is a linear one, and
  `width` keeps each task small.
