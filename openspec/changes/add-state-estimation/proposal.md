## Why

Most systems are seen only in part and through noise: a pendulum through the horizontal position of its bob, an
outbreak through reported cases, a climate through sparse stations, a neuron through its spikes. Estimating the hidden
state of such a system from its observations is filtering, smoothing, and data assimilation, a field of its own in the
references (Särkkä 2013, Cheng et al. 2303.10462). The library can simulate these systems and fit their parameters, but
it cannot track their states, forecast from the latest estimate, or give the likelihood of a stochastic system seen
through noise, which particle methods give and which the inference of stochastic epidemic and ecological models needs.

`add-learning-foundation` makes observed runs the data of systems, one run per `sample`, whose compared variables say
what a sensor sees, and the noise they were seen with the string option `noise` with `noise_params` of the function
that reads them. Those are already the measurement model of a filter, and the system already holds its process noise,
so state estimation needs one experiment and no new concept or class.

## What Changes

- New experiment `assimilate(system, data, *, method='ukf', method_params=None, noise='gaussian', noise_params=None,
  ...)` in `skcomplex.core.experiments`, which estimates the states of a system from one observed run, reading the
  compared variables of the data with the `noise` option as the measurement model and the noise laws of the system as
  the process noise. Methods `'kalman'`, `'ekf'`, `'ukf'`, `'enkf'`, and `'particle'`,
  with the settings of a method, such as `particles` or `ensemble`, in `method_params`, `smoother=True` for the Rauch-Tung-Striebel smoothers of the Gaussian filters and the backward simulation
  smoother of the particle filter. `augmented` names parameters appended to the state, for joint state and parameter
  estimation. Like every experiment it clones the system and prepares the clone once with the start and drive data of the run. It returns a
  frozen `AssimilationResult` with the filtered or smoothed trajectory, covariances or ensembles, innovations, the
  log-likelihood of the run, the estimates of augmented parameters, and `system`, a prepared clone that starts from the
  last estimate, so that `result.system.simulate(horizon=...)` forecasts from it.
- `calibrate` gains `method='pmmh'`, a new value of its string option `method` listed in `CalibrationMethodKind`,
  particle marginal Metropolis-Hastings, with `particles`, `noise`, and `noise_params` in `method_params`, whose
  likelihood is that of the particle filter, so stochastic systems seen through noise, jump laws included, are calibrated by their exact posterior.
- `forecast_skill` gains probabilistic scores of ensemble forecasts: the continuous ranked probability score and the
  coverage of central intervals.
- `PendulumSystem` gains the model parameter `noise`, the spectral density of a white noise on its angular
  acceleration, which its swing interaction states as a `NoiseLaw` on `bob.theta'`. It is the noisy pendulum of Särkkä
  (Example 3.7) that every filter of the book tracks.
- Dependencies: filterpy 2.0.0 and scoringrules 0.12.0 become runtime dependencies.

## Capabilities

### New Capabilities

- `state-estimation`: filters, smoothers, and joint state and parameter estimation of any system from observed runs.

### Modified Capabilities

- `experiments`: calibration by particle marginal Metropolis-Hastings.
- `trajectory-analysis`: probabilistic scores of ensemble forecasts.
- `model-library`: the noisy pendulum.

## Impact

- Core: a new module `core/experiments/_assimilation.py`, the method `'pmmh'` in `_calibration.py` and in
  `CalibrationMethodKind` of `core/enums.py`, and `core/analysis/_forecast_skill.py`, which `add-learning-foundation`
  adds.
- Systems: `physics/mechanics/_mechanics.py` gains the noise of the pendulum.
- Dependencies: `filterpy>=2.0.0` (2.0.0, released 2026-10-26) and `scoringrules>=0.11.0` (0.12.0, released
  2026-11-08, and 0.11.0 of 2026-06-06 as the lower bound).
- Docs: an assimilation section in the calibrate page of the user guide and gallery examples of the noisy pendulum
  tracked by every filter and of Lorenz-96 assimilated by the ensemble Kalman filter.
- Depends on `system-data-and-run-query` for the data of `prepare` and `simulate(horizon, data)`, and on
  `add-learning-foundation` for observed runs along `sample`, the `noise` option and its check, and `forecast_skill`.
  Filters stay the experiment `assimilate` rather than values of the `learning` option of `prepare`, which keeps
  `'run'` and `'nudging'`. The probabilistic
  scores also read the replicates of `identify` that `add-learning-bridges` adds, but do not need them.
