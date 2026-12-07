## Context

`add-learning-foundation` adds `PolicyInteraction`, whose plain keywords `observation`, `actions`, `reward`,
`terminal`, and `interval` make its system an environment, with no environment class, and the experiment
`train_policy` with `'reinforce'`, `'ppo'`, and `'pathwise'`, on the private Optax loop `_OptaxLoop` of
`GradientDescentSolver`. Rollouts run through the runner of `ensemble` with recorded draws, and `observe` reads their
trajectories as observed runs. Observed runs are the data of systems of `system-data-and-run-query`, an
`xarray.Dataset` or any type `as_dataset` reads, and that change routes the `data` of every experiment to `prepare`
and `simulate`. Its design names the
off-policy estimators as the work of this change. This change uses the names that `add-learning-foundation` settles on
and adds no concept of its own.

`PendulumSwingUpSystem` in `engineering/control/_control.py` is a ready-made `DynamicalSystem` whose rate law swings a
pendulum up with a bang-bang pivot acceleration of size `mu`, a value of its element. Every run in this change follows
the API of `system-data-and-run-query`: `system.prepare(data)` compiles once and takes the history, and
`system.simulate(horizon, data)` returns a `TrajectoryResult`.

## Goals / Non-Goals

**Goals:**
- Off-policy training for choices and for continuous actions, and offline training from logged runs, as methods of
  `train_policy`.
- One store of transitions, read from recorded runs or from observed runs alike.

**Non-Goals:**
- Prioritised replay, distributional Q-learning, and model-based methods. They can be added as options later.
- Off-policy evaluation with importance weights.

## Decisions

### Placement

| Component | Placement step | Where | Domains that use it |
| --- | --- | --- | --- |
| The methods `'dqn'`, `'sac'`, and `'fqi'` | 2, estimators of an experiment over any system | `core/experiments/_policy_training.py` | engineering (control), epidemiology and medicine (treatment logs), ecology (harvest logs), economics (logged decisions) |
| The temporal-difference gradient | 2, an estimator of the shared loop | `core/engine/solvers/_gradient_descent.py` | as above |
| The policy of the pendulum | 3, one system | `engineering/control/_control.py` | engineering |

### Transitions

- A transition is the observation at a decision, the recorded action draw, the reward over the interval, the
  observation at the next decision, and whether it was terminal. A private `_TransitionStore` of the module holds them
  as arrays with a ring buffer of size `buffer`, filled from rollouts with recorded draws or from `data`.
- **Logged runs are the data of the experiment.** `data` of `train_policy` keeps the meaning `system-data-and-run-query`
  gives the data of every experiment, the history of the system. Its variables over `episode` and `step`, one logged
  episode per value of `episode`, that hold the observation paths, the actions, and the reward of the policy are read
  into the store, NaN marking the steps after an episode ends. A keyword of its own for logged runs was rejected as a
  second place for data. The store is filled the same way from the trajectories of rollouts, through
  `TrajectoryResult.to_dataset()`, so data logged elsewhere and runs of the library train alike.
- Logged runs must observe the observation paths, the actions, and the reward of the policy, and the store raises
  `ValidationError` naming any missing path.

### Methods

- `'dqn'`: a categorical policy whose logits are the Q-values of `q_function`, acting epsilon-greedily with a linearly
  decaying epsilon during training. The loss is the Huber loss of the double Q target, with the target network updated
  by Polyak averaging. Optax runs the updates on batches drawn from the store.
- `'sac'`: the normal policy with a tanh squashing to the bounds, two Q-functions, and the entropy temperature tuned
  towards minus the action dimension, as in arXiv 1812.05905.
- `'fqi'`: iterations of fitting the Q-function to `r + discount * max Q(next)` on the logged transitions. A
  scikit-learn regressor refits with `fit`, an Equinox module trains for a few epochs of the shared loop per iteration.
  The policy of the result is greedy in the Q-function.
- Settings are keys of `method_params` in `METHOD_PARAMS`, as for the methods of `add-learning-foundation`:
  `q_function` (required) for every method, `buffer` for `'dqn'` and `'sac'`, and the epsilon schedule and Polyak rate
  for `'dqn'`. An unknown key raises `ValidationError` that names `train_policy`, the method, and the key.
- Every method returns the trained system with `q_function` in the result, and the policy of the system reads it.
- The Q-function is used inside the experiment. A scikit-learn regressor is fitted by the experiment, and no system or
  policy gains `fit` or `predict`.

### Pendulum policy

- `PendulumSwingUpSystem` gains the constructor parameter `policy`, `None` by default for its present behaviour, or the
  learned model of a `PolicyInteraction` whose keywords make the system an environment. The policy observes the cosine and sine of the angle and the angular velocity, acts
  on the pivot acceleration within `(-mu, mu)`, rewards `-(theta - pi)^2 - 0.1 * theta'^2 - 0.001 * u^2` wrapped to the
  nearest upright angle, and decides every 0.05. The energy-pumping controller of the system is the reference.
- The keywords are those `add-learning-foundation` gives every policy, with the pivot acceleration as the action and
  its bounds read from the allowed values of `mu`. With a policy, it sets the acceleration in place of the
  energy-pumping law, and without one the system runs as today. The reward is an observable of the system in both
  cases, so the reference controller is scored as the policy is.

## Risks / Trade-offs

- [Off-policy methods are sensitive to their settings] → The defaults follow the papers, tests check improvement on
  short runs, and the thresholds of the scenarios are slow tests.
- [Logged data that never visits a state cannot teach its value] → The user guide states the coverage needed by
  fitted Q iteration.

## Open Questions

- Should the store accept trajectories recorded by `GymnasiumSystem` of the bridges? It does by construction, since
  they record draws like any system.
