## Why

`add-learning-foundation` trains policies on-policy: every update needs fresh rollouts of the current policy. Many
systems are costly to run, and many problems come with data logged under another policy, such as recorded
interventions, harvests, or treatments. Off-policy methods learn from stored transitions, reuse every run many times,
and learn from logs alone. The foundation already designs them as one more estimator of its shared loop, reading
transitions from recorded runs, so this change adds the estimators and no concept.

## What Changes

- The experiment `train_policy` gains the methods `'dqn'`, Q-learning with a replay store, a target network, and
  double Q-learning (Mnih et al. 2015, van Hasselt et al. 2016), for choices, and `'sac'`, soft actor-critic with two
  Q-functions and a tuned temperature (Haarnoja et al. 2018, arXiv 1812.05905), for continuous actions.
- `train_policy` reads logged episodes from its `data`, the data of systems that `system-data-and-run-query` routes to
  every experiment, as observed runs over `episode` and `step` that hold the observation, the action, and the reward
  of its policy, and gains `'fqi'`, fitted Q iteration from that data alone (Ernst, Geurts, and Wehenkel 2005), with a scikit-learn
  regressor or an Equinox module as the Q-function. The regressor is used inside the experiment. No system gains `fit`
  or `predict`.
- The new methods take their settings as keys of `method_params`, as every method of `train_policy` does:
  `q_function`, the learned function of the action values, for all three, and `buffer`, the size of the store, for
  `'dqn'` and `'sac'`. No keyword of `train_policy` is added.
- `PolicyTrainingResult` gains `q_function`, the trained action values, `None` for on-policy methods.
- Probes: `CartPoleSystem` of `add-learning-foundation` with `'dqn'`, and the existing `PendulumSwingUpSystem` with
  `'sac'`, compared with the energy-pumping controller of Åström and Furuta (2000) that the system already runs.
  `PendulumSwingUpSystem` gains the constructor parameter `policy`, the learned model of a `PolicyInteraction` that
  sets its pivot acceleration, `None` by default for its present behaviour, as `add-learning-bridges` gives
  `SIRVaccinationSystem`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `reinforcement-learning`: off-policy and offline training of policies. The capability is added by
  `add-learning-foundation`, so this change applies after it.
- `model-library`: the pendulum swing-up system with a policy of a continuous pivot acceleration.

## Impact

- Core: `core/experiments/_policy_training.py` of `add-learning-foundation`, the store of transitions as a private
  class of that module, and the temporal-difference gradient on the shared loop of
  `core/engine/solvers/_gradient_descent.py`.
- Systems: `PendulumSwingUpSystem` of `engineering/control/_control.py` gains the parameter `policy`.
- No new dependency.
- Docs: the experiments page of the user guide and a gallery example of the pendulum swung up by soft actor-critic.
- Depends on `add-learning-foundation`, whose `PolicyInteraction` and its keywords, observed runs, `train_policy`, and
  `PolicyTrainingResult` it extends, and on `system-data-and-run-query`, whose `data` of experiments it reads. After `add-learning-bridges`, whose
  Gymnasium environments it does not need but whose agreement test of the cart-pole it reuses as a reference.
