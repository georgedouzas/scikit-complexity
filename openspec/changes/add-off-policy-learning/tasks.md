# Tasks

## 0. Order

- [ ] 0.1 Check that `add-learning-foundation`, `system-data-and-run-query`, and `add-learning-bridges` are applied and
  archived, so `PolicyInteraction` with its keywords, observed runs along `episode` and `step`, `train_policy`, and
  `PolicyTrainingResult` exist, and stop if they are not

## 1. Transitions

- [ ] 1.1 Add the private store of transitions in `src/skcomplex/experiments/_policy_training.py`, filled from
  rollouts with recorded draws, read through `TrajectoryResult.to_dataset()`, and from the logged episodes of `data`
  over `episode` and `step`, and verify the missing-reward scenario and a round trip of
  recorded transitions in `tests/experiments/test_policy_training.py`
- [ ] 1.2 Add the temporal-difference gradient to the shared loop of `GradientDescentSolver`, and verify it on a
  two-state chain with known action values in `tests/engine/solvers/test_gradient_descent.py`

## 2. Methods

- [ ] 2.1 Add `'dqn'` with epsilon-greedy acting, the target network, and double Q targets, and verify the
  continuous-actions-refused scenario and the cart-pole scenario, marked slow
- [ ] 2.2 Add `'sac'` with the squashed normal policy, two Q-functions, and the tuned temperature
- [ ] 2.3 Add `'fqi'` on the logged episodes of `data` with scikit-learn regressors and Equinox modules, and verify the
  logs-of-a-random-policy
  scenario
- [ ] 2.4 Add `q_function` to `PolicyTrainingResult`, and verify it is `None` for on-policy methods

## 3. Pendulum

- [ ] 3.1 Add the constructor parameter `policy` and the reward observable to `PendulumSwingUpSystem` in
  `docs/examples/engineering/control/plot_pendulum_swing_up.py`, and verify the reference-controller and
  default-behaviour-kept scenarios in the Checks cell of `docs/examples/engineering/control/plot_pendulum_swing_up.py`
- [ ] 3.2 Verify the pendulum-swung-up scenario with `'sac'`, and add the gallery example
  `docs/examples/engineering/control/plot_pendulum_soft_actor_critic.py` that compares the learned policy with the
  energy-pumping controller, and verify the gallery build runs it

## 4. Documentation and checks

- [ ] 4.1 Document off-policy and offline training in the experiments page of the user guide with a runnable example of
  fitted Q iteration
- [ ] 4.2 Run `nox` (formatting, checks, tests of the touched modules with the thread limits set to 1, and the strict
  docs build) and verify every session passes
