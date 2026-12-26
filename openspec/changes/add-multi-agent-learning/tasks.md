# Tasks

## 1. Training

- [ ] 1.1 Train every policy of a system on its own returns from shared rollouts with one optimizer state each, add
  `policy_returns` to `PolicyTrainingResult` and the return of every policy to its trajectory, and verify the
  returns-by-policy and one-policy scenarios in `tests/experiments/test_policy_training.py`
- [ ] 1.2 Add `centralised` with critics of the joint observation, and verify the critic-inputs scenario in
  `tests/experiments/test_policy_training.py`
- [ ] 1.3 Add `opponents`, `refresh`, and `league`, checked against the policies of the system, and verify the
  frozen-opponent and unknown-opponent scenarios in
  `tests/experiments/test_policy_training.py`

## 2. Probe

- [ ] 2.1 Add `LearningPrisonersDilemmaSystem` in `docs/examples/social/cooperation/plot_learning_prisoners_dilemma.py`,
  and verify the payoffs-of-the-paper scenario in the Checks cell of
  `docs/examples/social/cooperation/plot_learning_prisoners_dilemma.py`
- [ ] 2.2 Verify the naive-learners-defect scenario, marked slow
- [ ] 2.3 Show the learning of Foerster et al. (2018) in the gallery script
  `docs/examples/social/cooperation/plot_learning_prisoners_dilemma.py`, and verify the gallery build passes

## 3. Learning during a run

- [ ] 3.1 Add the rule `'epsilon-greedy'` and `epsilon` to `ChoiceInteraction` in
  `docs/examples/shared/general/agents.py`, and verify the share-of-the-best-option scenario as a check of the bandit
  script
- [ ] 3.2 Add `TemporalDifferenceInteraction` in `docs/examples/shared/general/agents.py` with the four rules,
  `rate='average'`, and the update laws without a schedule and the rule of the whole system with one, and verify the
  Q-learning-target, SARSA-target, sample-averages, and same-values scenarios as checks of the cliff walk script
- [ ] 3.3 Create the subfield `computer_science/reinforcement_learning`, approved on 2026-11-10, with its gallery folder
  and its `README.md`, and add `MultiArmedBanditSystem` in
  `docs/examples/computer_science/reinforcement_learning/plot_multi_armed_bandit.py`, and verify the
  greedy-and-epsilon-greedy-learners scenario, with a fast variant of 200 tasks, in the Checks cell of
  `docs/examples/computer_science/reinforcement_learning/plot_multi_armed_bandit.py`
- [ ] 3.4 Add `CliffWalkingSystem` in `docs/examples/computer_science/reinforcement_learning/plot_cliff_walking.py`, and
  verify the safe-and-optimal-paths scenario in the same Checks cell
- [ ] 3.5 Once the user has decided where the weights of an online policy live, add `online`, `learning_rate`, and
  `critic` to `PolicyInteraction` in `src/skcomplex/components/interactions/_policy.py`, with the `DynamicLaw` update of
  the weights after every decision, refuse online policies in `train_policy`, and verify the
  gradient-bandit-with-a-baseline, weights-as-a-trajectory, and online-policy-in-training scenarios in
  `tests/components/interactions/test_policy.py` and `tests/experiments/test_policy_training.py`
- [ ] 3.6 Show the examples of Sutton and Barto (2018) in the gallery scripts
  `docs/examples/computer_science/reinforcement_learning/plot_multi_armed_bandit.py`, which reproduces Figure 2.2, and
  `docs/examples/computer_science/reinforcement_learning/plot_cliff_walking.py`, and add to the learning prisoner's
  dilemma example two online policies on a random game measured by `lyapunov` after Galla and Farmer (1109.4250), and
  verify the gallery build passes

## 4. Documentation and checks

- [ ] 4.1 Document multi-agent training and learning during a run in the experiments page of the user guide with a
  runnable example
- [ ] 4.2 Run `nox` (formatting, checks, tests of the touched modules with the thread limits set to 1, and the strict
  docs build) and verify every session passes
