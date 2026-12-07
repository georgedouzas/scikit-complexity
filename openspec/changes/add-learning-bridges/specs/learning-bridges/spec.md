# Spec Delta

## Purpose

Lets a user run external agents on any system with a policy through Gymnasium and PettingZoo, and train policies of the
library on external environments.

## ADDED Requirements

### Requirement: Systems are Gymnasium environments
`make_environment(system)` of `skcomplex.core.systems` SHALL clone and prepare the system once and return a Gymnasium
environment whose spaces follow the keywords of its `PolicyInteraction`, which the external agent replaces, whose
`reset` starts a fresh run from a seed, and whose `step` sets the actions, advances one decision interval, and returns
the observation, the reward, and the terminated and truncated flags.

#### Scenario: Checker passes
- **WHEN** `gymnasium.utils.env_checker.check_env` runs on the environments made of `CartPoleSystem()` and of
  `SIRVaccinationSystem(policy=model)`
- **THEN** it passes for both

#### Scenario: Same seed, same episode
- **WHEN** an environment is reset twice with `seed=3` and stepped with the same actions
- **THEN** both episodes return equal observations and rewards

#### Scenario: No policy
- **WHEN** `make_environment` is called on a system without a `PolicyInteraction`
- **THEN** it raises `ValidationError` that names `make_environment` and `PolicyInteraction`

#### Scenario: Truncated at the horizon
- **WHEN** an environment made with `horizon=1.0` of a policy deciding every 0.02 is stepped
- **THEN** the 50th step returns `truncated` true unless the episode terminated before

### Requirement: Systems are PettingZoo environments
`make_parallel_environment(system)` of `skcomplex.core.systems` SHALL return a PettingZoo parallel environment with one
agent per `PolicyInteraction` of the system, or per member of a group bound to a policy, each with the spaces of the
keywords of its policy and its own reward.

#### Scenario: API test passes
- **WHEN** `pettingzoo.test.parallel_api_test` runs on a system of 4 learning agents bound to one policy
- **THEN** it passes, and the environment has 4 agents

### Requirement: External environments are systems
`GymnasiumSystem` and `PettingZooSystem` of `skcomplex.systems.general.environments` SHALL wrap an external environment
as a ready-made system whose actions are parameters of its stepping interaction, whose observations, rewards, and
flags are states changed by an update law, and whose `PolicyInteraction` holds the learned model given as `model`, so
`train_policy` trains it.

#### Scenario: Policy trained on Gymnasium's cart-pole
- **WHEN** `train_policy` with `'ppo'` trains the policy of `GymnasiumSystem('CartPole-v1', model=network)` for 200
  epochs with `random_state=0`
- **THEN** the mean return over 100 evaluation episodes is at least 475

#### Scenario: Not differentiable
- **WHEN** `train_policy` with `'pathwise'` is called on a `GymnasiumSystem`
- **THEN** it raises `ValidationError` that names the tag `differentiable`
