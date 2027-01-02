## Context

`add-learning-foundation` adds `PolicyInteraction`, whose plain keywords `observation`, `actions`, `reward`, `terminal`,
and `interval` read its system as an environment, with no environment class, and `train_policy`, which finds every
policy of a system by type and returns a frozen `PolicyTrainingResult`. A policy bound to a group acts for every member
with shared weights. `add-off-policy-learning` adds `'dqn'`, `'sac'`, and `'fqi'`. `add-learning-bridges` exposes
several policies as the agents of a PettingZoo environment. `PrisonersDilemmaTournamentSystem` in
`social/cooperation/_tournaments.py` plays fixed strategies of Axelrod's tournaments. `ChoiceInteraction` of
`shared.general.agents` draws an option by the rules `'logit'`, `'metropolis'`, `'fermi'`, and `'best'`, and sets
symbolic update laws without a `schedule` and one rule of the whole system, `DynamicLaw(target=s, update=rule)`, with
one. `PayoffLearningInteraction` of `shared/economics/learning` follows the same pattern.

Every part follows the current API. Interactions own the constants of the relation and set their laws in `laws_` from
`_prepare`. Laws are a `DynamicLaw` or a `StaticLaw`, and the engine keys only on the kinds of their fields. A system is
prepared once and simulated many times, and experiments are functions.

## Goals / Non-Goals

**Goals:**
- Several learners in one system, each with its own reward, trained together.
- Learners whose learning is part of the run: tabular temporal difference learners as a recipe, and policies that
  learn at every decision.
- Centralised training with decentralised acting, and self-play.
- A probe with a published outcome.

**Non-Goals:**
- Learning with opponent learning awareness (LOLA), which differentiates through the update of the other learner. It
  can follow as a method once independent learners exist.
- Communication channels between agents. A message is an action that another policy observes, so it needs no new
  component.

## Decisions

### Placement

| Component | Placement step | Where | Domains that use it |
| --- | --- | --- | --- |
| Independent learners, `centralised`, `opponents` | 2, options of an experiment over any system | `experiments/_policy_training.py` | social systems (games, norms), economics (markets of learning traders), ecology (foraging and predator and prey learning), computer science (games) |
| `LearningPrisonersDilemmaSystem` | 3, one system | `social/cooperation/_learning_dilemma.py` | social |
| `online` of `PolicyInteraction` | 2, an option of a core interaction that states one more `DynamicLaw` update, so the engine sees only a law kind | `components/interactions/_policy.py` | economics (traders that learn while trading), social systems (norms), ecology (foraging), neuroscience (learning animals), computer science (games) |
| `TemporalDifferenceInteraction` | 3, a recipe of core update laws and rules used by several fields | `shared.general.agents`, existing | economics (learning traders and firms), social systems (norms and conventions), neuroscience (dopamine prediction errors, Sutton and Barto ch. 15), ecology (foraging), computer science (games) |
| `'epsilon-greedy'` of `ChoiceInteraction` | 3, a rule of an existing recipe | `shared/general/agents.py` | as above |
| `MultiArmedBanditSystem`, `CliffWalkingSystem` | 3, one system each | `computer_science/reinforcement_learning/_reinforcement_tasks.py` | computer science |

### Independent learners

- Every `PolicyInteraction` of the system is a learner with its own keywords `observation`, `actions`, and `reward`.
  One rollout records the draws of every policy, and each policy gets the gradient of its own returns from the shared
  loop of `add-learning-foundation`. The optimizer state is kept per policy, in a private record of
  `_policy_training.py`.
- `PolicyTrainingResult` gains one field, `policy_returns`, a dict from the label of every policy to its mean return
  per epoch, filled for one policy too, so the field has one shape. `returns` stays the mean over the policies, and
  the `trajectory` of the training records the return of every policy as one more series. A `returns` whose type
  changes with the number of policies was rejected as two shapes of one field.
- A policy bound to a group stays one learner with shared weights, its return being the mean over members.

### Centralised critics

- With `centralised=True` and `'ppo'`, the critic of every policy reads the concatenated observations of all policies
  at the decision, and acting stays decentralised. `train_policy` refuses `centralised=True` with another method,
  naming `centralised` and the method.

### Self-play

- `opponents` is a plain dict from a policy label to the label of the policy whose frozen copy it plays, refreshed
  every `refresh` epochs from a league of past weights drawn uniformly, and `league`, the number of past weights kept.
  `train_policy` checks both labels against the policies of the system with an error that names `opponents` and the
  label. No class holds an opponent or a league.

### Temporal difference learners

- `TemporalDifferenceInteraction(label, *, target, values, observation, action, reward, rule='q-learning', rate=0.1,
discount=0.9, schedule=None)`. `target` is the label of the group of learners. `values` names a value of every member
shaped as a table of action values, with one row per observed state and one column per action, or one row for a
stateless learner. `observation` and `action` name integer values of the member. Without a `schedule`, `reward` is a
function of the namespace that returns an expression, and the interaction sets one `DynamicLaw` update of `values`. With
a `schedule`, such as `'synchronous'`, `reward(agent, system)` is a callable, and the interaction sets one rule of the
whole system, `DynamicLaw(target=s, update=rule)`, that walks the agents in that order, as `ChoiceInteraction` and
`PayoffLearningInteraction` do.
- After every step it moves the value of the last observation and action towards the target at the rate: `r + discount
  max_a Q(s', a)` for `'q-learning'`, `r + discount Q(s', a')` for `'sarsa'`, the expectation under the choice
  probabilities for `'expected-sarsa'`, and `r + discount V(s')` for `'values'`, TD(0) of state values (Sutton and
  Barto 6.1 to 6.6). `discount=0` with one row is the sample average learner of a bandit when the rate is `1 / n`, which
  `rate='average'` gives.
- The choice is `ChoiceInteraction` with the utility of option `k` read from the row of the observed state, so choice
  and learning stay two components, as payoff learning and choice already are. `ChoiceInteraction` gains the rule
  `'epsilon-greedy'`: the best option, ties broken as `ties` says, with probability `1 - epsilon`, and a uniform draw
  otherwise.
- `PayoffLearningInteraction` of `shared/economics/learning` is the stateless case with payoffs of every option. It
  stays where it is, since moving it is a package move that needs the maintainer's approval and nobody asked for it.
- No library: the updates are update laws on NumPy values.

### Online policies

- `PolicyInteraction(..., online=False, learning_rate=0.01, critic=None)`. With `online=True` the policy states one more
  law, a `DynamicLaw` update of its weights at every decision, which applies one gradient step after the reward of the
  decision is known: the one-step actor-critic of Sutton and Barto (13.5) when `critic` is an Equinox module of the
  observation, updated by its own TD error, and otherwise the reward minus a running mean baseline times the score of
  the action, the gradient bandit of Sutton and Barto (2.8). The engine sees an update law and needs no support of its
  own for the policy.
- A value that some law changes is a state, and states belong to elements. Online weights therefore cannot stay a
  constant of the interaction. The design proposes that an online policy keeps its weights, and the weights of its
  critic, as values of the element its label argument `target` names, under names the policy gives, so the trajectory
  records them at every frame and the run is the learning. This placement needs the user's decision, see Open Questions.
- A policy bound to a group updates its shared weights from the mean of the members' steps, the collective
  reinforcement learning of Sutton and Barto (15.10).
- Galla and Farmer (1109.4250) read the strategies of two learners as a dynamical system with Lyapunov exponents. With
  online policies the weights of two learners in one system are such a trajectory, and the gallery example of two
  online policies on a random game measures it with `lyapunov`.
- `train_policy` refuses a system with an online policy, since its weights change during the rollouts, and names
  `online`.

### Probe

- `LearningPrisonersDilemmaSystem(learners='policy', memory=1, discount=0.96, random_state=None)` holds two players
  whose
  action is cooperate or defect, observing the last joint action, with the payoffs `(-1, -1)`, `(-3, 0)`, `(0, -3)`,
  and `(-2, -2)` of Foerster et al. (2018). Each player is a `PolicyInteraction` with its own reward. The reference
  value is the outcome of naive learners in that paper: mutual defection, near `-2` per step.

### Probes of learning during a run

- `MultiArmedBanditSystem(arms=10, mean=0.0, learner='values', random_state=None)`, with the private `_horizon` of
  1000 steps of `system-data-and-run-query`, draws the true values of the arms from a
  normal distribution of the given mean and unit variance, and rewards of unit variance, the 10-armed testbed of
  Sutton and Barto (sect. 2.3), with one learner holding a `TemporalDifferenceInteraction` and a `ChoiceInteraction`,
  or an online policy with `learner='policy'`. The 2000 tasks of the reference are runs of
  `ensemble` over seeds, whose scorers, functions of a trajectory, give the reward and the share of optimal actions of
  every run in the dict of scores that `ensemble` returns. The
  reference values, checked in
  `references/textbooks/Sutton and Barto - 2018 - Reinforcement Learning An Introduction.pdf` (pp. 29 and 30, Figure
  2.2), are averages of 2000 runs of 1000 steps: the greedy learner reaches a reward of about 1 per step against the
  best possible of about 1.54, and finds the best arm in about one third of the tasks, and epsilon 0.1 never picks the
  best arm more than 91% of the time, the bound `1 - 0.1 + 0.1 / 10`. Figure 2.5 shows that a gradient bandit with a
  baseline beats one without when the true values are near +4, with no numbers in the text, so that check is relative.
- `CliffWalkingSystem(rule='sarsa', epsilon=0.1, random_state=None)` is the 4 by 12 gridworld of Example 6.6, with
  reward -1 per move and -100 for the cliff, which sends the agent back to the start. The book reports that
  Q-learning learns the optimal path along the edge of the cliff and SARSA the safer path, and that SARSA earns more
  per episode online with epsilon 0.1.
- Both live in the new subfield `computer_science/reinforcement_learning`, approved by the user on 2026-11-10, since
  they are benchmarks of reinforcement learning. Later reinforcement learning probes join them there.

## Risks / Trade-offs

- [Online gradients make runs depend on the order of decisions of a group] → The update uses the mean of the members'
  steps, which does not depend on their order.
- [The testbed needs 2000 runs of 1000 steps] → The full reference is a slow test and the gallery example, and the fast
  test uses 200 runs with a looser tolerance.

- [Independent learners do not converge in general] → The scenarios check the published outcome, and the user guide
  states that non-stationarity is the subject, not a defect.
- [Self-play leagues grow memory] → The league keeps a bounded number of past weights.

## Open Questions

- Where do the weights of an online policy live? They change during a run, so by the current API they are states, and
  states belong to elements, while the weights of an offline policy are constants of the interaction. The design
  proposes values of the element the policy's label argument names. The alternative is to keep them as states of the
  interaction itself, which the API allows since interactions are systems.
- Should LOLA be a method of `train_policy` in a later change? It needs gradients through the update of the opponent,
  which the shared loop can give for differentiable policies.
