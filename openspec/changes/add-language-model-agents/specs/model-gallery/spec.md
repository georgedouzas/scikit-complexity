## ADDED Requirements

### Requirement: Naming game of language-model agents
The gallery SHALL provide `LlmNamingGameSystem` in `docs/examples/social/language` (Flint Ashery, Aiello, and
Baronchelli 2024, arXiv 2410.08948): pairs of agents drawn at random each name an option from a pool shuffled per
player, both gain a reward on a match and lose on a mismatch, every agent keeps a memory of its last `H` rounds, and
`committed` agents always name one option. The player SHALL be an oracle or the rule-based player that names the option
of largest summed reward in memory.

#### Scenario: Consensus of rule-based players
- **WHEN** the system runs with the rule-based player, no committed agents, and 20 seeds
- **THEN** in every run one name reaches a share of at least 0.9 within 1000 rounds

#### Scenario: Committed minority above the tipping size
- **WHEN** a population of rule-based players in consensus on one name receives committed agents of another name at a
  share of 0.4 of the population
- **THEN** the other name reaches a share of at least 0.9 within 2000 rounds

#### Scenario: Defaults of the paper
- **WHEN** a user builds the system with its defaults
- **THEN** it has 24 agents, a pool of 10 names, a memory of 5 rounds, the reward 100, and the penalty 50

#### Scenario: Prompt of the oracle player
- **WHEN** the oracle player of an agent with an empty memory is queried
- **THEN** the request holds the rules, the reward and the penalty, and the `W` names in an order that differs between
  two players of the same round for a seed

### Requirement: Learned players of the naming game
`LlmNamingGameSystem` SHALL take `player='learned'`, a `PolicyInteraction` bound to the agents with shared weights,
whose keywords `observation`, `actions`, and `reward` read the memory, the named option, and the payoff of a round, and
which `train_policy` trains.

#### Scenario: Learned players reach consensus
- **WHEN** the learned player, a policy shared by every agent over its memory, is trained by `train_policy` with
  `'reinforce'` and `random_state=0`, and the trained system runs with 20 seeds
- **THEN** in most runs one name reaches a share of at least 0.9 within 1000 rounds

### Requirement: Network growth by language-model agents
The gallery SHALL provide `LlmNetworkGrowthSystem` in `docs/examples/mathematics/networks` (De Marzo, Pietronero, and
Garcia 2023, arXiv 2312.06619): nodes with random names arrive one at a time and link to `m` existing nodes, chosen by
an oracle from the list of names, with or without their degrees, or by the preferential rule of Barabási and Albert.

#### Scenario: Preferential player
- **WHEN** the system grows 2000 nodes with `m = 2` and the preferential player
- **THEN** the exponent of the power-law fit of the degree distribution lies between 2.5 and 3.5

#### Scenario: Requests with and without degrees
- **WHEN** the oracle player is queried with `show_degrees=True` and with `False`
- **THEN** the first request lists every existing name with its degree and the second lists the names alone

### Requirement: Group guessing game
The gallery SHALL provide `GroupGuessingGameSystem` in `docs/examples/social/organizations` (Riedl 2025, arXiv
2510.05174): `N` agents guess integers in a range, the group hears whether the sum of the guesses is above, below, or
equal to a hidden target, and the game ends on a hit or after a number of rounds. The player SHALL be an oracle with the
prompts of the plain, persona, and theory-of-mind conditions, or the feedback player that moves its guess
by a noisy share of the signed error.

#### Scenario: Feedback players find the target
- **WHEN** ten feedback players play 200 games with targets drawn in the range of the paper
- **THEN** the share of games that hit the target within the round limit exceeds 0.5

#### Scenario: Prompts of the conditions
- **WHEN** the oracle player is queried in the persona condition and in the theory-of-mind condition
- **THEN** the first request holds the persona of the agent and the second asks the agent to reason about the others

### Requirement: Language models answer as oracles
`shared.general.language_models` SHALL provide `chat_oracle(model, ...)`, which returns the oracle pair
`(respond, model)` whose function sends the request with the call seed to an endpoint compatible with the OpenAI chat
API, reads the key from the environment variable it names, and returns the text of the reply. It SHALL sit behind the
optional extra `language-models`.

#### Scenario: Extra not installed
- **WHEN** a user calls `chat_oracle('gpt-4o-mini')` without the extra `language-models`
- **THEN** it raises `MissingExtraError`, whose message names the extra

#### Scenario: Missing key
- **WHEN** a user calls the oracle of `chat_oracle` with `api_key_variable='NO_SUCH_KEY'` unset
- **THEN** it raises `ValidationError`, whose message names `NO_SUCH_KEY` and not any value

### Requirement: Options are read from free text
`shared.general.language_models` SHALL provide `parse_options(answer, options, count)`, which returns the
first `count` options that appear in an answer as whole tokens.

#### Scenario: Options in free text
- **WHEN** a user parses the answer `'I will pick Q, since Q won before.'` with the options `('Q', 'M', 'X')`
- **THEN** `parse_options` returns `('Q',)`

#### Scenario: No option in the answer
- **WHEN** a user parses an answer that names none of the options
- **THEN** `parse_options` raises `ValidationError` that quotes the answer
