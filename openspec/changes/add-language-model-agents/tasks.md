## 1. Query records and the view

- [ ] 1.1 Add the frozen `QueryResult` in `src/skcomplex/core/engine/runtime/_queries.py`, with a docstring that lists
  its fields, export it from `skcomplex.core.engine.runtime`, and verify its doctest in
  `tests/core/engine/runtime/test_queries.py`
- [ ] 1.2 Add `query` to `SystemViewProtocol` in `src/skcomplex/core/components/types.py` and to `SystemView` in
  `src/skcomplex/core/engine/solvers/_mesa.py`, with call seeds from a generator spawned for queries, and verify the
  rule-that-asks, unknown-name, and other-draws-unchanged scenarios in `tests/core/engine/solvers/test_mesa.py`

## 2. Runs, records, and replay

- [ ] 2.1 Add `oracles` and `query_cache` to `BaseSystem.simulate(horizon=None, data=None, ...)` in
  `src/skcomplex/core/systems/_base.py` and pass them to the runtime, add the class variable `oracles` of ready-made
  systems and the private `_check_oracles`, which reads a dict of pairs `(respond, model)` or bare functions, and
  verify the missing-oracle, not-callable, and bare-function scenarios in `tests/core/systems/test_base.py`
- [ ] 2.2 Add the in-memory and SQLite caches keyed by the hash of the model, the request, and the seed, and
  verify the same-seed and cache-on-disk scenarios in `tests/core/engine/solvers/test_mesa.py`
- [ ] 2.3 Add `queries`, a tuple of `QueryResult`, to `TrajectoryResult` in
  `src/skcomplex/core/engine/runtime/_trajectories.py` and extend `replay` to serve recorded answers and to check
  requests, and verify the trajectory-without-queries, draws-and-queries, and
  replay-that-does-not-match scenarios in `tests/core/engine/runtime/test_trajectories.py` and
  `tests/core/systems/test_base.py`
- [ ] 2.4 Add `save_queries` and `load_queries` in `src/skcomplex/core/engine/runtime/_queries.py`, export them, and
  verify the replay-without-the-oracle scenario on a fake oracle and their doctests in
  `tests/core/engine/runtime/test_queries.py`
- [ ] 2.5 Document oracles, seeds, the cache, and replay in the agent section of the user guide with a runnable
  example on a fake oracle, and verify the markdown tests run it

## 3. Language-model recipes

- [ ] 3.1 Ask the maintainer to approve the subpackage `skcomplex.systems.general.language_models`, and record the
  answer in this design before any code is written
- [ ] 3.2 Add the optional extra `language-models` with `openai>=3.49.0` in `pyproject.toml` and the Project Profile,
  and verify `pdm install -G language-models` resolves
- [ ] 3.3 Add `chat_oracle` and `parse_options` with `import_extra`, and verify the extra-not-installed, missing-key,
  options, no-option, and no-credential scenarios with a fake client in the test module of
  `tests/systems/general/language_models/` that mirrors the source module

## 4. Probe systems

- [ ] 4.1 Add `LlmNamingGameSystem` in `src/skcomplex/systems/social/language/_llm_naming_game.py` with both players,
  committed agents, and the consensus observables, and verify the consensus, committed-minority, and prompt scenarios
  in `tests/systems/social/language/test_llm_naming_game.py`
- [ ] 4.2 Once `add-learning-foundation` is applied, give every probe the state, parameter, and observable that the
  keywords `observation`, `actions`, and `reward` of `PolicyInteraction` read, and add the learned player of the naming
  game, and verify the learned-players-reach-consensus scenario, marked slow
- [ ] 4.3 Add `LlmNetworkGrowthSystem` in `src/skcomplex/systems/mathematics/networks/_llm_network_growth.py`, and
  verify the preferential-player and request scenarios in
  `tests/systems/mathematics/networks/test_llm_network_growth.py`
- [ ] 4.4 Add `GroupGuessingGameSystem` in `src/skcomplex/systems/social/organizations/_group_guessing_game.py` with
  the three conditions, and verify the feedback-player and prompt scenarios in
  `tests/systems/social/organizations/test_group_guessing_game.py`
- [ ] 4.5 Add the inventory entries `llm_naming_game`, `llm_network_growth`, and `group_guessing_game` with sources
  2410.08948, 2312.06619, and 2510.05174, and the primitive `oracle-queries` with
  `change = "add-language-model-agents"`, and verify the inventory check passes
- [ ] 4.6 Record one run of each probe against a named model with `save_queries`, store the logs as labelled data
  files under `docs/examples/`, and add a gallery example of each probe that replays its log and compares it with the
  rule-based player, and verify the strict gallery build runs them without network access

## 5. Integration

- [ ] 5.1 Commit the work as conventional `feat` commits and verify `nox -s changelog` lists them
- [ ] 5.2 Run `nox` formatting, checks, tests of the touched modules, and the strict docs build, and fix every finding
