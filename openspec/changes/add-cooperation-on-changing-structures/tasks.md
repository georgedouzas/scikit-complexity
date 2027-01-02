## 1. Dynamic network dilemma

- [ ] 1.1 Add `critical_benefit_cost_ratio` in `docs/examples/social/cooperation/plot_dynamic_network_dilemma.py`, and
  verify the dynamic-pair and static-network scenarios in the Checks cell of
  `docs/examples/social/cooperation/plot_dynamic_network_dilemma.py`
- [ ] 1.2 Add `DynamicNetworkDilemmaSystem` with one layer per network in the `layers` dict of its `NetworkSpace`, the
  structure value, its transitions, and death-birth updates on the current layer, and verify the simulated-fixation
  scenario in the same Checks cell
- [ ] 1.3 Add the gallery example `docs/examples/social/cooperation/plot_dynamic_network_dilemma.py` with the critical
  ratio over `N` for the static and dynamic networks, and verify it runs

## 2. Gossip group norms

- [ ] 2.1 Add `GossipGroupNormsSystem` in `docs/examples/social/cooperation/plot_gossip_group_norms.py` with views
  on edges, norm tables, errors, and migration, and verify the norm-tables scenario in the Checks cell of
  `docs/examples/social/cooperation/plot_gossip_group_norms.py`
- [ ] 2.2 Verify the Stern-Judging-overtakes-Scoring scenario in the same Checks cell
- [ ] 2.3 Add the gallery example `docs/examples/social/cooperation/plot_gossip_group_norms.py` with the share of the
  Stern Judging group over time against each other norm, and verify it runs

## 3. Graph punishment game

- [ ] 3.1 Add `GraphPunishmentGameSystem` in `docs/examples/social/cooperation/plot_graph_punishment_game.py`, and
  verify the two-strategy scenario in the Checks cell of
  `docs/examples/social/cooperation/plot_graph_punishment_game.py`
- [ ] 3.2 Verify the threshold-of-punishment scenario in the same Checks cell
- [ ] 3.3 Add the gallery example `docs/examples/social/cooperation/plot_graph_punishment_game.py` with the final share
  of defectors over `beta` and the threshold of the paper, and verify it runs

## 4. Inventory

- [ ] 4.1 If a system cannot be expressed with core components, leave its script out, open a change for the missing
  primitive, and verify the change names the system

## 5. Integration

- [ ] 5.1 Commit the work as conventional `feat` commits and verify `nox -s changelog` lists them
- [ ] 5.2 Run `nox` formatting, checks, tests of the touched modules, and the strict docs build, and fix every finding
