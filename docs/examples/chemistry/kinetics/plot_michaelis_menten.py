"""
# Michaelis-Menten

The enzyme binds the substrate into a complex within a few time units, then the complex turns the substrate into
product at a nearly steady rate until the substrate runs out and the enzyme is released.
"""

# %%
# The example builds `MichaelisMentenSystem` with 100 enzymes and 300 substrate molecules as rate equations. The
# default blueprint shows the free enzyme `E`, the substrate `S`, the complex `C`, and the product `P` in one time
# series view.

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system, expect_error
from shared.chemistry.kinetics import MichaelisMentenSystem
from shared.general.reactions import ReactionNetworkSystem
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError

SYSTEM = 'michaelis_menten'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = MichaelisMentenSystem().prepare().simulate(horizon=np.arange(101) * 0.5, observers=[observer])

# %%
# Rate equations against single molecules
# ---------------------------------------
# With `kinetics='jump'` the same reactions are random events of Gillespie's algorithm on whole molecules. With
# hundreds of molecules, the stochastic runs should scatter closely around the rate equations, while the totals
# `E + C` of enzyme and `S + C + P` of substrate stay exactly conserved in both.

fig, (curves, totals) = plt.subplots(1, 2, figsize=(10, 4))
for seed in range(5):
    jumps = MichaelisMentenSystem(kinetics='jump', random_state=seed).prepare().simulate(horizon=np.arange(101) * 0.5)
    for species, color in [('S', 'C0'), ('C', 'C1'), ('P', 'C2')]:
        curves.step(jumps.times, jumps.get_values(f'{species}.x'), where='post', color=color, alpha=0.3, linewidth=0.8)
for species, color in [('S', 'C0'), ('C', 'C1'), ('P', 'C2')]:
    curves.plot(trajectory.times, trajectory.get_values(f'{species}.x'), color=color, linewidth=2, label=species)
curves.set_xlabel('time')
curves.set_ylabel('molecules')
curves.set_title('Rate equations (thick) and Gillespie runs (thin)')
curves.legend()
enzyme = trajectory.get_values('E.x') + trajectory.get_values('C.x')
substrate = trajectory.get_values('S.x') + trajectory.get_values('C.x') + trajectory.get_values('P.x')
totals.plot(trajectory.times, enzyme, label='E + C')
totals.plot(trajectory.times, substrate, label='S + C + P')
totals.set_ylim(0, 350)
totals.set_xlabel('time')
totals.set_ylabel('molecules')
totals.set_title('The totals of enzyme and substrate are conserved')
totals.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, conserves the enzyme and the substrate as rate equations
# and as jumps, and rejects other kinetics. The general reaction network it builds on makes an element per species
# and a reaction per row, as rate equations or jumps.


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt, *, solver=None):
    """Return the trajectory of a system, with its tuned solver unless one is given, seeded if it takes a seed."""
    prepared = system.prepare() if solver is None else system.set_params(solver=solver).prepare()
    return _configured(prepared, random_state=0).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(MichaelisMentenSystem())

for kinetics in ('rate', 'jump'):
    run = _run(MichaelisMentenSystem(kinetics=kinetics, random_state=0), until=20.0, dt=1.0)
    enzyme = run.get_values('E.x') + run.get_values('C.x')
    substrate = run.get_values('S.x') + run.get_values('C.x') + run.get_values('P.x')
    assert np.allclose(enzyme, 100.0)
    assert np.allclose(substrate, 300.0)
    assert run.get_values('P.x')[-1] > 100.0
assert np.array_equal(run.get_values('P.x'), np.round(run.get_values('P.x')))

with expect_error(ValidationError, "kinetics of the system 'enzyme'"):
    MichaelisMentenSystem(kinetics='langevin', label='enzyme').prepare()

DIMERIZATION = {'binding': ({'A': 2}, {'D': 1}, 0.01), 'unbinding': ({'D': 1}, {'A': 2}, 0.1)}


def test_reaction_network_builds_an_element_per_species_and_a_reaction_per_row() -> None:
    """Test that every species is an element and every row a reaction between their states `x`."""
    system = ReactionNetworkSystem(species={'A': 100.0, 'D': 0.0}, reactions=DIMERIZATION).prepare().system_
    assert [element.label for element in system.elements] == ['A', 'D']
    binding = system.interactions[0]
    assert binding.label == 'binding'
    assert binding.reactants == {('A', 'x'): 2}
    assert binding.products == {('D', 'x'): 1}
    assert np.allclose(binding.k, 0.01, rtol=1e-6, atol=1e-12)


def test_reaction_network_rate_equations_reach_the_equilibrium_of_product_propensities() -> None:
    """Test that the dimerization `2 A <-> D` settles where `k_binding A^2 = k_unbinding D` and conserves `A + 2 D`."""
    trajectory = (
        ReactionNetworkSystem(species={'A': 100.0, 'D': 0.0}, reactions=DIMERIZATION)
        .prepare()
        .simulate(horizon=np.arange(201.0))
    )
    monomers, dimers = trajectory.get_values('A.x'), trajectory.get_values('D.x')
    np.testing.assert_allclose(monomers + 2 * dimers, 100.0, rtol=1e-6)
    assert np.allclose(0.01 * monomers[-1] ** 2, 0.1 * dimers[-1], rtol=1e-3, atol=0)


def test_reaction_network_takes_sources_and_sinks_as_empty_sides() -> None:
    """Test that a reaction without reactants is a source and one without products a sink."""
    reactions = {'birth': ({}, {'X': 1}, 2.0), 'death': ({'X': 1}, {}, 0.5)}
    trajectory = (
        ReactionNetworkSystem(species={'X': 0.0}, reactions=reactions).prepare().simulate(horizon=np.arange(41.0))
    )
    assert np.allclose(trajectory.get_values('X.x')[-1], 4.0, rtol=1e-3, atol=0)


def test_reaction_network_jumps_move_whole_units() -> None:
    """Test that the mode `'jump'` gives integer amounts of a stochastic system that conserve the total."""
    system = ReactionNetworkSystem(species={'A': 100.0, 'D': 0.0}, reactions=DIMERIZATION, mode='jump', random_state=0)
    assert system.get_tags().system_tags.randomness == 'stochastic'
    states = system.prepare().simulate(horizon=np.arange(21.0)).states
    np.testing.assert_array_equal(states, np.round(states))
    np.testing.assert_allclose(states @ np.array([1.0, 2.0]), 100.0)


def test_reaction_network_rebuilds_its_reactions_from_changed_parameters() -> None:
    """Test that `set_params` changes the reactions of the next `prepare`."""
    system = ReactionNetworkSystem(species={'A': 1.0}, reactions={'decay': ({'A': 1}, {}, 1.0)}).prepare()
    system.set_params(reactions={'decay': ({'A': 1}, {}, 3.0)}).prepare()
    assert np.allclose(system.system_.interactions[0].k, 3.0, rtol=1e-6, atol=1e-12)


class ReactionNetworkDecaySystem(ReactionNetworkSystem):
    """A decay `X -> 0` that gives its species, reactions, and mode from parameters of its own names."""

    def __init__(self, amount=5.0, *, rate=0.5, stochastic=False, label='system'):
        super().__init__(label=label)
        self.amount = amount
        self.rate = rate
        self.stochastic = stochastic

    def _get_species(self):
        return {'X': self.amount}

    def _get_reactions(self):
        return {'decay': ({'X': 1}, {}, self.rate)}

    def _get_mode(self):
        return 'jump' if self.stochastic else 'rate'


def test_reaction_network_subclass_gives_its_components_from_hooks() -> None:
    """Test that a subclass with parameters of its own names builds its components from the hooks."""
    system = ReactionNetworkDecaySystem(rate=0.25, stochastic=True)
    assert system.get_params() == {'amount': 5.0, 'label': 'system', 'rate': 0.25, 'stochastic': True}
    reaction = system.prepare().system_.interactions[0]
    assert (reaction.k, reaction.mode) == (0.25, 'jump')


test_reaction_network_builds_an_element_per_species_and_a_reaction_per_row()
test_reaction_network_rate_equations_reach_the_equilibrium_of_product_propensities()
test_reaction_network_takes_sources_and_sinks_as_empty_sides()
test_reaction_network_jumps_move_whole_units()
test_reaction_network_rebuilds_its_reactions_from_changed_parameters()
test_reaction_network_subclass_gives_its_components_from_hooks()
