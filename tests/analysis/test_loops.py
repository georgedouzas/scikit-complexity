"""Test the feedback loops of the signed dependency graph of a system, their dominance, and the flow matrix."""

from collections.abc import Sequence
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from skcomplex.analysis import loops
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import hill
from skcomplex.errors import AnalysisError
from skcomplex.systems import Element, Interaction, System

from ..conftest import _horizon, _logistic_map, _lotka_volterra, _sir
from .conftest import _generalized_lotka_volterra, _harmonic_oscillator

REPRESSIONS = ((2, 0), (0, 1), (1, 2))


def _adoption_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the adoption flow `(p + q A / (P + A)) P` from potential adopters to adopters."""
    market = s.get_value('market')
    rate = (s.get_value('p') + s.get_value('q') * market.A / (market.P + market.A)) * market.P
    return [DynamicLaw(target={market.P: -1, market.A: 1}, rate=rate, label='adoption')]


def _bass_diffusion(*, market: float = 1000.0, adopters: float = 0.0, p: float = 0.03, q: float = 0.38) -> System:
    """Return the Bass diffusion of a product through the market `market`, one adoption flow between two stocks."""
    stocks = Element('market', states={'P': market - adopters, 'A': adopters})
    flows = Interaction('flows', constants={'p': p, 'q': q}, laws=_adoption_laws)
    return System('system', components=[stocks, flows])


def _repression_laws(target: str, repressor: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the transcription `alpha0 + alpha (1 - hill(p, K, n))` of a gene repressed by the protein of another."""
    hill_term = hill(s.get_value(f'{repressor}.p'), s.get_value('K'), s.get_value('n'))
    return [
        DynamicLaw(
            target=s.get_value(f'{target}.m'),
            rate=s.get_value('alpha0') + s.get_value('alpha') * (1 - hill_term),
        ),
    ]


def _expression_laws(gene: str, s: SimpleNamespace) -> list[BaseTerm]:
    """Return the decay of the mRNA, its translation into the protein, and the decay of the protein of a gene."""
    m, p = s.get_value(f'{gene}.m'), s.get_value(f'{gene}.p')
    return [
        DynamicLaw(target=m, rate=-s.get_value('delta') * m),
        DynamicLaw(target=p, rate=s.get_value('b') * m),
        DynamicLaw(target=p, rate=-s.get_value('beta') * p),
    ]


def _repressilator(
    *,
    proteins: Sequence[float] = (20.0, 0.0, 0.0),
    alpha: float = 40.0,
    alpha0: float = 0.04,
    K: float = 20.0,
    n: float = 2.0,
    b: float = 2.0,
    beta: float = 0.2,
    delta: float = 1.0,
) -> System:
    """Return the genes `gene_0`, `gene_1`, and `gene_2` of a ring in which each represses the next."""
    genes = [Element(f'gene_{index}', states={'m': 0.0, 'p': float(p)}) for index, p in enumerate(proteins)]
    repression = {'alpha': alpha, 'alpha0': alpha0, 'K': K, 'n': n}
    repressions = [
        Interaction(
            f'repression_{source}_{target}',
            constants=repression,
            laws=partial(_repression_laws, f'gene_{target}', f'gene_{source}'),
        )
        for source, target in REPRESSIONS
    ]
    expressions = [
        Interaction(
            f'expression_{gene.label}',
            constants={'b': b, 'beta': beta, 'delta': delta},
            laws=partial(_expression_laws, gene.label),
        )
        for gene in genes
    ]
    return System('system', components=[*genes, *repressions, *expressions])


def _loops(source, **settings):
    """Return the loops of a source."""
    return loops(source, **settings)


def _found(analysis):
    """Return the polarity of every loop by its nodes."""
    return dict(zip(analysis.loops, analysis.polarities, strict=True))


def test_stock_and_flow_loops_pass_through_their_flows():
    """Test that adoption closes a reinforcing loop through adopters and a balancing one through potential adopters."""
    analysis = _loops(_bass_diffusion())
    assert _found(analysis) == {
        ('market.A', 'market.adoption'): 'reinforcing',
        ('market.P', 'market.adoption'): 'balancing',
    }
    assert analysis.graph.edges['market.adoption', 'market.P']['sign'] == -1
    assert analysis.graph.edges['market.adoption', 'market.A']['sign'] == 1


def test_lotka_volterra_has_one_balancing_loop_through_predation():
    """Test that predation closes a balancing loop, prey growth a reinforcing self-loop, and predator death a balancing.

    At one prey and one predator, the rate of the prey grows with the prey by `r - a = 0.7`, the rate of the predators
    falls with the predators by `b - d = -0.3`, and the loop through predation has the gain `(-a) * b = -0.04`.
    """
    analysis = _loops(_lotka_volterra(), kind_params={'state': [1.0, 1.0]})
    assert _found(analysis) == {
        ('predators.x',): 'balancing',
        ('prey.x',): 'reinforcing',
        ('predators.x', 'prey.x'): 'balancing',
    }
    assert analysis.gains == pytest.approx([-0.3, 0.7, -0.04])


def test_sir_infection_reinforces_and_depletion_balances():
    """Test that infection above its threshold is a reinforcing self-loop, balanced through the susceptibles."""
    found = _found(_loops(_sir()))
    assert found == {('I.x',): 'reinforcing', ('S.x',): 'balancing', ('I.x', 'S.x'): 'balancing'}


@pytest.mark.slow
def test_repressilator_closes_one_balancing_loop_of_three_repressions():
    """Test that the cycle of three repressions through the six gene products is a balancing loop."""
    analysis = _loops(_repressilator(), kind_params={'state': np.ones(6)})
    cycle = ('gene_0.m', 'gene_0.p', 'gene_1.m', 'gene_1.p', 'gene_2.m', 'gene_2.p')
    assert _found(analysis)[cycle] == 'balancing'
    assert sum(len(nodes) == 1 for nodes in analysis.loops) == 6


def test_states_of_second_order_link_through_their_velocity():
    """Test that the position and velocity of an oscillator close one balancing loop with the gain `-k / m`."""
    analysis = _loops(_harmonic_oscillator())
    assert _found(analysis) == {('mass.x', 'mass.x_d1'): 'balancing'}
    assert analysis.gains == pytest.approx([-1.0])


def test_map_loops_follow_the_change_in_one_step():
    """Test that the self-loop of the logistic map has the gain of its change in one step, `r (1 - 2 x) - 1`."""
    analysis = _loops(_logistic_map(), kind_params={'state': [0.1]})
    assert analysis.loops == [('map.x',)]
    assert analysis.gains == pytest.approx([3.7 * 0.8 - 1])
    assert analysis.polarities == ['reinforcing']


def test_members_of_a_group_are_nodes_with_the_signs_of_the_jacobian():
    """Test that the members of a community are nodes linked by the entries of the Jacobian `x_i a_ij`.

    At abundances of one, the rate of the first species falls with itself by `1 - 2 - 0.5 = -1.5`, that of the second
    by `1 + 0.5 - 2 = -0.5`, and the second harms the first while the first feeds the second, a balancing loop of gain
    `0.5 * (-0.5) = -0.25`.
    """
    system = _generalized_lotka_volterra(x=[1.0, 1.0], b=[1.0, 1.0], a=[[-1.0, -0.5], [0.5, -1.0]])
    analysis = _loops(system)
    assert _found(analysis) == {
        ('species.x[0]',): 'balancing',
        ('species.x[1]',): 'balancing',
        ('species.x[0]', 'species.x[1]'): 'balancing',
    }
    assert analysis.gains == pytest.approx([-1.5, -0.5, -0.25])


@pytest.mark.slow
def test_dominance_follows_the_gains_of_any_system():
    """Test that the gains of an oscillator stay `-k / m` and those of predation start at the gains of its loops."""
    trajectory = _harmonic_oscillator().prepare().simulate(horizon=_horizon(1, 0.1))
    dominance = _loops(trajectory, kind='dominance')
    assert dominance.gains == pytest.approx(np.full((len(trajectory.times), 1), -1.0))
    trajectory = _lotka_volterra().prepare().simulate(horizon=_horizon(1, 0.1))
    dominance = _loops(trajectory, kind='dominance')
    assert dominance.gains[0] == pytest.approx(_loops(_lotka_volterra()).gains)
    assert dominance.polarities[int(dominance.dominant[0])] == 'balancing'


def test_flow_matrix_needs_flows():
    """Test that the flow matrix of a system without flows raises an error that names the Jacobian instead."""
    trajectory = _lotka_volterra().prepare().simulate(horizon=_horizon(1, 0.1))
    with pytest.raises(AnalysisError, match='declares no flows'):
        _loops(trajectory, kind='flow-matrix')
