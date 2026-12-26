"""Test the `_towards` module of `skcomplex.engine.compile`."""

import networkx as nx

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws.terms import UpdateTerm
from skcomplex.components.spaces import NetworkSpace
from skcomplex.systems import System


def _get_growth(s):
    """Return the arrival of a node with one edge toward the nodes whose value is farthest from `alpha`."""
    request = {'edges': 1, 'values': (('x', 0.0),), 'toward': lambda node: abs(node.x - s.alpha)}
    return [UpdateTerm(None, 1, request='add-node', request_params=request)]


def test_toward_weight_reads_a_constant_of_the_interaction_that_holds_the_request():
    """Test that the weight of a request reads `s.alpha` of its interaction, and follows `set_params`."""
    space = NetworkSpace(nx.path_graph(2))
    nodes = Element('nodes', values={'x': [1.0, 2.0]}, space=space)
    links = Element('links', space=space, on='edges')
    growth = Interaction('growth', laws=_get_growth, constants={'alpha': 1.0})
    system = System(elements=[nodes, links], interactions=[growth], random_state=0)
    joined = system.prepare().simulate(horizon=1).get_network(-1)
    assert sorted(zip(joined.sources.tolist(), joined.targets.tolist(), strict=True))[-1] == (1, 2)
    moved = system.set_params(growth__alpha=2.0).prepare().simulate(horizon=1).get_network(-1)
    assert sorted(zip(moved.sources.tolist(), moved.targets.tolist(), strict=True))[-1] == (0, 2)
