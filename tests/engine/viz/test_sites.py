"""Test the `_sites` module of `skcomplex.engine.viz`."""

from types import SimpleNamespace

import networkx as nx
import numpy as np

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace, NetworkSpace
from skcomplex.systems import System

from .conftest import _views, default_blueprint


class HeatElement(Element):
    """Sites of a plate with the temperature `u`."""

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


def _diffusion_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the diffusion of `u` along the edges of a network at the rate `D`."""
    return [DynamicLaw(target=s.target.u, rate=s.D * laplacian(s.target.u))]


def _network_diffusion() -> System:
    """Return a unit of `u` diffusing from the first node of the karate club network."""
    graph = nx.karate_club_graph()
    initial = np.zeros(graph.number_of_nodes())
    initial[0] = 1.0
    nodes = Element('nodes', values={'u': initial}, space=NetworkSpace(graph))
    diffusion = Interaction('diffusion', roles={'target': 'nodes'}, constants={'D': 1.0}, laws=_diffusion_laws)
    return System(elements=[nodes], interactions=[diffusion])


def test_fields_on_networks_are_drawn_as_colored_graphs():
    """Test that a field on a network without a visual is drawn as a colored graph, not one series per node."""
    problem = _network_diffusion().prepare()._problem
    assert problem.elements[0].visual[0] == 'sites'
    assert any(type(view).__name__ == 'GraphView' for view in _views(default_blueprint(problem)))


def test_fields_keep_the_visual_of_their_member_class():
    """Test that a field is drawn as its member class says, not as the image of its lattice."""

    class SitedHeatElement(HeatElement):
        """Heat drawn on sites."""

        _visual = ('sites', {})

    field = SitedHeatElement('plate', space=LatticeSpace((4, 4)))
    assert System(elements=[field]).prepare()._problem.elements[0].visual[0] == 'sites'
