"""Define the dynamical system with states on every node of a graph."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import networkx as nx
import numpy as np

from shared.general.dynamics._dynamical import DynamicalSystem
from shared.general.dynamics.types import Equations, Noises
from skcomplex.components.elements import BaseElement
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import NetworkSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element
from skcomplex.types import Observable


class NetworkDynamicalSystem(DynamicalSystem):
    """A dynamical system with states on every node of a graph and coupled neighbours.

    The states are the values of an element with one member on every node of the `NetworkSpace` of the graph, and the
    constants belong to the one `EquationInteraction` of the equations, labelled `equations`, read as
    `s.get_value('<name>')`. The equations are the local rates of every node. For every state with a coupling `g`, the
    rate of node `i` gains `sum_j g(x_i, x_j)` over its neighbours `j`, where `g` reads node `i` by path, such as
    `s.get_value('nodes.u')`, its neighbour as `s.get_value('nodes.other').u`, and a constant as
    `s.get_value('<name>')`. An initial value is one number for every node or an array with one value per node. The
    system runs in continuous time.

    A subclass returns the graph from `_get_graph` and the couplings from `_get_coupling`, besides the hooks of
    `DynamicalSystem`.

    Unlike `DynamicalSystem`, which holds one copy of its states, it puts one copy on every node of a network space and
    sums the couplings over the neighbours. Choose it when identical units interact along the edges of a graph.

    It appears in many fields. Heat diffuses on a graph in mathematics, cells exchange ions through gap junctions in
    physiology, and oscillators synchronize on a network in physics.

    Attributes:
        system_:
            The `System` of the nodes, their equations, and their couplings built at the last `prepare`.
    """

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        states: Mapping[str, object] | None = None,
        equations: Equations | None = None,
        coupling: Equations | None = None,
        constants: Mapping[str, object] | None = None,
        noises: Noises | None = None,
        convention: str = 'ito',
        element: str = 'nodes',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        """Store the graph, states, equations, couplings, and the rest of the data.

        Args:
            graph:
                The NetworkX graph whose nodes hold the states, required.

            states:
                The initial value of every state by name, a number for every node or one value per node.

            equations:
                The local rate of every state by name, as a function of the namespace, or `None`.

            coupling:
                The term `g(x_i, x_j)` of one neighbour for every coupled state by name, as a function of the view that
                reads the node as `s.get_value('nodes.u')` and its neighbour as `s.get_value('nodes.other').u`, or
                `None`.

            constants:
                The value of every model constant by name, or `None`. The interaction of the equations holds them, as
                `equations__<name>`, and its functions and couplings read them as `s.get_value('<name>')`.

            noises:
                The noise amplitude of every state that has one, by name, or `None` for none.

            convention:
                The stochastic calculus of the noises, `'ito'` or `'stratonovich'`.

            element:
                The label of the field of the nodes.

            label:
                The label of the system, which names it when it is nested in another one.

            random_state:
                The seed or the generator of the random numbers, or `None` for fresh entropy.

            observables:
                The observables recorded at every frame.

            invariants:
                The tolerance of each observable that must stay constant, or `None` for none.

            bindings:
                The system variable and the role of data variables, by the name of the data variable, or `None` to bind
                every data variable to the system variable of its name.

            learning:
                What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

            learning_params:
                The settings of the learning option, or `None` for its defaults.

            solver:
                The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
                `'runge_kutta'`, or a solver.

            solver_params:
                The arguments of the solver a name gives, or `None` for its defaults.

            backend:
                The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name
                of a backend, such as `'numba'`, or a backend.

            backend_params:
                The arguments of the backend a name gives, or `None` for its defaults.
        """
        super().__init__(
            states=states,
            equations=equations,
            constants=constants,
            noises=noises,
            convention=convention,
            element=element,
            label=label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.graph = graph
        self.coupling = coupling

    def _get_time(self) -> str:
        """Return the continuous time of the rates."""
        return 'continuous'

    def _get_graph(self) -> nx.Graph:
        """Return the graph whose nodes hold the states.

        A subclass with a graph of its own returns it.

        Returns:
            graph:
                The graph given to the system.

        Raises:
            ValidationError:
                No graph is given.
        """
        if self.graph is None:
            error_msg = f'{type(self).__name__} has no graph. Give a NetworkX graph whose nodes hold the states.'
            raise ValidationError(error_msg)
        return self.graph

    def _get_coupling(self) -> Equations:
        """Return the term of one neighbour of every coupled state.

        A subclass with a coupling returns it.
        """
        return self.coupling or {}

    def _check_equations(self) -> None:
        """Raise an error for a missing graph, or an equation or coupling of no state.

        Raises:
            ValidationError:
                No graph is given, or an equation, a noise, or a coupling names a state the system does not declare.
        """
        super()._check_equations()
        self._get_graph()
        states = self._get_state_names()
        unknown = [name for name in self._get_coupling() if name not in states]
        if unknown:
            error_msg = (
                f'{type(self).__name__} has a coupling for the state {unknown[0]!r}, which it does not declare. '
                f'The declared states are {states}.'
            )
            raise ValidationError(error_msg)

    def _get_element(self) -> BaseElement:
        """Return the element with one member on every node, which holds the values."""
        return Element(
            self._get_element_label(),
            states=dict(self._get_states()),
            space=NetworkSpace(self._get_graph()),
        )

    def _get_rates(self) -> Equations:
        """Return the local rate of every state, with its coupling to the neighbours."""
        rates = dict(super()._get_rates())
        for state, coupling in self._get_coupling().items():
            rates[state] = self._get_coupled(rates.get(state), coupling)
        return rates

    @staticmethod
    def _get_coupled(
        rate: Callable[[SimpleNamespace], object] | None,
        coupling: Callable[[SimpleNamespace], object],
    ) -> Callable[[SimpleNamespace], object]:
        """Return the rate of a state with its coupling summed over the neighbours.

        The coupling reads the view of the rate, the node by path and a neighbour as `other` of the element, so it
        reads the time and the model constants by name.
        """

        def coupled(s: SimpleNamespace) -> object:
            term = neighbors(coupling(s))
            return term if rate is None else rate(s) + term

        return coupled
