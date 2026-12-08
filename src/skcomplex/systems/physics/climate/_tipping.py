"""Tipping cascades.

Networks of interacting tipping elements can push one another past their tipping points.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import neighbors
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role

FOLD = math.sqrt(4 / 27)


class TippingElementElement(Element):
    """Tipping elements in the normal form of a fold, with their states.

    Alone, an element has a lower and an upper stable state for `|c| < 1` and only the upper one beyond the critical
    value `c = 1`. `TippingCascadeInteraction` gives the fold, with the controls `c`, and the pushes of the neighbours.

    Args:
        label:
            The label of the elements.

        x:
            The initial state, near `-1` for an element in its lower state, one value or one per element.

        space:
            The network of the elements, or `None` for one element.

    Examples:
        >>> from skcomplex.systems.physics.climate import TippingElementElement
        >>> TippingElementElement('ice sheet').x
        -1.0
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = -1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


class TippingCascadeInteraction(Interaction):
    """Fold of every tipping element, pushed by its tipped neighbours.

    The state follows `dx_i/dt = -x_i^3 + x_i + sqrt(4/27) c_i + d Σ_j A_ij (x_j + 1)`. A neighbour in its lower state
    `x_j ≈ -1` adds almost nothing, while a tipped neighbour at `x_j ≈ 1` adds about `2 d`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the elements on a network.

        d:
            The coupling strength of every link.

        c:
            The control parameter, critical at 1, one value or one per element.

    Examples:
        >>> from skcomplex.systems.physics.climate import TippingCascadeInteraction
        >>> TippingCascadeInteraction('cascade', target='elements', d=0.1).d
        0.1
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        d: Annotated[float, RealSet.closed_open(0, oo)] = 0.2,
        c: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.d = d
        self.c = c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the fold of every element and the pushes of its neighbours.

        Args:
            context:
                The namespace of the elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x, c = context.target.x, context.c
        push = neighbors(context.d * (context.target.other.x + 1))
        self.laws_ = [RateLaw(x.diff(context.t), -(x**3) + x + FOLD * c + push)]


class TippingCascadeNetworkSystem(BaseSystem):
    """A network of tipping elements.

    One element pushed past its tipping point can tip its neighbours.

    Every node is a fold `dx_i/dt = -x_i^3 + x_i + sqrt(4/27) c_i + d Σ_j A_ij (x_j + 1)` that starts in its lower
    state. An element whose control passes the critical value 1 tips to its upper state, and its coupling then raises
    the effective control of each neighbour by `2 d / sqrt(4/27)`, which can tip neighbours that would not tip alone.
    The system has the states `elements.x`, one value per node.

    `simulate()` runs to time 40 in frames 0.1 apart by default.

    Args:
        graph:
            The NetworkX graph of the interactions, or `None` for a path of four elements.

        c:
            The control of every element, one value or one per node in node order.

        d:
            The coupling strength of every link.

        x:
            The initial states, one value or one per node in node order.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Wunderling et al. 2021
        - Klose et al. 2020

    Examples:
        >>> import networkx as nx
        >>> from skcomplex.systems.physics.climate import TippingCascadeNetworkSystem
        >>> system = TippingCascadeNetworkSystem(graph=nx.cycle_graph(5), c=[1.2, 0, 0, 0, 0]).prepare()
        >>> system.simulate(horizon=[0.1 * k for k in range(11)]).get_values('elements.x').shape
        (11, 5)
    """

    _horizon = np.arange(401) * 0.1

    _topics = ('tipping points', 'cascades', 'network', 'bistability', 'ode')

    def __init__(
        self,
        *,
        graph: nx.Graph | None = None,
        c: float | Sequence[float] = 0.0,
        d: float = 0.2,
        x: float | Sequence[float] = -1.0,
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
        super().__init__(
            label,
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
        self.c = c
        self.d = d
        self.x = x

    def _build_system(self) -> System:
        """Return the system of the tipping elements on the network and their cascade."""
        graph = nx.path_graph(4) if self.graph is None else self.graph
        size = graph.number_of_nodes()
        elements = TippingElementElement(
            'elements',
            x=np.broadcast_to(np.asarray(self.x, dtype=float), size).copy(),
            space=NetworkSpace(graph),
        )
        controls = np.broadcast_to(np.asarray(self.c, dtype=float), size).copy()
        cascade = TippingCascadeInteraction('coupling', target='elements', d=self.d, c=controls)
        return System(self.label, elements=[elements], interactions=[cascade])
