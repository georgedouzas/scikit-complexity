"""Markets systems: duopolists that set their output from beliefs.

The beliefs are about their rival.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role

N_FIRMS = 2


class DuopolistView(AgentViewProtocol, Protocol):
    """Duopolist as the market rule sees it, with its `output`."""

    output: float


class DuopolistElement(Element):
    """Firm of a Cournot duopoly.

    It is described by its output, and the market holds its constant marginal cost.

    Args:
        label:
            The label of the agent or group.

        output:
            The initial output.

        n_members:
            The number of members, or `None` for one.

    Examples:
        >>> from skcomplex.systems.economics.markets import DuopolistElement
        >>> DuopolistElement('firms', output=[100.0, 100.0], n_members=2).n_members
        2
    """

    def __init__(
        self,
        label: str,
        *,
        output: Annotated[object, RealSet.closed_open(0, oo)] = 50.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.output = output


class CournotAdjustmentInteraction(Interaction):
    """Simultaneous best responses of two firms to their beliefs.

    The beliefs are about the rival's last output. Under the inverse demand `P = a - b Q`, each firm sets
    `q_i = (a - c_i) / (2 b) - belief_j / 2`, where the belief is the rival's last output scaled by a factor drawn
    uniformly from `[1 - error, 1 + error]`. It is a rule of the system that sets every output from the outputs of the
    step before, so both firms respond to them.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of the two firms.

        a:
            The intercept of the inverse demand.

        b:
            The slope of the inverse demand.

        error:
            The largest relative error of a firm's belief about the rival's output.

        cost:
            The marginal cost `c_i` of every firm.

    Examples:
        >>> from skcomplex.systems.economics.markets import CournotAdjustmentInteraction
        >>> CournotAdjustmentInteraction('market', target='firms', error=0.1).error
        0.1
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: Annotated[float, RealSet.open(0, oo)] = 1500.0,
        b: Annotated[float, RealSet.open(0, oo)] = 10.0,
        error: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        cost: Annotated[npt.ArrayLike, PerMember('target'), RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.b = b
        self.error = error
        self.cost = cost

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the responses of the firms of every step as the rule of the system.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._respond)]

    def _respond(self, system: SystemView) -> None:
        """Set the output of every firm to its response to the outputs of the step before.

        Args:
            system:
                The system view of the market.
        """
        firms = cast(list[DuopolistView], system.get_agents('target'))
        responses = [self._get_response(firm, system) for firm in firms]
        for firm, response in zip(firms, responses, strict=True):
            firm.output = response

    def _get_response(self, agent: DuopolistView, system: SystemView) -> float:
        """Return the best response of a firm to its belief.

        The belief is about the last output of its rival.
        """
        a, b, error = (system.get_parameter(name) for name in ('a', 'b', 'error'))
        rival = next(firm for firm in cast(list[DuopolistView], system.get_agents('target')) if firm.id != agent.id)
        belief = rival.output * (1 + error * float(system.random_state.uniform(-1.0, 1.0)))
        return max((a - system.get_parameter('cost', agent)) / (2 * b) - belief / 2, 0.0)


def _get_price(s: SimpleNamespace) -> Expression:
    """Return the market price of the total output.

    It follows the inverse demand of the interaction `market`.
    """
    return s.market.a - s.market.b * s.total


OBSERVABLES = (
    Observable('total', group='firms', kind='sum', variable='output'),
    Observable('price', _get_price),
)


class CournotDuopolySystem(BaseSystem):
    """Two Cournot duopolists that adjust their output to their beliefs.

    The beliefs are about each other. Without errors the outputs converge to the Nash equilibrium,
    `q_i = (a - 2 c_i + c_j) / (3 b)`, which is 50 units each for the defaults. Errors in the beliefs keep the total
    output fluctuating around it. The system has the group `firms`, the total output `total`, and the price `price`.

    `simulate()` runs to time 30 by default, in frames at the default spacing of its form.

    Args:
        outputs:
            The initial outputs of the two firms.

        costs:
            The marginal costs of the two firms.

        a:
            The intercept of the inverse demand.

        b:
            The slope of the inverse demand.

        error:
            The largest relative error of a firm's belief about the rival's output.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Hamill and Gilbert 2016
        - Cournot 1838

    Examples:
        >>> from skcomplex.systems.economics.markets import CournotDuopolySystem
        >>> CournotDuopolySystem(error=0.01).prepare().system_.interactions[0].error
        0.01
    """

    _horizon = 30.0

    _topics = ('market', 'oligopoly', 'agents')

    def __init__(
        self,
        *,
        outputs: Sequence[float] = (100.0, 100.0),
        costs: Sequence[float] = (0.0, 0.0),
        a: float = 1500.0,
        b: float = 10.0,
        error: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = OBSERVABLES,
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
        self.outputs = outputs
        self.costs = costs
        self.a = a
        self.b = b
        self.error = error

    def _build_system(self) -> System:
        """Return the system of the components built from the model parameters."""
        firms = DuopolistElement('firms', output=list(self.outputs), n_members=N_FIRMS)
        return System(
            self.label,
            elements=[firms],
            interactions=[
                CournotAdjustmentInteraction(
                    'market',
                    target='firms',
                    a=self.a,
                    b=self.b,
                    error=self.error,
                    cost=list(self.costs),
                ),
            ],
        )
