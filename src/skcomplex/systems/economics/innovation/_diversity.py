"""Innovation systems: diversity that grows by combining existing entities.

The combinations make new entities.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class AdjacentPossibleElement(Element):
    """Combinatorial system of entities.

    It holds the share that exists and the share its new pairs can produce.

    Args:
        label:
            The label of the system.

        x:
            The share of existing entities, the diversity.

        d:
            The share of new entities, the adjacent possible.

    Examples:
        >>> from skcomplex.systems.economics.innovation import AdjacentPossibleElement
        >>> AdjacentPossibleElement('system', d=0.2).d
        0.2
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        d: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.d = d


class CombinationInteraction(Interaction):
    """Growth of the diversity of a combinatorial system by the new entities its pairs produce.

    The share of existing entities grows by the adjacent possible, `x' = x + d`, and the new pairs of existing entities
    produce the next adjacent possible, `d' = r (1 - x') (x'^2 - x^2)`, at most the share `1 - x'` that does not exist
    yet. The rule density `r` is the number of productive pairs per entity.

    Args:
        label:
            The label of the interaction.

        target:
            The combinatorial system, with the diversity `x` and the adjacent possible `d`.

        r:
            The rule density, the number of productive pairs per entity.

    Examples:
        >>> from skcomplex.systems.economics.innovation import CombinationInteraction
        >>> CombinationInteraction('combination', r=2.0).r
        2.0
    """

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, target: Role = 'system', r: float = 5.0) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the diversity and the next adjacent possible as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x, d, r = context.target.x, context.target.d, context.r
        current = x + d
        produced = r * (1 - current) * (current**2 - x**2)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(x, x + d, increment=True),
            UpdateLaw(d, where(produced < 1 - current, produced, 1 - current)),
        ]


class CreativePhaseTransitionSystem(BaseSystem):
    """The diversity of a combinatorial system.

    It jumps from sparse to full above a critical rule density. The share of existing entities `x` grows by the share
    `d` of new entities that pairs of existing entities can produce, `x_{t+1} = x_t + d_t` and
    `d_{t+1} = r (1 - x_{t+1}) (x_{t+1}^2 - x_t^2)`, with the rule density `r`. The first step produces
    `d_0 = r x_0^2 (1 - x_0)`, and no step produces more than the entities that do not exist yet. The final diversity
    changes discontinuously with `r` and `x_0`. The system has the diversity `system.x` and the adjacent possible
    `system.d`.

    `simulate()` runs to time 50 in frames 1 apart by default.

    Args:
        x:
            The initial share of existing entities.

        r:
            The rule density, the number of productive pairs per entity.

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
        - Thurner et al. 2018
        - Hanel et al. 2005

    Examples:
        >>> from skcomplex.systems.economics.innovation import CreativePhaseTransitionSystem
        >>> CreativePhaseTransitionSystem(r=2.0).prepare().system_.get_params()['combination__r']
        2.0
    """

    _horizon = np.arange(51.0)

    _topics = ('innovation', 'combinatorial evolution', 'phase transition', 'discrete map')

    def __init__(
        self,
        *,
        x: float = 0.1,
        r: float = 5.0,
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
        self.x = x
        self.r = r

    def _build_system(self) -> System:
        """Return the system of the combinatorial system and its combinations."""
        return System(
            self.label,
            elements=[AdjacentPossibleElement('system', x=self.x, d=self.r * self.x**2 * (1 - self.x))],
            interactions=[CombinationInteraction('combination', target='system', r=self.r)],
        )
