"""Trap systems.

Walkers escape from traps of random depth after activated waiting times.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import JumpLaw
from ....core.components.laws.utils import draw
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state


class TrapWalkerElement(Element):
    """Walker in a trap of depth `E` at the place `x`.

    A `TrapEscapeInteraction` makes the walker escape after an exponential time of mean `tau0 exp(E / temperature)`.

    Args:
        label:
            The label of the walker or the group.

        x:
            The place of the trap.

        E:
            The depth of the trap.

        n_members:
            The number of walkers, or `None` for one.

        space:
            The square of the traps, or `None` for none.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import TrapWalkerElement
        >>> TrapWalkerElement('walker', E=2.0).E
        2.0
    """

    _visual = ('points', {'position': 'x', 'color_by': 'E', 'color_range': (0.0, 5.0)})

    def __init__(
        self,
        label: str,
        *,
        x: npt.ArrayLike = 0.5,
        E: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.E = E


class TrapEscapeInteraction(Interaction):
    """Escape of walkers from their traps after activated waiting times.

    A walker in a trap of depth `E` escapes after an exponential time of mean `tau0 exp(E / temperature)` and falls into
    a new trap of the fully connected landscape, at a uniformly random place in the unit square, whose depth is drawn
    from the density `exp(-E)`. It is a carrier hopping between the defects of a glass, or a protein between its folds.

    Args:
        label:
            The label of the interaction, which names the count of escapes.

        target:
            The path of the walkers.

        temperature:
            The temperature, in units of the mean depth.

        tau0:
            The escape time from a trap of zero depth.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import TrapEscapeInteraction
        >>> TrapEscapeInteraction('escapes', target='walkers', temperature=0.8).temperature
        0.8
    """

    _law_classes = (JumpLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        temperature: Annotated[float, RealSet.open(0, oo)] = 0.5,
        tau0: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.temperature = temperature
        self.tau0 = tau0

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the escapes of the walkers.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context.target
        reset = {item: draw(f'place{index}', 'uniform') for index, item in enumerate(s.x)}
        waiting = draw('escape', 'expon', scale=context.tau0 * exp(s.E / context.temperature))
        self.laws_ = [JumpLaw(waiting=waiting, reset={**reset, s.E: draw('depth', 'expon')}, label=self.label)]


class TrapSystem(BaseSystem):
    """The Bouchaud trap system.

    Walkers escape from traps of exponentially distributed depths.

    The escape times `tau0 exp(E / T)` of depths with the density `exp(-E)` at the temperature `T` have the tail
    `tau^(-1 - T)`. Below the glass temperature `T = 1` their mean diverges, so the walkers fall into ever deeper traps,
    the number of escapes grows as `t^T` instead of linearly, and the system ages without reaching equilibrium. The
    system has the places `walkers.x`, the depths `walkers.E`, and the escape count `escapes.renewals`.

    `simulate()` runs to time 10000 in frames 50 apart by default.

    Args:
        n_walkers:
            The number of independent walkers.

        temperature:
            The temperature, in units of the mean depth.

        tau0:
            The escape time from a trap of zero depth.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the first traps.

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
        - Bouchaud 1992
        - Monthus and Bouchaud 1996
        - Bertin 2021

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import TrapSystem
        >>> TrapSystem(n_walkers=10, temperature=0.8).prepare().system_.interactions[0].temperature
        0.8
    """

    _horizon = np.arange(201) * 50.0

    _topics = ('trap system', 'renewal process', 'aging', 'glass')

    def __init__(
        self,
        *,
        n_walkers: int = 500,
        temperature: float = 0.5,
        tau0: float = 1.0,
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
        self.n_walkers = n_walkers
        self.temperature = temperature
        self.tau0 = tau0

    def _build_system(self) -> System:
        """Return the walkers in traps of random depths and places."""
        rng = check_random_state(self.random_state)
        square = ContinuousSpace(n_dim=2)
        walkers = TrapWalkerElement(
            'walkers',
            x=rng.random((self.n_walkers, 2)),
            E=rng.exponential(1.0, self.n_walkers),
            n_members=self.n_walkers,
            space=square,
        )
        escapes = TrapEscapeInteraction('escapes', target='walkers', temperature=self.temperature, tau0=self.tau0)
        return System(self.label, elements=[walkers], interactions=[escapes], space=square)
