"""Continuum percolation, the clusters of random overlapping disks."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, check_random_state


class DiskElement(Element):
    """Disk of the plane at a position that no law moves.

    Args:
        label:
            The label of the disk or the group.

        x:
            The position of its centre.

        radius:
            The radius of the disk, which it is drawn with.

        n_members:
            The number of disks, or `None` for one.

        space:
            The plane of the disks, or `None` for none.

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import DiskElement
        >>> DiskElement('disk', x=(1.0, 2.0)).x
        (1.0, 2.0)
    """

    _visual = ('points', {'position': 'x', 'radius': 'radius', 'states': ()})

    def __init__(
        self,
        label: str,
        x: npt.ArrayLike = 0.0,
        radius: Annotated[float, RealSet.open(0, oo)] = 1.0,
        *,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.radius = radius


class ContinuumPercolationSystem(BaseSystem):
    """Overlapping disks at uniform positions in a square.

    Their clusters percolate near a filling of 1.13.

    The number of disks is `filling side^2 / (pi radius^2)`. The clusters of touching disks are read by
    `clusters(source, radius=radius)`, and a `sweep` varies `filling` and `random_state` for the spanning
    probability (Satz 2022 ch. 3). The system has the positions `disks.x`.

    Args:
        filling:
            The filling factor, the total area of the disks over the area of the square.

        side:
            The side of the square.

        radius:
            The radius of a disk.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the positions.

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
        - Satz 2022
        - Mertens and Moore 2012

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import ContinuumPercolationSystem
        >>> ContinuumPercolationSystem(filling=1.0, side=10.0).prepare().system_.elements[0].n_members
        32
    """

    _topics = ('percolation', 'disorder', 'clusters', 'static')

    def __init__(
        self,
        *,
        filling: float = 1.1,
        side: float = 60.0,
        radius: float = 1.0,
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
        self.filling = filling
        self.side = side
        self.radius = radius

    def _build_system(self) -> System:
        """Return the disks at uniform positions in the square."""
        size = round(self.filling * self.side**2 / (np.pi * self.radius**2))
        positions = check_random_state(self.random_state).uniform(0.0, self.side, (size, 2))
        square = ContinuousSpace(extent=[self.side, self.side])
        disks = DiskElement('disks', x=positions, radius=self.radius, n_members=size, space=square)
        return System(self.label, elements=[disks], space=square)
