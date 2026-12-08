"""Squirmers, spherical microswimmers driven by surface slip.

The squirmers are coupled through the flows they stir in a Stokes fluid.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, identity_matrix, matrix, oo
from sage.matrix.matrix0 import Matrix
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.particles import StokesianMobilityInteraction

POINTS = ('points', {'position': 'x', 'radius': 1.0})


class SquirmerElement(Element):
    """Spherical squirmers at the positions `x` that swim along the unit orientations `p`.

    The slip of its surface sets how it swims and stirs the fluid, and `SquirmerSlipInteraction` turns the slip of
    every squirmer into the motion of all of them.

    Args:
        label:
            The label of the squirmers.

        x:
            The initial positions, one row per squirmer or shared.

        p:
            The initial orientations, unit vectors, one row per squirmer or shared.

        n_members:
            The number of squirmers, or `None` for one.

        space:
            The continuous space of the squirmers, or `None` for none.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import SquirmerElement
        >>> SquirmerElement('swimmer', p=[0.0, 0.0, 1.0]).p
        [0.0, 0.0, 1.0]
    """

    _visual = POINTS

    def __init__(
        self,
        label: str,
        *,
        x: object = (0.0, 0.0, 0.0),
        p: object = (0.0, 0.0, 1.0),
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.p = p


class SquirmerSlipInteraction(StokesianMobilityInteraction):
    """Slip of spherical squirmers.

    The B1 and B2 modes make them swim and stir each other through the mobility.

    A squirmer of radius `a` with the tangential surface slip `B1 sin(theta) + B2 sin(theta) cos(theta)` about its
    orientation `p` (Lighthill 1952, Blake 1971) swims at `2 B1 / 3` along `p`. Far from it, the slip stirs the fluid as
    the stresslet `4 pi eta a^2 B2 (p p - I / 3)` and the potential dipole `B1 a^3 p / 3` (Ishikawa, Simmonds, and
    Pedley 2006). So `beta = B2 / B1 < 0` makes a pusher, which pushes fluid out along its axis, and `beta > 0` a
    puller, which draws it in. The flows of the other squirmers move every squirmer and turn it by half their vorticity,
    through `StokesianMobilityInteraction`. A Weeks-Chandler-Andersen repulsion of strength `epsilon` keeps the spheres
    apart, within `2^(1/6)` diameters of the current radius.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of squirmers.

        B1:
            The first slip mode, which sets the swimming speed `2 B1 / 3`.

        B2:
            The second slip mode, negative for pushers and positive for pullers.

        epsilon:
            The strength of the repulsion between spheres closer than `2^(1/6)` diameters.

        radius:
            The radius of the squirmers.

        viscosity:
            The viscosity of the fluid.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import SquirmerSlipInteraction
        >>> SquirmerSlipInteraction('slip', target='squirmers', B2=-5.0).B2
        -5.0
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        B1: float = 1.0,
        B2: float = 0.0,
        epsilon: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        radius: Annotated[float, RealSet.open(0, oo)] = 1.0,
        viscosity: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(
            label,
            target=target,
            orientation='p',
            velocity=self._get_swimming,
            stresslet=self._get_stresslet_of,
            dipole=self._get_dipole_of,
            potential=self._get_repulsion,
            radius=radius,
            viscosity=viscosity,
        )
        self.B1 = B1
        self.B2 = B2
        self.epsilon = epsilon

    def _get_swimming(self, namespace: SimpleNamespace) -> FreeModuleElement:
        """Return the swimming velocity `2 B1 p / 3`."""
        return 2 * namespace.B1 * namespace.target.p / 3

    def _get_stresslet_of(self, namespace: SimpleNamespace) -> Matrix:
        """Return the stresslet `4 pi eta a^2 B2 (p p - I / 3)`."""
        s = namespace
        heading = matrix(s.target.p).transpose()
        strength = 4 * math.pi * s.viscosity * s.radius**2 * s.B2
        return strength * (heading * heading.transpose() - identity_matrix(len(s.target.p)) / 3)

    def _get_dipole_of(self, namespace: SimpleNamespace) -> FreeModuleElement:
        """Return the potential dipole `B1 a^3 p / 3`."""
        return namespace.B1 * namespace.radius**3 * namespace.target.p / 3

    def _get_cutoff(self, namespace: SimpleNamespace) -> Expression:
        """Return the range `2^(1/6) 2 a` of the repulsion, from the current radius."""
        return 2 ** (7 / 6) * namespace.radius

    def _get_repulsion(self, namespace: SimpleNamespace, r: Expression) -> Expression:
        """Return the Weeks-Chandler-Andersen repulsion of spheres of diameter `2 a`.

        The repulsion is valid within the cutoff.
        """
        s = namespace
        ratio = 2 * s.radius / r
        return 4 * s.epsilon * (ratio**12 - ratio**6) + s.epsilon


class SquirmersSystem(BaseSystem):
    """Spherical squirmers that swim at `2 B1 / 3`.

    The squirmers stir each other as pushers or pullers.

    The squirmers start on a jittered cubic lattice of the spacing in an unbounded fluid, with random orientations.
    `beta = B2 / B1` sets the stresslet: pushers (`beta < 0`) draw their neighbours in from the sides and pullers (`beta
    > 0`) push them away. The system has the positions `squirmers.x` and orientations `squirmers.p`.

    `simulate()` runs to time 40 in frames 0.5 apart by default.

    Args:
        n_squirmers:
            The number of squirmers.

        B1:
            The first slip mode.

        beta:
            The ratio `B2 / B1` of the slip modes.

        radius:
            The radius of the squirmers.

        viscosity:
            The viscosity of the fluid.

        spacing:
            The spacing of the starting lattice.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the starting jitter and orientations.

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
        - Lighthill 1952
        - Blake 1971
        - Ishikawa, Simmonds, and Pedley 2006
        - te Vrugt and Wittkowski 2024

    Examples:
        >>> from skcomplex.systems.physics.active_matter import SquirmersSystem
        >>> SquirmersSystem(n_squirmers=8, beta=2.0).prepare().system_.interactions[0].B2
        3.0
    """

    _horizon = np.arange(81) * 0.5

    _topics = ('active matter', 'microswimmers', 'squirmers', 'hydrodynamics', 'stokes flow', 'pushers', 'pullers')

    def __init__(
        self,
        *,
        n_squirmers: int = 27,
        B1: float = 1.5,
        beta: float = -3.0,
        radius: float = 1.0,
        viscosity: float = 1.0,
        spacing: float = 5.0,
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
        self.n_squirmers = n_squirmers
        self.B1 = B1
        self.beta = beta
        self.radius = radius
        self.viscosity = viscosity
        self.spacing = spacing

    def _build_system(self) -> System:
        """Return the system of spherical squirmers that swim at `2 B1 / 3`."""
        rng = check_random_state(self.random_state)
        side = math.ceil(self.n_squirmers ** (1 / 3) - 1e-9)
        grid = np.stack(np.meshgrid(*[np.arange(side)] * 3, indexing='ij'), axis=-1).reshape(-1, 3)[: self.n_squirmers]
        positions = self.spacing * grid + rng.uniform(-0.1, 0.1, size=(self.n_squirmers, 3)) * self.spacing
        orientations = rng.standard_normal((self.n_squirmers, 3))
        orientations /= np.linalg.norm(orientations, axis=1, keepdims=True)
        squirmers = SquirmerElement('squirmers', x=positions, p=orientations, n_members=self.n_squirmers)
        slip = SquirmerSlipInteraction(
            'slip',
            target='squirmers',
            B1=self.B1,
            B2=self.beta * self.B1,
            radius=self.radius,
            viscosity=self.viscosity,
        )
        return System(self.label, elements=[squirmers], interactions=[slip], space=ContinuousSpace(n_dim=3))
