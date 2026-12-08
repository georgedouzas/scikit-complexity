"""Hydrodynamically coupled spheres.

Two Brownian spheres in blinking optical traps share one fluid.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.laws.utils import pulse_train
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role
from ..common.particles import StokesianMobilityInteraction

SPHERES = ('points', {'position': 'x', 'radius': 1.0})


class TrappedSphereElement(Element):
    """Colloidal sphere at the position `x`, held by an optical trap.

    The traps hold the centre of every trap.

    The sphere has no friction of its own. A mobility interaction moves it through the fluid it shares with the other
    spheres, and its trap is one of the forces the mobility turns into velocities.

    Args:
        label:
            The label of the sphere or the group.

        x:
            The initial position.

        n_members:
            The number of spheres, or `None` for one.

        space:
            The continuous space of the spheres, or `None` for none.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import TrappedSphereElement
        >>> TrappedSphereElement('bead', x=[3.0, 0.0]).x
        [3.0, 0.0]
    """

    _visual = SPHERES

    def __init__(
        self,
        label: str,
        *,
        x: npt.ArrayLike = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x


class BlinkingTrapsInteraction(StokesianMobilityInteraction):
    """Blinking optical traps on spheres that move through a shared fluid.

    The spheres move in steps of Brownian dynamics.

    Every sphere feels the harmonic force `-k (x - center)` of its own trap while the traps are on, for `on_time` of
    every period `on_time + off_time`, and no force while they are off. The mobility turns the forces on all spheres
    into their velocities, and the thermal energy `temperature` adds Brownian displacements whose correlations between
    spheres follow the same mobility, so spheres released from their traps diffuse together (Batchelor 1976). Every
    step lasts `dt`, and the time of the system counts steps.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of spheres.

        k:
            The stiffness of every trap.

        on_time:
            The time the traps stay on in every period.

        off_time:
            The time the traps stay off in every period.

        tensor:
            `'free-draining'`, `'oseen'`, or `'rotne-prager-yamakawa'`.

        root:
            `'cholesky'` or `'lanczos'`.

        radius:
            The radius of the spheres.

        viscosity:
            The viscosity of the fluid.

        temperature:
            The thermal energy `kT`.

        dt:
            The length of a step.

        center:
            The centre of the trap of every sphere, one row per sphere.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import BlinkingTrapsInteraction
        >>> BlinkingTrapsInteraction('tweezers', target='beads', off_time=0.2).form
        'map'
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        on_time: float = 1.0,
        off_time: float = 0.0,
        tensor: str = 'rotne-prager-yamakawa',
        root: str = 'cholesky',
        radius: Annotated[float, RealSet.open(0, oo)] = 1.0,
        viscosity: Annotated[float, RealSet.open(0, oo)] = 1.0,
        temperature: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        dt: Annotated[float, RealSet.open(0, oo)] = 0.01,
        center: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(
            label,
            target=target,
            tensor=tensor,
            form='map',
            force=self._get_trap_force,
            root=root,
            radius=radius,
            viscosity=viscosity,
            temperature=temperature,
            dt=dt,
        )
        self.k = k
        self.on_time = on_time
        self.off_time = off_time
        self.center = center

    def _get_trap_force(self, namespace: SimpleNamespace) -> FreeModuleElement:
        """Return the force of the trap of a sphere.

        The trap is switched off for `off_time` of every period.
        """
        s = namespace
        on = 1 if self.off_time == 0 else pulse_train(s.t * s.dt, self.on_time + self.off_time, self.on_time)
        return -s.k * on * (s.target.x - s.center)


class HydrodynamicallyCoupledTrapsSystem(BaseSystem):
    """Two Brownian spheres in blinking optical traps.

    The free motion of the spheres is correlated through the fluid.

    The traps hold the spheres at a distance `separation` along `x`, and switch off for `off_time` after every
    `on_time`. While they are off the spheres diffuse freely, and the force on one moves the other through the mobility,
    so their displacements correlate as `M_12 / M_11`. That is about `3 a / (2 r)` along the line of centres and `3 a /
    (4 r)` across it. The units are micrometres, seconds, and piconewtons, so the defaults are spheres of radius 1 um in
    water at room temperature, and each step of the system lasts `step` seconds. The system has the positions
    `spheres.x`, while the traps `tweezers` hold the centre `center` of every trap.

    `simulate()` runs to time 20000 in frames 1 apart by default.

    Args:
        separation:
            The distance between the centres of the traps.

        tensor:
            `'free-draining'`, `'oseen'`, or `'rotne-prager-yamakawa'`.

        root:
            `'cholesky'` or `'lanczos'`.

        radius:
            The radius of the spheres.

        viscosity:
            The viscosity of the fluid.

        kT:
            The thermal energy.

        k:
            The stiffness of the traps.

        on_time:
            The time the traps stay on in every period.

        off_time:
            The time the traps stay off in every period.

        step:
            The length of a step, in seconds.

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
        - Argun et al. 2021
        - Batchelor 1976
        - Rotne and Prager 1969
        - Magazzù et al. 2019

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import HydrodynamicallyCoupledTrapsSystem
        >>> HydrodynamicallyCoupledTrapsSystem(separation=4.0).prepare().system_.get_params()['tweezers__center']
        [[-2.0, 0.0], [2.0, 0.0]]
    """

    _horizon = np.arange(20001.0)

    _topics = ('brownian motion', 'hydrodynamics', 'optical tweezers', 'blinking traps', 'correlated noise')

    def __init__(
        self,
        *,
        separation: float = 3.0,
        tensor: str = 'rotne-prager-yamakawa',
        root: str = 'cholesky',
        radius: float = 1.0,
        viscosity: float = 0.001,
        kT: float = 0.0041,
        k: float = 0.2,
        on_time: float = 0.3,
        off_time: float = 0.1,
        step: float = 0.005,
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
        self.separation = separation
        self.tensor = tensor
        self.root = root
        self.radius = radius
        self.viscosity = viscosity
        self.kT = kT
        self.k = k
        self.on_time = on_time
        self.off_time = off_time
        self.step = step

    def _build_system(self) -> System:
        """Return two spheres in blinking traps that share one fluid."""
        centers = [[-self.separation / 2, 0.0], [self.separation / 2, 0.0]]
        plane = ContinuousSpace(n_dim=2)
        spheres = TrappedSphereElement('spheres', x=centers, n_members=2, space=plane)
        traps = BlinkingTrapsInteraction(
            'tweezers',
            target='spheres',
            k=self.k,
            on_time=self.on_time,
            off_time=self.off_time,
            tensor=self.tensor,
            root=self.root,
            radius=self.radius,
            viscosity=self.viscosity,
            temperature=self.kT,
            dt=self.step,
            center=centers,
        )
        return System(self.label, elements=[spheres], interactions=[traps], space=plane)
