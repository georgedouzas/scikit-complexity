"""Diffusion systems.

The module covers free, trapped, escaping, scaled, and speckle-driven Brownian particles, and noise conventions.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, exp, oo, sin, sqrt, vector
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import NoiseLaw, RateLaw, UpdateLaw
from ....core.components.laws.utils import pulse_train, where
from ....core.components.spaces import BaseSpace, ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SDESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state
from ...general.elements import PointElement
from ..common.particles import (
    POINTS,
    DoubleWellElement,
    DoubleWellInteraction,
    FrictionNoiseInteraction,
    InertiaInteraction,
    LangevinThermostatInteraction,
)

BROWNIAN_MOTION_SOLVER = SDESolver(dt=0.005)
SDE_SOLVER = SDESolver(dt=0.01)


class ModulatedParticleElement(Element):
    """Particles at the positions `x` in a box.

    Args:
        label:
            The label of the particles.

        x:
            The initial position, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import ModulatedParticleElement
        >>> ModulatedParticleElement('beads', x=5.0, n_members=10).x
        5.0
    """

    def __init__(self, label: str, *, x: object = 50.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class ModulatedNoiseInteraction(Interaction):
    """Noise whose amplitude grows across a box `[0, L]` whose walls reflect the particles.

    The noise amplitude is `sigma = s0 + ds (x / L - 1/2)`, read in the Itô, Stratonovich, or anti-Itô sense. The walls
    reflect the particles at every frame, so frames must be short against the time to cross the box. It is a colloid
    in a temperature gradient, or a particle whose mobility changes with its place.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles.

        s0:
            The noise amplitude at the middle of the box.

        ds:
            The change of the noise amplitude across the box.

        L:
            The length of the box.

        convention:
            The convention of the noise, `'ito'`, `'stratonovich'`, or `'anti-ito'`.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import ModulatedNoiseInteraction
        >>> ModulatedNoiseInteraction('noise', target='beads').ds
        1.8
    """

    _law_classes = (NoiseLaw, UpdateLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        s0: Annotated[float, RealSet.open(0, oo)] = 1.0,
        ds: float = 1.8,
        L: Annotated[float, RealSet.open(0, oo)] = 100.0,
        convention: str = 'anti-ito',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.s0 = s0
        self.ds = ds
        self.L = L
        self.convention = convention

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of the position of the target and its reflection at the walls.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x = s.target.x
        self.laws_ = [
            NoiseLaw(x, s.s0 + s.ds * (x / s.L - 0.5), convention=self.convention),
            UpdateLaw(x, where(x < 0, -x, where(x > s.L, 2 * s.L - x, x))),
        ]


class ScaledWalkerElement(Element):
    """Walkers at the positions `x`.

    Args:
        label:
            The label of the walkers.

        x:
            The initial position, one per walker or shared.

        n_members:
            The number of walkers, or `None` for one.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import ScaledWalkerElement
        >>> ScaledWalkerElement('walkers', x=1.0, n_members=10).x
        1.0
    """

    def __init__(self, label: str, *, x: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class ScaledNoiseInteraction(Interaction):
    """Noise whose diffusion coefficient `K alpha (t + t0)^(alpha - 1)` changes in time.

    The position follows `dx = sqrt(2 K alpha (t + t0)^(alpha - 1)) dW`, Brownian motion on the rescaled clock
    `t^alpha`. It is a tracer in a cooling or ageing medium, or a walker whose steps shrink or grow in time.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the walkers.

        K:
            The generalized diffusion coefficient.

        alpha:
            The anomalous diffusion exponent.

        t0:
            The time offset of the diffusion coefficient.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import ScaledNoiseInteraction
        >>> ScaledNoiseInteraction('noise', target='walkers', alpha=1.5).alpha
        1.5
    """

    _law_classes = (NoiseLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        K: Annotated[float, RealSet.open(0, oo)] = 1.0,
        alpha: Annotated[float, RealSet.open(0, oo)] = 0.5,
        t0: Annotated[float, RealSet.open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.K = K
        self.alpha = alpha
        self.t0 = t0

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of the position of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        self.laws_ = [NoiseLaw(s.target.x, sqrt(2 * s.K * s.alpha * (s.t + s.t0) ** (s.alpha - 1)))]


class OpticalTrapInteraction(Interaction):
    """Harmonic optical trap on overdamped particles.

    The potential is `sum_d k_d (x_d - c_d(t))^2 / 2` over every axis.

    The center oscillates as `c(t) = amplitude sin(2 pi frequency t)`, and a blinking trap is on for the first
    `duty` fraction of every `blink_period` and off for the rest. The force divides by the friction `gamma` of the
    particles, which the interaction `friction` holds, such as a `FrictionNoiseInteraction`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, whose positions are `x`.

        k:
            The stiffness along every axis.

        amplitude:
            The amplitude of the oscillation of the center along every axis.

        frequency:
            The frequency of the oscillation of the center.

        blink_period:
            The period of a blinking trap, or `None` for a trap that is always on.

        duty:
            The fraction of every blinking period during which the trap is on.

        friction:
            The label of the interaction that holds the friction `gamma` of the particles.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import OpticalTrapInteraction
        >>> OpticalTrapInteraction('tweezers', target='bead', k=[1.0, 0.25]).k
        [1.0, 0.25]
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Sequence[float] = (1.0,),
        amplitude: Sequence[float] = (0.0,),
        frequency: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        blink_period: float | None = None,
        duty: float = 0.5,
        friction: str = 'bath',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.amplitude = amplitude
        self.frequency = frequency
        self.blink_period = blink_period
        self.duty = duty
        self.friction = friction

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift of the positions of the target towards the center of the trap.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        x, gamma = s.target.x, getattr(s, self.friction).gamma
        wave = sin(2 * math.pi * s.frequency * t)
        on = 1 if self.blink_period is None else pulse_train(t, self.blink_period, self.duty * self.blink_period)
        rates = [
            -on * stiffness * (item - shift * wave) / gamma
            for stiffness, item, shift in zip(self.k, x, self.amplitude, strict=True)
        ]
        self.laws_ = [RateLaw(x, vector(SR, rates))]


class SpeckleFieldInteraction(Interaction):
    """Random optical speckle field of Gaussian hotspots.

    The field drags particles up its gradient at `u grad(I)`.

    The potential is `-u I(x)`, with the intensity `I(x) = sum_i I_i exp(-|x - c_i|^2 / d_i^2)` of hotspots whose
    centers, intensities relative to `strength`, and decay lengths are fixed when the field is created.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, whose positions are `x`.

        strength:
            The product `u I0` of the polarizability constant and the reference intensity.

        centers:
            The centers of the hotspots.

        intensities:
            The intensities of the hotspots in units of the reference intensity.

        lengths:
            The decay lengths of the hotspots.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import SpeckleFieldInteraction
        >>> SpeckleFieldInteraction(
        ...     'speckle', target='bead', centers=((0.0, 0.0),), intensities=(1.0,), lengths=(1.0,)
        ... ).strength
        1.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        strength: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        centers: tuple[tuple[float, float], ...] = (),
        intensities: tuple[float, ...] = (),
        lengths: tuple[float, ...] = (),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.strength = strength
        self.centers = centers
        self.intensities = intensities
        self.lengths = lengths

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift of the positions of the target up the gradient of the intensity.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x = context.target.x
        gradient = vector(SR, [0] * len(x))
        for center, height, length in zip(self.centers, self.intensities, self.lengths, strict=True):
            offset = x - vector(SR, center)
            gradient += -2 * height * exp(-offset.dot_product(offset) / length**2) * offset / length**2
        self.laws_ = [RateLaw(x, context.strength * gradient)]


class BeadElement(PointElement):
    """Bead drawn as a point at its position.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import BeadElement
        >>> BeadElement('bead', x=[0.0, 1.0]).x
        [0.0, 1.0]
    """

    _visual = POINTS


class BrownianParticleElement(Element):
    """Overdamped Brownian particle at the position `x`.

    A `ThermalNoiseInteraction` at the thermal energy `temperature` and the friction `gamma` makes it diffuse as
    `dx = sqrt(2 temperature / gamma) dW`.

    Args:
        label:
            The label of the particle or the group.

        x:
            The initial position.

        n_members:
            The number of particles, or `None` for one.

        space:
            The continuous space of the particles, or `None` for none.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import BrownianParticleElement
        >>> BrownianParticleElement('bead', x=1.0).x
        1.0
    """

    _visual = POINTS

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x


class ThermalNoiseInteraction(Interaction):
    """Thermal noise of overdamped particles, the random force `sqrt(2 gamma temperature) dW` over `gamma`.

    The friction `gamma` of every particle and the thermal energy `temperature` belong to the bath, so every
    component of the position diffuses with the coefficient `temperature / gamma`. It is a bead in water, a protein in a
    cell, or a pollen grain under a microscope.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle or the group.

        state:
            The name of the position of the target.

        temperature:
            The thermal energy of the bath.

        gamma:
            The friction of every particle, or one number for all.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import ThermalNoiseInteraction
        >>> ThermalNoiseInteraction('bath', target='beads', temperature=2.0).temperature
        2.0
    """

    _law_classes = (NoiseLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        temperature: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        gamma: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.temperature = temperature
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of the position of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        amplitude = sqrt(2 * context.gamma * context.temperature) / context.gamma
        self.laws_ = [NoiseLaw(getattr(context.target, self.state), amplitude)]


class BrownianMotionSystem(BaseSystem):
    """Free Brownian particles with or without inertia.

    With inertia they follow `m x'' = -gamma x' + sqrt(2 kT gamma) W`.

    With inertia the motion is ballistic, `<x^2> = kT t^2 / m`, below the momentum relaxation time `m / gamma`, and
    diffusive, `<x^2> = 2 kT t / gamma` per axis, above it. Without inertia it is diffusive at every time. The system
    has the positions `beads.x`.

    `simulate()` runs to time 10 in frames 0.1 apart by default.

    Args:
        n_particles:
            The number of particles.

        inertial:
            Whether the particles have inertia.

        m:
            The mass, used with inertia.

        gamma:
            The friction coefficient.

        kT:
            The thermal energy.

        n_dim:
            The number of dimensions.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the thermal initial velocities.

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
            The solver of the problem: `'auto'` for Euler-Maruyama with the step 0.005, the name of a solver, or a
            solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Argun et al. 2021
        - Li et al. 2010
        - Volpe and Volpe 2013

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import BrownianMotionSystem
        >>> type(BrownianMotionSystem(n_particles=10, inertial=False).prepare().system_.elements[0]).__name__
        'BrownianParticleElement'
    """

    _horizon = np.arange(101) * 0.1

    _topics = ('brownian motion', 'sde', 'diffusion', 'inertia')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        inertial: bool = True,
        m: float = 1.0,
        gamma: float = 1.0,
        kT: float = 1.0,
        n_dim: int = 1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BROWNIAN_MOTION_SOLVER,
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
        self.n_particles = n_particles
        self.inertial = inertial
        self.m = m
        self.gamma = gamma
        self.kT = kT
        self.n_dim = n_dim

    def _build_system(self) -> System:
        """Return free Brownian particles with or without inertia."""
        space = ContinuousSpace(n_dim=self.n_dim)
        start = np.zeros((self.n_particles, self.n_dim))
        if not self.inertial:
            beads = BrownianParticleElement(
                'beads',
                x=start,
                n_members=self.n_particles,
                space=space,
            )
            bath = ThermalNoiseInteraction('bath', target='beads', temperature=self.kT, gamma=self.gamma)
            return System(self.label, elements=[beads], interactions=[bath], space=space)
        velocities = check_random_state(self.random_state).normal(
            0.0,
            math.sqrt(self.kT / self.m),
            (self.n_particles, self.n_dim),
        )
        beads = BeadElement(
            'beads',
            x=start,
            values={"x'": velocities},
            n_members=self.n_particles,
            space=space,
        )
        inertia = InertiaInteraction('inertia', target='beads', mass=self.m)
        bath = LangevinThermostatInteraction('bath', target='beads', temperature=self.kT, gamma=self.gamma)
        return System(self.label, elements=[beads], interactions=[inertia, bath], space=space)


class OpticalTrapSystem(BaseSystem):
    """Overdamped particles in a harmonic optical trap.

    The trap is still, oscillating, or blinking.

    In a still trap every coordinate is normal with variance `kT / k` and relaxes in the time `gamma / k`. The system
    has the positions `beads.x`.

    `simulate()` runs to time 20 in frames 0.1 apart by default.

    Args:
        n_particles:
            The number of independent particles.

        k:
            The stiffness along each axis.

        gamma:
            The friction coefficient.

        kT:
            The thermal energy.

        amplitude:
            The amplitude of the oscillation of the center along each axis.

        frequency:
            The frequency of the oscillation of the center.

        blink_period:
            The period of a blinking trap, or `None` for a trap that is always on.

        duty:
            The fraction of every blinking period during which the trap is on.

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
        - Ashkin et al. 1986
        - Jones, Maragò, and Volpe 2015

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import OpticalTrapSystem
        >>> OpticalTrapSystem(n_particles=10, blink_period=2.0).prepare().system_.interactions[0].blink_period
        2.0
    """

    _horizon = np.arange(201) * 0.1

    _topics = ('brownian motion', 'sde', 'optical tweezers', 'forcing')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        k: Sequence[float] = (1.0, 0.25),
        gamma: float = 1.0,
        kT: float = 1.0,
        amplitude: Sequence[float] = (0.0, 0.0),
        frequency: float = 0.0,
        blink_period: float | None = None,
        duty: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.n_particles = n_particles
        self.k = k
        self.gamma = gamma
        self.kT = kT
        self.amplitude = amplitude
        self.frequency = frequency
        self.blink_period = blink_period
        self.duty = duty

    def _build_system(self) -> System:
        """Return the system of overdamped particles in a harmonic optical trap."""
        n_dim = len(self.k)
        beads = Element(
            'beads',
            values={'x': np.zeros((self.n_particles, n_dim))},
            n_members=self.n_particles,
        )
        trap = OpticalTrapInteraction(
            'tweezers',
            target='beads',
            k=list(self.k),
            amplitude=list(self.amplitude),
            frequency=self.frequency,
            blink_period=self.blink_period,
            duty=self.duty,
        )
        bath = FrictionNoiseInteraction('bath', target='beads', temperature=self.kT, gamma=self.gamma)
        return System(
            self.label,
            elements=[beads],
            interactions=[trap, bath],
            space=ContinuousSpace(n_dim=n_dim),
        )


class KramersEscapeSystem(BaseSystem):
    """Particles that escape over the barrier of `U = x^4 / 4 - x^2 / 2` by noise.

    The noise is thermal with the intensity `D`.

    The particles start in the left well, and they hop between the wells at the Kramers rate `sqrt(U''(-1) |U''(0)|) /
    (2 pi) exp(-1 / (4 D))`, which is `sqrt(2) / (2 pi) exp(-1 / (4 D))`. The system has the positions `particles.x`.

    `simulate()` runs to time 100 in frames 1 apart by default.

    Args:
        n_particles:
            The number of independent particles.

        D:
            The noise intensity.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the small initial spread in the left well.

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
        - Kramers 1940
        - Hänggi, Talkner, and Borkovec 1990
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import KramersEscapeSystem
        >>> KramersEscapeSystem(n_particles=10, D=0.2).prepare().system_.interactions[0].D
        0.2
    """

    _horizon = np.arange(101.0)

    _topics = ('noise', 'sde', 'escape', 'double well', 'rates')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        D: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.n_particles = n_particles
        self.D = D

    def _build_system(self) -> System:
        """Return the system of particles in a double well that start in the left well."""
        positions = -1.0 + check_random_state(self.random_state).normal(0.0, 0.1, self.n_particles)
        return System(
            self.label,
            elements=[DoubleWellElement('particles', x=positions, n_members=self.n_particles)],
            interactions=[DoubleWellInteraction('well', target='particles', amplitude=0.0, D=self.D)],
        )


class MultiplicativeNoiseSystem(BaseSystem):
    """Free particles in a box with position-dependent noise.

    The noise is read in the Itô, Stratonovich, or anti-Itô sense.

    Only the anti-Itô convention gives the flat stationary density of particles at thermal equilibrium without forces.
    The particles start at the middle of the box. The system has the positions `particles.x`.

    `simulate()` runs to time 100 in frames 0.05 apart by default.

    Args:
        n_particles:
            The number of independent particles.

        s0:
            The noise amplitude at the middle of the box.

        ds:
            The change of the noise amplitude across the box.

        L:
            The length of the box.

        convention:
            The convention of the noise, `'ito'`, `'stratonovich'`, or `'anti-ito'`.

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
        - Volpe and Wehr 2016

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import MultiplicativeNoiseSystem
        >>> MultiplicativeNoiseSystem(n_particles=10, convention='ito').prepare().system_.interactions[0].convention
        'ito'
    """

    _horizon = np.arange(2001) * 0.05

    _topics = ('noise', 'sde', 'multiplicative noise', 'spurious drift')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        s0: float = 1.0,
        ds: float = 1.8,
        L: float = 100.0,
        convention: str = 'anti-ito',
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.n_particles = n_particles
        self.s0 = s0
        self.ds = ds
        self.L = L
        self.convention = convention

    def _build_system(self) -> System:
        """Return the system of free particles in a box with position-dependent noise."""
        noise = ModulatedNoiseInteraction(
            'noise',
            target='particles',
            s0=self.s0,
            ds=self.ds,
            L=self.L,
            convention=self.convention,
        )
        return System(
            self.label,
            elements=[ModulatedParticleElement('particles', x=self.L / 2, n_members=self.n_particles)],
            interactions=[noise],
        )


class ScaledBrownianMotionSystem(BaseSystem):
    """Scaled Brownian motion, `dx = sqrt(2 K alpha (t + t0)^(alpha - 1)) dW`.

    Its mean squared displacement is `<x^2> ~ 2 K t^alpha`.

    The diffusion coefficient changes deterministically in time, which is the same as running Brownian motion on the
    rescaled clock `t^alpha`. The offset `t0` keeps the coefficient finite at the start. The system has the positions
    `walkers.x`.

    `simulate()` runs to time 10 in frames 0.1 apart by default.

    Args:
        n_particles:
            The number of independent walkers.

        alpha:
            The anomalous diffusion exponent, below 1 for subdiffusion and above 1 for superdiffusion.

        K:
            The generalized diffusion coefficient.

        t0:
            The time offset of the diffusion coefficient.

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
        - Lim and Muniandy 2002
        - Jeon et al. 2014

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import ScaledBrownianMotionSystem
        >>> ScaledBrownianMotionSystem(n_particles=10, alpha=1.5).prepare().system_.interactions[0].alpha
        1.5
    """

    _horizon = np.arange(101) * 0.1

    _topics = ('anomalous diffusion', 'sde', 'non-ergodic')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        alpha: float = 0.5,
        K: float = 1.0,
        t0: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.n_particles = n_particles
        self.alpha = alpha
        self.K = K
        self.t0 = t0

    def _build_system(self) -> System:
        """Return the system of walkers whose diffusion coefficient changes in time."""
        return System(
            self.label,
            elements=[ScaledWalkerElement('walkers', n_members=self.n_particles)],
            interactions=[ScaledNoiseInteraction('noise', target='walkers', K=self.K, alpha=self.alpha, t0=self.t0)],
        )


class DiffusionInASpeckleFieldSystem(BaseSystem):
    """Brownian particles in a random speckle field.

    The particles are trapped at hotspots for longer as the field grows stronger.

    The hotspots sit at random places in a square, with intensities `r^(-1/2)` and decay lengths `length r^(-1/2)` for
    independent uniform numbers `r`. The particles start at random places in the middle half of the square.

    The default strength 30 draws the particles into the hotspots over the first ten time units and lets them escape now
    and then, so from time 10 to 60 their mean squared displacement grows as `t^0.36`, a tenth of free diffusion. A
    strength of 100 or more traps every particle within the first frames and leaves only the rattling inside one
    hotspot, with a flat mean squared displacement. The system has the positions `beads.x`.

    `simulate()` runs to time 60 in frames 0.5 apart by default.

    Args:
        n_particles:
            The number of independent particles.

        n_hotspots:
            The number of hotspots.

        size:
            The side of the square of the hotspots.

        strength:
            The product `u I0` of the polarizability constant and the reference intensity.

        length:
            The reference decay length of the hotspots.

        D:
            The diffusion coefficient.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the hotspots and the initial positions.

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
        - Volpe, Volpe, and Gigan 2014

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import DiffusionInASpeckleFieldSystem
        >>> len(DiffusionInASpeckleFieldSystem(n_particles=5, n_hotspots=3).prepare().system_.interactions[0].centers)
        3
    """

    _horizon = np.arange(121) * 0.5

    _topics = ('anomalous diffusion', 'sde', 'optical forces', 'disorder')

    def __init__(
        self,
        *,
        n_particles: int = 100,
        n_hotspots: int = 50,
        size: float = 100.0,
        strength: float = 30.0,
        length: float = 10.0,
        D: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.n_particles = n_particles
        self.n_hotspots = n_hotspots
        self.size = size
        self.strength = strength
        self.length = length
        self.D = D

    def _build_system(self) -> System:
        """Return the system of Brownian particles in a random speckle field."""
        rng = check_random_state(self.random_state)
        centers = rng.uniform(0.0, self.size, (self.n_hotspots, 2))
        intensities = (1 - rng.random(self.n_hotspots)) ** -0.5
        lengths = self.length * (1 - rng.random(self.n_hotspots)) ** -0.5
        speckle = SpeckleFieldInteraction(
            'speckle',
            target='beads',
            strength=self.strength,
            centers=tuple((float(x), float(y)) for x, y in centers),
            intensities=tuple(float(item) for item in intensities),
            lengths=tuple(float(item) for item in lengths),
        )
        positions = rng.uniform(self.size / 4, 3 * self.size / 4, (self.n_particles, 2))
        beads = Element('beads', values={'x': positions}, n_members=self.n_particles)
        return System(
            self.label,
            elements=[beads],
            interactions=[speckle, FrictionNoiseInteraction('bath', target='beads', temperature=self.D)],
            space=ContinuousSpace(n_dim=2),
        )
