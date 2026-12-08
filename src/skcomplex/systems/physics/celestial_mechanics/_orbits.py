"""Celestial mechanics systems of bodies orbiting under gravity.

`FIGURE_EIGHT` holds the gravitational constant, masses, positions, and velocities of the figure-eight orbit.
`INNER_SOLAR_SYSTEM` holds the gravitational constant, masses, positions, and velocities of the Sun and the inner
planets.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import itertools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, cos, oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.spaces import ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver, SymplecticSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...physics.common.mechanics import HamiltonianInteraction
from ..common.particles import InertiaInteraction
from .types import Preset

FIGURE_EIGHT: Preset = (
    1.0,
    [1.0, 1.0, 1.0],
    [[-0.97000436, 0.24308753], [0.97000436, -0.24308753], [0.0, 0.0]],
    [[0.466203685, 0.43236573], [0.466203685, 0.43236573], [-0.93240737, -0.86473146]],
)
INNER_SOLAR_SYSTEM: Preset = (
    4 * math.pi**2,
    [1.0, 1.66e-7, 2.45e-6, 3.0e-6, 3.23e-7],
    [[0.0, 0.0], [0.387, 0.0], [0.723, 0.0], [1.0, 0.0], [1.524, 0.0]],
    [
        [0.0, 0.0],
        [0.0, 2 * math.pi / math.sqrt(0.387)],
        [0.0, 2 * math.pi / math.sqrt(0.723)],
        [0.0, 2 * math.pi],
        [0.0, 2 * math.pi / math.sqrt(1.524)],
    ],
)
PRESETS = {'figure_eight': FIGURE_EIGHT, 'inner_solar_system': INNER_SOLAR_SYSTEM}
TWO_BODY_ORBIT_SOLVER = SymplecticSolver(order=4)
RESTRICTED_THREE_BODY_SOLVER = RungeKuttaSolver()


def _get_star(**_: float) -> list[list[float]]:
    """Return the position of the star at the origin of the relative coordinate."""
    return [[0.0, 0.0]]


class KeplerBodyElement(Element):
    """Planet at `(x, y)` relative to a heavy star, with canonical momenta `(px, py)`.

    The planet is that of the Kepler problem.

    The star sits at the origin, and its mass and the gravitational constant are parameters of the Hamiltonian.

    Args:
        label:
            The label of the planet.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        px:
            The initial first momentum per unit mass.

        py:
            The initial second momentum per unit mass.

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import KeplerBodyElement
        >>> KeplerBodyElement('planet', x=5.0).x
        5.0
    """

    _visual = ('bodies', {'positions': ('x', 'y'), 'trail': None, 'marks': _get_star})

    def __init__(
        self,
        label: str,
        *,
        x: float = 10.0,
        y: float = 0.0,
        px: float = 0.0,
        py: float = 10.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.px = px
        self.py = py


def _get_primaries(mu: float, **_: float) -> list[list[float]]:
    """Return the positions of the two primaries in the rotating frame."""
    return [[-mu, 0.0], [1 - mu, 0.0]]


class RotatingFrameBodyElement(Element):
    """Light body at `(x, y)` with canonical momenta `(px, py)` in a rotating frame.

    The frame rotates with two primaries.

    The momenta are `px = x' - y` and `py = y' + x` for the unit angular velocity of the frame. The primaries of masses
    `1 - mu` and `mu` sit at `(-mu, 0)` and `(1 - mu, 0)`, where `mu` is a parameter of
    `RotatingFrameMotionInteraction`.

    Args:
        label:
            The label of the body.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        px:
            The initial first momentum.

        py:
            The initial second momentum.

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import RotatingFrameBodyElement
        >>> RotatingFrameBodyElement('body', py=0.1).py
        0.1
    """

    _visual = ('bodies', {'positions': ('x', 'y'), 'trail': None, 'marks': _get_primaries})

    def __init__(
        self,
        label: str,
        *,
        x: float = 0.5,
        y: float = 0.0,
        px: float = 0.0,
        py: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.px = px
        self.py = py


class SitnikovBodyElement(Element):
    """Light body at the height `z` on the axis of two equal primaries.

    The axis runs through the centre of mass of the primaries. The vertical velocity is `z'`.

    Args:
        label:
            The label of the body.

        z:
            The initial height.

        values:
            Further values by name, such as an initial velocity named with a prime, or `None`.

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import SitnikovBodyElement
        >>> SitnikovBodyElement('body', z=0.2).z
        0.2
    """

    def __init__(
        self,
        label: str,
        *,
        z: float = 0.5,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.z = z


class SitnikovGravityInteraction(Interaction):
    """Pull of two equal primaries on a light body on their axis, `z'' = -dV/dz`.

    The primaries of mass 1/2 sit at the distance `r(t) = (1 - e cos t) / 2` from the axis, with the eccentricity `e` of
    their orbits, so the body at the height `z` has the potential `V = -1 / sqrt(z² + r(t)²)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the body.

        e:
            The eccentricity of the primaries' orbits.

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import SitnikovGravityInteraction
        >>> SitnikovGravityInteraction('gravity', target='body', e=0.1).e
        0.1
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, e: Annotated[float, RealSet.closed_open(0, oo)] = 0.0) -> None:
        super().__init__(label)
        self.target = target
        self.e = e

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the height of the body.

        Args:
            context:
                The namespace of the body, the time `t`, and the eccentricity.
        """
        super()._prepare(context)
        body, t = context.target, context.t
        height = SR.symbol('_z')
        distance = (1 - context.e * cos(t)) / 2
        potential = -1 / sqrt(height**2 + distance**2)
        self.laws_ = [RateLaw(body.z.diff(t, 2), -potential.diff(height).subs({height: body.z}))]


class GravityInteraction(Interaction):
    """Newtonian gravity between two particles.

    The energy is `-G * m_first * m_second / |x_first - x_second|`, and its gradient moves both particles: the first
    follows `x_first'' = -G m_second (x_first - x_second) / |x_first - x_second|³` and the second the opposite pull
    `x_second'' = G m_first (x_first - x_second) / |x_first - x_second|³`, with the masses of the interactions
    `inertia`.

    Args:
        label:
            The label of the interaction.

        first:
            The path of the first particle.

        second:
            The path of the second particle.

        G:
            The gravitational constant.

        inertia:
            The labels of the interactions that hold the masses of the first and of the second particle, such as
            an `InertiaInteraction`.

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics._orbits import GravityInteraction
        >>> GravityInteraction('gravity', first='sun', second='earth', G=1.0).G
        1.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        first: Role,
        second: Role,
        G: Annotated[float, RealSet.open(0, oo)] = 1.0,
        inertia: tuple[str, str] = ('first_inertia', 'second_inertia'),
    ) -> None:
        super().__init__(label)
        self.first = first
        self.second = second
        self.G = G
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the accelerations of the positions `x` of both particles.

        Args:
            context:
                The namespace of the particles, the time `t`, and the parameters.
        """
        super()._prepare(context)
        first, second = context.first, context.second
        gap = first.x - second.x
        pull = context.G * gap / sqrt(gap.dot_product(gap)) ** 3
        t = context.t
        first_mass, second_mass = (getattr(context, label).mass for label in self.inertia)
        self.laws_ = [RateLaw(first.x.diff(t, 2), -second_mass * pull), RateLaw(second.x.diff(t, 2), first_mass * pull)]


def _get_kepler_energy(body: SimpleNamespace, params: SimpleNamespace) -> Expression:
    """Return the energy `|p|^2 / 2 - G M / |q|` per unit mass of a planet.

    The planet moves relative to its star, and the parameters hold `G` and the mass `M` of the star.
    """
    return (body.px**2 + body.py**2) / 2 - params.G * params.mass / sqrt(body.x**2 + body.y**2)


def _get_planet_energy(s: SimpleNamespace) -> Expression:
    """Return the energy per unit mass of the planet of a system, from its state and the parameters of the gravity."""
    return _get_kepler_energy(s.planet, s.gravity)


class TwoBodyOrbitSystem(BaseSystem):
    """A light planet orbiting a heavy star under Newtonian gravity.

    The system is the Kepler problem of their separation.

    The planet moves in the coordinate `(x, y)` relative to the star with the canonical momenta `(px, py)` per unit
    mass, under the Hamiltonian `H = (px² + py²) / 2 - G M / sqrt(x² + y²)`, which is separable. The energy and the
    angular momentum `x py - y px` are conserved, and a bound orbit is an ellipse with the star at a focus. The system
    has the coordinates `planet.x` and `planet.y` and the momenta `planet.px` and `planet.py`.

    `simulate()` runs to time 6 in frames 0.01 apart by default.

    Args:
        eccentricity:
            The eccentricity of the orbit, between 0 for a circle and 1 for an escape.

        G:
            The gravitational constant.

        mass:
            The mass of the star.

        radius:
            The distance of the planet from the star at its closest approach.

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
        - Kepler 1609
        - Newton 1687

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import TwoBodyOrbitSystem
        >>> [element.label for element in TwoBodyOrbitSystem().prepare().system_.elements]
        ['planet']
    """

    _horizon = np.arange(601) * 0.01

    _topics = ('mechanics', 'ode', 'gravity', 'hamiltonian')

    def __init__(
        self,
        *,
        eccentricity: float = 0.0,
        G: float = 1.0,
        mass: float = 1000.0,
        radius: float = 10.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('planet.energy', _get_planet_energy),),
        invariants: Mapping[str, float] | None = {'planet.energy': 1e-06},
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TWO_BODY_ORBIT_SOLVER,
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
        self.eccentricity = eccentricity
        self.G = G
        self.mass = mass
        self.radius = radius

    @staticmethod
    def _get_kepler_hamiltonian(s: SimpleNamespace) -> Expression:
        """Return the Hamiltonian of the Kepler problem of the target."""
        return _get_kepler_energy(s.target, s)

    def _build_system(self) -> System:
        """Return the system of a light planet orbiting a heavy star, integrated by the symplectic Yoshida method."""
        speed = float(np.sqrt(self.G * self.mass * (1 + self.eccentricity) / self.radius))
        return System(
            self.label,
            elements=[KeplerBodyElement('planet', x=self.radius, y=0.0, px=0.0, py=speed)],
            interactions=[
                HamiltonianInteraction(
                    'gravity',
                    target='planet',
                    coordinates=('x', 'y'),
                    momenta=('px', 'py'),
                    hamiltonian=self._get_kepler_hamiltonian,
                    params={'G': self.G, 'mass': self.mass},
                ),
            ],
        )


class NBodySystem(BaseSystem):
    """Bodies in the plane that attract each other pairwise by Newtonian gravity.

    The preset `'figure_eight'` is the periodic orbit of three equal masses found by Chenciner and Montgomery, with
    period 6.3259 for `G = 1`. The preset `'inner_solar_system'` is the Sun with Mercury, Venus, the Earth, and Mars on
    circular orbits, in astronomical units and years, with `G = 4 π²`. Masses, positions, velocities, or `G` given
    explicitly replace those of the preset. The system has the particles `body_<i>` in two dimensions, and the
    interaction `inertia_<i>` holds the mass of `body_<i>`.

    `simulate()` runs to time 6.33 in frames 0.01 apart by default.

    Args:
        preset:
            `'figure_eight'` or `'inner_solar_system'`.

        masses:
            The masses of the bodies, or `None` for those of the preset.

        positions:
            The initial positions of the bodies, or `None` for those of the preset.

        velocities:
            The initial velocities of the bodies, or `None` for those of the preset.

        G:
            The gravitational constant, or `None` for that of the preset.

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

    Raises:
        ValidationError:
            The preset is unknown.

    References:
        - Argun et al. 2021
        - Dilão 2023
        - Chenciner and Montgomery 2000

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import NBodySystem
        >>> len(NBodySystem(preset='inner_solar_system').prepare().system_.interactions)
        15
    """

    _horizon = np.arange(634) * 0.01

    _topics = ('mechanics', 'ode', 'gravity', 'chaos')

    def __init__(
        self,
        *,
        preset: str = 'figure_eight',
        masses: Sequence[float] | None = None,
        positions: Sequence[Sequence[float]] | None = None,
        velocities: Sequence[Sequence[float]] | None = None,
        G: float | None = None,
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
        self.preset = preset
        self.masses = masses
        self.positions = positions
        self.velocities = velocities
        self.G = G

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The preset is unknown, named in the message.
        """
        super()._check()
        if self.preset not in PRESETS:
            error_msg = (
                f'The preset of {self._get_owner()} is {self.preset!r}. Use one of {", ".join(sorted(PRESETS))}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of bodies in the plane that attract pairwise by Newtonian gravity."""
        preset_G, preset_masses, preset_positions, preset_velocities = PRESETS[self.preset]
        masses = preset_masses if self.masses is None else self.masses
        positions = preset_positions if self.positions is None else self.positions
        velocities = preset_velocities if self.velocities is None else self.velocities
        G = preset_G if self.G is None else self.G
        bodies = [
            Element(f'body_{index}', values={'x': list(position), "x'": list(velocity)})
            for index, (position, velocity) in enumerate(zip(positions, velocities, strict=True))
        ]
        inertias = [
            InertiaInteraction(f'inertia_{index}', target=f'body_{index}', mass=mass)
            for index, mass in enumerate(masses)
        ]
        attractions = [
            GravityInteraction(
                f'gravity_{first}_{second}',
                first=f'body_{first}',
                second=f'body_{second}',
                G=G,
                inertia=(f'inertia_{first}', f'inertia_{second}'),
            )
            for first, second in itertools.combinations(range(len(bodies)), 2)
        ]
        return System(
            self.label,
            elements=bodies,
            interactions=[*inertias, *attractions],
            space=ContinuousSpace(n_dim=2),
        )


def _get_rotating_frame_energy(body: SimpleNamespace, motion: SimpleNamespace) -> Expression:
    """Return the Hamiltonian of a light body in the frame rotating with two primaries.

    The frame rotates at unit angular velocity, and `motion` holds the mass fraction `mu` of the lighter primary.
    """
    mu = motion.mu
    first = sqrt((body.x + mu) ** 2 + body.y**2)
    second = sqrt((body.x - 1 + mu) ** 2 + body.y**2)
    kinetic = (body.px**2 + body.py**2) / 2 + body.y * body.px - body.x * body.py
    return kinetic - (1 - mu) / first - mu / second


def _get_body_energy(s: SimpleNamespace) -> Expression:
    """Return the energy of the light body of a system, from its state and the mass fraction of its motion."""
    return _get_rotating_frame_energy(s.body, s.motion)


class RotatingFrameMotionInteraction(Interaction):
    """Motion of a light body in the frame that rotates with two primaries.

    The coordinates `(x, y)` and the momenta `(px, py)` of the target follow Hamilton's equations `q' = dH/dp` and
    `p' = -dH/dq` of `H = (px² + py²) / 2 + y px - x py - (1 - mu) / r1 - mu / r2`, with the distances `r1` and `r2` to
    the primaries at `(-mu, 0)` and `(1 - mu, 0)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the light body.

        mu:
            The mass of the lighter primary, as a fraction of the total.

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import RotatingFrameMotionInteraction
        >>> RotatingFrameMotionInteraction('motion', target='body', mu=0.1).mu
        0.1
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, mu: Annotated[float, RealSet.open(0, oo)] = 0.01215) -> None:
        super().__init__(label)
        self.target = target
        self.mu = mu

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the coordinates and the momenta of the light body.

        Args:
            context:
                The namespace of the light body and the time `t`.
        """
        super()._prepare(context)
        body = context.target
        t = context.t
        names = ('x', 'y', 'px', 'py')
        values = [getattr(body, name) for name in names]
        symbols = [SR.symbol(f'_{name}') for name in names]
        x, y, px, py = symbols
        hamiltonian = _get_rotating_frame_energy(SimpleNamespace(x=x, y=y, px=px, py=py), context)
        back = dict(zip(symbols, values, strict=True))
        rates = [hamiltonian.diff(px), hamiltonian.diff(py), -hamiltonian.diff(x), -hamiltonian.diff(y)]
        self.laws_ = [RateLaw(value.diff(t), rate.subs(back)) for value, rate in zip(values, rates, strict=True)]


class RestrictedThreeBodySystem(BaseSystem):
    """A light body moving in the plane of two primaries on circular orbits.

    The body moves in the frame that rotates with the primaries.

    The primaries of masses `1 - μ` and `μ` sit at `(-μ, 0)` and `(1 - μ, 0)`, and the light body moves under the
    Hamiltonian `H = (px² + py²) / 2 + y px - x py - (1 - μ) / r1 - μ / r2` of the rotating frame, with the momenta
    `px = x' - y` and `py = y' + x`. Its terms `y px - x py` couple the coordinates and the momenta, so the Hamiltonian
    is not separable. It equals minus half the Jacobi constant `x² + y² + 2 (1 - μ) / r1 + 2 μ / r2 - x'² - y'²`, which
    is conserved. The default `μ` is that of the Earth and the Moon.

    The default start has the Jacobi constant 2.835, below that of the neck towards the Moon, and its orbit is chaotic:
    it passes near the Moon after 3.5 time units and wanders between the two primaries, with a Lyapunov exponent near
    0.2. Starts of a larger constant are confined around the Earth, such as `vy = 0.8` with the constant 3.52, which
    traces a regular precessing rosette. The system has the coordinates `body.x` and `body.y` and the momenta `body.px`
    and `body.py`.

    `simulate()` runs to time 20 in frames 0.02 apart by default.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        vx:
            The initial first velocity.

        vy:
            The initial second velocity.

        mu:
            The mass of the lighter primary, as a fraction of the total.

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
        - Dilão 2023
        - Szebehely 1967

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import RestrictedThreeBodySystem
        >>> RestrictedThreeBodySystem(mu=0.1).prepare().system_.interactions[0].mu
        0.1
    """

    _horizon = np.arange(1001) * 0.02

    _topics = ('mechanics', 'ode', 'gravity', 'chaos', 'rotating frame', 'hamiltonian')

    def __init__(
        self,
        *,
        x: float = 0.5,
        y: float = 0.0,
        vx: float = 0.0,
        vy: float = 1.15,
        mu: float = 0.01215,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('body.energy', _get_body_energy),),
        invariants: Mapping[str, float] | None = {'body.energy': 1e-06},
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = RESTRICTED_THREE_BODY_SOLVER,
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
        self.y = y
        self.vx = vx
        self.vy = vy
        self.mu = mu

    def _build_system(self) -> System:
        """Return the system of a light body in the frame that rotates with two primaries."""
        body = RotatingFrameBodyElement(
            'body',
            x=self.x,
            y=self.y,
            px=self.vx - self.y,
            py=self.vy + self.x,
        )
        motion = RotatingFrameMotionInteraction('motion', target='body', mu=self.mu)
        return System(self.label, elements=[body], interactions=[motion])


class SitnikovSystem(BaseSystem):
    """A light body moving on the axis through the mass centre of two equal primaries.

    The axis is normal to their orbit.

    The primaries of mass 1/2 orbit their centre of mass with unit mean separation and period `2π`, at distance `r(t) =
    (1 - e cos t) / 2` from it to first order in the eccentricity `e`, and the light body follows `z'' = -z / (z² +
    r(t)²)^(3/2)`. For circular primaries the energy `z'²/2 - 1 / √(z² + 1/4)` is conserved and the motion is
    integrable, and eccentric primaries make bounded orbits chaotic. The system has the height `body.z` and the vertical
    velocity `body.z'`.

    `simulate()` runs to time 50 in frames 0.05 apart by default.

    Args:
        z:
            The initial height above the plane of the primaries.

        vz:
            The initial vertical velocity.

        e:
            The eccentricity of the primaries' orbits.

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
        - Dilão 2023
        - Sitnikov 1960

    Examples:
        >>> from skcomplex.systems.physics.celestial_mechanics import SitnikovSystem
        >>> SitnikovSystem(e=0.1).prepare().system_.interactions[0].e
        0.1
    """

    _horizon = np.arange(1001) * 0.05

    _topics = ('mechanics', 'ode', 'second order', 'gravity', 'chaos')

    def __init__(
        self,
        *,
        z: float = 0.5,
        vz: float = 0.0,
        e: float = 0.0,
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
        self.z = z
        self.vz = vz
        self.e = e

    def _build_system(self) -> System:
        """Return the system of a light body on the axis of two equal primaries."""
        return System(
            self.label,
            elements=[SitnikovBodyElement('body', z=self.z, values={"z'": self.vz})],
            interactions=[SitnikovGravityInteraction('gravity', target='body', e=self.e)],
        )
