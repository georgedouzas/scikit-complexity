"""
# Hénon-Heiles

A star orbiting in a triangular galactic potential: at low energy its orbit is a regular rosette, while at energy
`1 / 8` and above many orbits wander chaotically, and the Poincaré section shows islands of order in a sea of chaos.
"""

# %%
# The star starts on the line `x = 0` with the energy `E = 1 / 8`. The default blueprint draws the whole path
# of the star in the plane.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, cos, sqrt, var, vector

from shared.checks import check_system, expect_error
from shared.general.mechanics import EulerLagrangeInteraction
from shared.physics.mechanics import HamiltonianInteraction, noether, poisson_brackets
from skcomplex.analysis import invariants, section
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver, SymplecticSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import AnalysisError, ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Period

SYMPLECTIC_SOLVER = SymplecticSolver(order=4, dt=0.01)


class HenonHeilesElement(Element):
    """Star in the Hénon-Heiles potential `V = (x^2 + y^2) / 2 + x^2 y - y^3 / 3`.

    The star has the canonical momenta `px, py`.

    The coordinates and the momenta are states of order 1, which a Hamiltonian interaction moves. Below the escape
    energy `1 / 6` the motion is regular for small energies and mostly chaotic near the escape energy.

    Args:
        label:
            The label of the star.

        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        px:
            The initial first momentum.

        py:
            The initial second momentum.
    """

    _visual = ('bodies', {'positions': ('x', 'y'), 'trail': None})

    def __init__(self, label: str, *, x: float = 0.0, y: float = 0.1, px: float = 0.35, py: float = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.px = px
        self.py = py


def _get_henon_heiles_energy(star: SimpleNamespace) -> Expression:
    """Return the Hénon-Heiles energy of a star.

    The energy is `(px² + py²) / 2 + (x² + y²) / 2 + x² y - y³ / 3`.
    """
    kinetic = (star.px**2 + star.py**2) / 2
    return kinetic + (star.x**2 + star.y**2) / 2 + star.x**2 * star.y - star.y**3 / 3


class HenonHeilesSystem(BaseSystem):
    """The Hénon-Heiles system of a star in a galactic potential.

    The motion is chaotic at higher energies.

    The star moves under the Hamiltonian `H = (px² + py²) / 2 + (x² + y²) / 2 + x² y - y³ / 3`, which is conserved. The
    system has the coordinates `star.x` and `star.y` and their momenta `star.px` and `star.py`.

    Args:
        x:
            The initial first coordinate.

        y:
            The initial second coordinate.

        px:
            The initial first momentum.

        py:
            The initial second momentum.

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
        - Hénon and Heiles 1964
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'hamiltonian')

    def __init__(
        self,
        *,
        x: float = 0.0,
        y: float = 0.1,
        px: float = 0.35,
        py: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('energy', _get_henon_heiles_energy, element='star'),),
        invariants: Mapping[str, float] | None = {'star.energy': 1e-06},
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SYMPLECTIC_SOLVER,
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
        self.px = px
        self.py = py

    @staticmethod
    def _get_henon_heiles_hamiltonian(s: SimpleNamespace) -> Expression:
        """Return the Hénon-Heiles Hamiltonian of the star."""
        return _get_henon_heiles_energy(s.get_value('star'))

    def _build_system(self) -> System:
        """Return the system of a star in a galactic potential, integrated by the symplectic Yoshida method."""
        return System(
            self.label,
            components=[
                HenonHeilesElement('star', x=self.x, y=self.y, px=self.px, py=self.py),
                HamiltonianInteraction(
                    'motion',
                    target='star',
                    coordinates=('x', 'y'),
                    momenta=('px', 'py'),
                    hamiltonian=self._get_henon_heiles_hamiltonian,
                ),
            ],
        )


SYSTEM = 'henon_heiles'
ENERGY = 1 / 8


def start(y, py, energy=ENERGY):
    """Return the Hénon-Heiles system started on `x = 0` at a given energy."""
    px = np.sqrt(2 * energy - py**2 - y**2 + 2 * y**3 / 3)
    return HenonHeilesSystem(x=0.0, y=y, px=px, py=py)


observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
trajectory = start(-0.1, 0.0).prepare().simulate(observers=[observer], horizon=np.arange(2001) * 0.05)

# %%
# Poincaré section
# ----------------
# Each orbit is recorded at its upward crossings of `x = 0`. Regular orbits lie on invariant tori and should trace
# closed curves around islands, while chaotic orbits should scatter over a connected sea between them.

fig, ax = plt.subplots(figsize=(6, 5))
for y in np.linspace(-0.3, 0.45, 12):
    points = section(start(y, 0.0), kind_params={'state': 'star.x', 'value': 0.0, 'until': 2000})
    ax.plot(points.values['star.y'], points.values['star.py'], '.', markersize=1.5)
ax.set_xlabel('y')
ax.set_ylabel('p_y')
ax.set_title('Poincaré section at x = 0, E = 1/8')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the star keeps its energy and stays bounded below the
# escape energy, and the mechanics it is built on hold: a Hamiltonian interaction gives the rates of its
# canonical pairs and sums with couplings, `noether` finds the broken translation of the Hénon-Heiles
# Hamiltonian and the charges of a Kepler orbit and of a rotating frame, and `poisson_brackets` brackets the
# angular momentum.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(start(-0.1, 0.0))
bound = HenonHeilesSystem().prepare().simulate(horizon=np.arange(4001) * 0.05)
x, y, px, py = (bound.get_values(name) for name in ('star.x', 'star.y', 'star.px', 'star.py'))
energy = (px**2 + py**2 + x**2 + y**2) / 2 + x**2 * y - y**3 / 3
assert np.abs(energy - energy[0]).max() < 1e-6
np.testing.assert_allclose(bound.get_values('star.energy'), energy)
long = HenonHeilesSystem(x=0.0, y=0.0, px=math.sqrt(2 / 12), py=0.0).prepare().simulate(horizon=200.0)
x, y = (np.asarray(long.get_values(name)) for name in ('star.x', 'star.y'))
energy = np.asarray(long.get_values('star.energy'))
assert math.isclose(energy[0], 1 / 12, rel_tol=1e-6)
assert np.hypot(x, y).max() < 1.0
assert np.ptp(energy) < 1e-6

# The canonical rates of a Hamiltonian interaction.


class _OscillatorElement(Element):
    """Element with a canonical pair."""

    def __init__(self, label: str, *, q: object = 1.0, p: object = 0.0) -> None:
        super().__init__(label)
        self.q = q
        self.p = p


class _RotorElement(Element):
    """Element with an angle and its momentum."""

    def __init__(self, label: str, *, q: Annotated[object, Period(2 * np.pi)] = 0.0, p: object = 2.0) -> None:
        super().__init__(label)
        self.q = q
        self.p = p


class _SpringCouplingInteraction(HamiltonianInteraction):
    """Spring between the coordinates of two oscillators, whose Hamiltonian holds only the coupling energy."""

    def __init__(self, label: str, *, first: str, second: str) -> None:
        super().__init__(label, target=first)
        self.first = first
        self.second = second

    def _get_hamiltonian(self, s):
        """Return the energy of the spring."""
        return 0.5 * (s.get_value(f'{self.first}.q') - s.get_value(f'{self.second}.q')) ** 2


q, p, m, k, t = var('q p m k t')
oscillator = HamiltonianInteraction(
    'oscillator',
    target='mass',
    hamiltonian=lambda s: s.get_value('mass.p') ** 2 / (2 * m) + k * s.get_value('mass.q') ** 2 / 2,
)
laws = oscillator._prepare_in(SimpleNamespace(target=SimpleNamespace(q=q, p=p), t=t)).laws_
params = [law.get_params() for law in laws]
assert [type(law) for law in laws] == [DynamicLaw, DynamicLaw]
assert params[0]['target'] is q
assert bool(params[0]['rate'] == p / m)
assert params[1]['target'] is p
assert bool(params[1]['rate'] == -k * q)
q1, q2, p1, p2 = var('q1 q2 p1 p2')
kepler = HamiltonianInteraction(
    'kepler',
    target='body',
    hamiltonian=lambda s: (
        s.get_value('body.p').dot_product(s.get_value('body.p')) / 2
        + s.get_value('body.q')[0] * s.get_value('body.q')[1]
    ),
)
laws = kepler._prepare_in(SimpleNamespace(target=SimpleNamespace(q=vector([q1, q2]), p=vector([p1, p2])), t=t)).laws_
assert list(laws[0].get_params()['rate']) == [p1, p2]
assert list(laws[1].get_params()['rate']) == [-q2, -q1]
free = [
    HamiltonianInteraction(
        f'free_{label}',
        target=label,
        hamiltonian=lambda s, label=label: s.get_value(f'{label}.p') ** 2 / 2 + s.get_value(f'{label}.q') ** 2 / 2,
    )
    for label in ('left', 'right')
]
coupled = (
    System(
        components=[
            _OscillatorElement('left', q=1.0),
            _OscillatorElement('right', q=1.0),
            *free,
            _SpringCouplingInteraction('spring', first='left', second='right'),
        ],
        solver=ScipyODESolver(rtol=1e-10, atol=1e-12),
    )
    .prepare()
    .simulate(horizon=np.arange(2.0))
)
np.testing.assert_allclose(coupled.get_values('left.q')[-1], np.cos(1.0), atol=1e-7)
np.testing.assert_allclose(coupled.get_values('left.p')[-1], -np.sin(1.0), atol=1e-7)
rotor = HamiltonianInteraction(
    'rotor',
    target='wheel',
    hamiltonian=lambda s: s.get_value('wheel.p') ** 2 / 2 - cos(s.get_value('wheel.q')),
)
wheel = System(components=[_RotorElement('wheel'), rotor]).prepare().simulate(horizon=_horizon(20, 0.01))
angles = wheel.get_values('wheel.q')
assert np.abs(angles).max() <= np.pi
assert np.abs(np.diff(angles)).max() > np.pi
with expect_error(ValidationError, 'y has no partner'):
    HamiltonianInteraction('pairs', target='mass', coordinates=('x', 'y'), momenta='px').prepare()
with expect_error(ValidationError, 'hamiltonian'):
    HamiltonianInteraction('energy', target='mass', hamiltonian='kinetic').prepare()
with expect_error(ValidationError, 'differ in size'):
    mismatched = HamiltonianInteraction('energy', target='mass', hamiltonian=lambda s: s.get_value('mass.q'))
    System(components=[Element('mass', states={'q': 0.0, 'p': [0.0, 0.0]}), mismatched]).prepare()
energy_law = HamiltonianInteraction(
    'energy',
    target='mass',
    hamiltonian=lambda s: s.get_value('mass.p') ** 2 + s.get_value('mass.q') ** 2,
)
push = Interaction(
    'push',
    laws=lambda s: [DynamicLaw(target=s.get_value('mass.q').diff(s.get_value('time'), 2), rate=0.0)],
)
mass = Element('mass', states={'q': 1.0, "q'": 0.0, 'p': 0.0})
with expect_error(ValidationError, r'mass\.q has rate laws of order 1 and of order 2(.|\n)*Write each law on the same'):
    System(components=[mass, energy_law, push]).prepare()

# The invariants of `noether` and `poisson_brackets`, on a Kepler orbit, a rotating frame, and the Hénon-Heiles star.

MU = 0.01215


def _kepler_system():
    """Return the Kepler problem of a planet around a heavy star in canonical coordinates."""
    planet = Element('planet', states={'x': 10.0, 'y': 0.0, 'px': 0.0, 'py': 10.0})
    gravity = HamiltonianInteraction(
        'gravity',
        target='planet',
        coordinates=('x', 'y'),
        momenta=('px', 'py'),
        hamiltonian=lambda s: (s.get_value('planet.px') ** 2 + s.get_value('planet.py') ** 2) / 2
        - s.get_value('G') * s.get_value('mass') / sqrt(s.get_value('planet.x') ** 2 + s.get_value('planet.y') ** 2),
        constants={'G': 1.0, 'mass': 1000.0},
    )
    return System(components=[planet, gravity]).prepare()


def _rotating_lagrangian(s):
    """Return the Lagrangian of the restricted three-body problem in the rotating frame."""
    x, y = s.get_value('body.x'), s.get_value('body.y')
    vx, vy = s.get_value('body.x', order=1), s.get_value('body.y', order=1)
    first, second = sqrt((x + MU) ** 2 + y**2), sqrt((x - 1 + MU) ** 2 + y**2)
    kinetic = (vx**2 + vy**2) / 2 + x * vy - y * vx + (x**2 + y**2) / 2
    return kinetic + (1 - MU) / first + MU / second


def _lagrangian_three_body():
    """Return the restricted three-body problem written with an Euler-Lagrange interaction."""
    motion = EulerLagrangeInteraction('motion', target='body', coordinates=('x', 'y'), lagrangian=_rotating_lagrangian)
    return System(components=[Element('body', states={'x': 0.5, 'y': 0.0}), motion])


planet = _kepler_system()
expressions = [
    Observable('x', lambda s: s.planet.x),
    Observable('px', lambda s: s.planet.px),
    Observable('angular_momentum', lambda s: s.planet.x * s.planet.py - s.planet.y * s.planet.px),
]
brackets = poisson_brackets(planet, expressions)
namespace = invariants(planet).namespace.planet
assert brackets[('x', 'px')] == 1
assert bool(brackets[('x', 'angular_momentum')] == -namespace.y)
with expect_error(AnalysisError, 'HamiltonianInteraction'):
    poisson_brackets(_lagrangian_three_body().prepare(), [Observable('x', lambda s: s.body.x)])
result = noether(planet, lambda s: {'planet.x': -s.planet.y, 'planet.y': s.planet.x}, label='rotation')
assert result.invariant
assert result.remainder == 0
assert bool((result.charge - (namespace.x * namespace.py - namespace.y * namespace.px)).simplify_full() == 0)
frame = _lagrangian_three_body()
result = noether(frame, lambda s: {'body.x': -s.body.y, 'body.y': s.body.x}, label='rotation')
namespace = invariants(frame).namespace.body
assert not result.invariant
expected = namespace.x * namespace.y_d1 - namespace.y * namespace.x_d1 + namespace.x**2 + namespace.y**2
assert bool((result.charge - expected).simplify_full() == 0)
star = HenonHeilesSystem().prepare().system_
result = noether(star, lambda s: {'star.x': 1}, label='translation')
namespace = invariants(star).namespace.star
assert not result.invariant
assert bool((result.remainder - (namespace.x + 2 * namespace.x * namespace.y)).simplify_full() == 0)
assert bool(result.charge == namespace.px)
with expect_error(AnalysisError, "generator of the symmetry 'symmetry' of noether"):
    noether(star, None)
with expect_error(AnalysisError, 'label of the symmetry of noether'):
    noether(star, lambda s: {'star.x': 1}, label='')
with expect_error(AnalysisError, r"symmetry 'shift' varies star\.x by 2"):
    noether(star, lambda s: {'star.x': (1, 1)}, label='shift')
