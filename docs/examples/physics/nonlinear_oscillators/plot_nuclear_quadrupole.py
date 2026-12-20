"""
# Nuclear quadrupole vibrations

The surface of a nucleus vibrates in a quartic potential with the threefold symmetry of the Hénon-Heiles potential.
At intermediate energies almost every orbit is chaotic, and its Poincaré section fills the allowed region.
"""

# %%
# The nucleus starts at `q = (0, 1)` with the momentum `p = (0.5, 0)`, at the energy `E = 0.75`, and the strength
# of the cubic term is `B = 0.5`. The default blueprint draws the path of the deformation in the `(q1, q2)` plane.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, sqrt

from shared.checks import check_system
from skcomplex.core.analysis import section
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SymplecticSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

SYMPLECTIC_SOLVER = SymplecticSolver(order=4, dt=0.01)


class QuadrupoleElement(Element):
    """Surface of a nucleus in the quartic quadrupole potential.

    The surface has the coordinates `q1, q2` and momenta `p1, p2`.

    The quadrupole deformation of the nuclear surface moves under the Hamiltonian
    `H = (q² + p²) / 2 + B q1 (3 q2² - q1²) / √2 + q⁴ / 8`, with `q² = q1² + q2²`, which `QuadrupoleMotionInteraction`
    turns into the equations of motion with its strength `B`. The cubic term breaks the rotational symmetry and makes
    the motion chaotic at intermediate energies, while the quartic term keeps it bounded at every energy.

    Args:
        label:
            The label of the nucleus.

        q1:
            The initial first coordinate.

        q2:
            The initial second coordinate.

        p1:
            The initial first momentum.

        p2:
            The initial second momentum.
    """

    _visual = ('bodies', {'positions': ('q1', 'q2'), 'trail': None})

    def __init__(
        self,
        label: str,
        *,
        q1: float = 0.0,
        q2: float = 1.0,
        p1: float = 0.5,
        p2: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.q1 = q1
        self.q2 = q2
        self.p1 = p1
        self.p2 = p2


def _get_quadrupole_energy(nucleus: SimpleNamespace, B: object) -> Expression:
    """Return the quadrupole energy of a nucleus.

    The energy is `(q² + p²) / 2 + B q1 (3 q2² - q1²) / √2 + q⁴ / 8`.
    """
    q2 = nucleus.q1**2 + nucleus.q2**2
    kinetic = (nucleus.p1**2 + nucleus.p2**2) / 2
    cubic = B * nucleus.q1 * (3 * nucleus.q2**2 - nucleus.q1**2) / sqrt(2)
    return kinetic + q2 / 2 + cubic + q2**2 / 8


def _get_nucleus_energy(s: SimpleNamespace) -> Expression:
    """Return the quadrupole energy of the nucleus of a system, with the strength of its motion."""
    return _get_quadrupole_energy(s.nucleus, s.motion.B)


class QuadrupoleMotionInteraction(Interaction):
    """Motion of the surface of a nucleus in the quartic quadrupole potential.

    The coordinates `(q1, q2)` and the momenta `(p1, p2)` of the target follow Hamilton's equations `q' = dH/dp` and
    `p' = -dH/dq` of `H = (q² + p²) / 2 + B q1 (3 q2² - q1²) / √2 + q⁴ / 8`, with the strength `B`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the nucleus.

        B:
            The strength of the cubic term.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, B: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.B = B

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the coordinates and the momenta of the nucleus.

        Args:
            context:
                The namespace of the nucleus, the time `t`, and the strength `B`.
        """
        super()._prepare(context)
        nucleus = context.target
        names = ('q1', 'q2', 'p1', 'p2')
        values = [getattr(nucleus, name) for name in names]
        symbols = [SR.symbol(f'_{name}') for name in names]
        q1, q2, p1, p2 = symbols
        hamiltonian = _get_quadrupole_energy(SimpleNamespace(q1=q1, q2=q2, p1=p1, p2=p2), context.B)
        back = dict(zip(symbols, values, strict=True))
        rates = [hamiltonian.diff(p1), hamiltonian.diff(p2), -hamiltonian.diff(q1), -hamiltonian.diff(q2)]
        self.laws_ = [
            RateLaw(value.diff(context.t), rate.subs(back)) for value, rate in zip(values, rates, strict=True)
        ]


class NuclearQuadrupoleSystem(BaseSystem):
    """The quadrupole vibrations of a nuclear surface.

    The vibrations are a Hamiltonian system of two degrees of freedom.

    The deformation coordinates `q = (q1, q2)` and their momenta `p` move under the Hamiltonian `H = (q² + p²) / 2 + B
    q1 (3 q2² - q1²) / √2 + q⁴ / 8`, which is conserved. The cubic term has the threefold symmetry of the Hénon-Heiles
    potential, and the quartic term keeps every orbit bounded, so the motion is regular at low and high energies and
    largely chaotic in between. The system has the coordinates `nucleus.q1` and `nucleus.q2`, their momenta `nucleus.p1`
    and `nucleus.p2`, and the observable `nucleus.energy`.

    Args:
        q1:
            The initial first coordinate.

        q2:
            The initial second coordinate.

        p1:
            The initial first momentum.

        p2:
            The initial second momentum.

        B:
            The strength of the cubic term.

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
        - Baran and Raduta 1998
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'ode', 'hamiltonian', 'nuclear physics')

    def __init__(
        self,
        *,
        q1: float = 0.0,
        q2: float = 1.0,
        p1: float = 0.5,
        p2: float = 0.0,
        B: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('nucleus.energy', _get_nucleus_energy),),
        invariants: Mapping[str, float] | None = {'nucleus.energy': 1e-06},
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
        self.q1 = q1
        self.q2 = q2
        self.p1 = p1
        self.p2 = p2
        self.B = B

    def _build_system(self) -> System:
        """Return the system of the quadrupole vibrations of a nuclear surface."""
        nucleus = QuadrupoleElement('nucleus', q1=self.q1, q2=self.q2, p1=self.p1, p2=self.p2)
        motion = QuadrupoleMotionInteraction('motion', target='nucleus', B=self.B)
        return System(
            self.label,
            elements=[nucleus],
            interactions=[motion],
        )


SYSTEM = 'nuclear_quadrupole'
ENERGY = 0.75


def start(q2, p2, energy=ENERGY):
    """Return the quadrupole system started on `q1 = 0` at a given energy."""
    p1 = np.sqrt(2 * energy - p2**2 - q2**2 - q2**4 / 4)
    return NuclearQuadrupoleSystem(q1=0.0, q2=q2, p1=p1, p2=p2)


observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
trajectory = start(1.0, 0.0).prepare().simulate(observers=[observer], horizon=np.arange(2001) * 0.05)

# %%
# Poincaré section
# ----------------
# Each orbit is recorded at its upward crossings of `q1 = 0`. Regular orbits on invariant tori would trace closed
# curves, while chaotic orbits scatter their points, and at this energy the scattered points should fill the whole
# region the energy allows.

fig, ax = plt.subplots(figsize=(6, 5))
for q2 in np.linspace(-1.0, 1.0, 9):
    points = section(start(q2, 0.0), kind_params={'state': 'nucleus.q1', 'value': 0.0, 'until': 800})
    ax.plot(points.values['nucleus.q2'], points.values['nucleus.p2'], '.', markersize=1.5)
ax.set_xlabel('q2')
ax.set_ylabel('p2')
ax.set_title('Poincaré section at q1 = 0, E = 0.75')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the quadrupole Hamiltonian stays within its
# invariant tolerance along a chaotic orbit.

check_system(start(1.0, 0.0))
orbit = NuclearQuadrupoleSystem().prepare().simulate(horizon=np.arange(4001) * 0.05)
q1, q2, p1, p2 = (np.asarray(orbit.get_values(f'nucleus.{name}')) for name in ('q1', 'q2', 'p1', 'p2'))
q = q1**2 + q2**2
energy = (q + p1**2 + p2**2) / 2 + 0.5 * q1 * (3 * q2**2 - q1**2) / math.sqrt(2) + q**2 / 8
assert math.isclose(energy[0], 0.75, rel_tol=1e-6)
assert np.abs(energy - energy[0]).max() < 1e-6
np.testing.assert_allclose(orbit.get_values('nucleus.energy'), energy)
