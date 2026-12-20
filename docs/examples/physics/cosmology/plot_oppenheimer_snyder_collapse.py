"""
# Oppenheimer-Snyder collapse

A ball of dust with no pressure to hold it up collapses under its own gravity: its surface falls through its
Schwarzschild radius, and the ball becomes a black hole.
"""

# %%
# The ball is a field of comoving shells on a radial lattice, whose areal radius obeys the radial Einstein equation of
# the Lemaître-Tolman-Bondi metric. The ball of mass `M = 1` and radius 10 starts at rest with uniform density, in units
# with `G = c = 1`, and the run stops shortly before it reaches zero size. The default blueprint shows the radius of
# every shell.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import SR, Expression, diagonal_matrix, function, oo, sin
from sage.sets.real_set import RealSet
from sage.structure.element import Matrix
from scipy.optimize import brentq

from shared.checks import check_system, expect_error
from shared.physics.metric_cosmologies import (
    ACCURATE,
    COORDINATES,
    COUPLING,
    EinsteinFieldEquationsInteraction,
)
from shared.physics.relativity import SpacetimeSpace
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role


class LemaitreTolmanBondiSpace(SpacetimeSpace):
    """Spherical spacetime of dust in comoving coordinates.

    This is the Lemaître-Tolman-Bondi ansatz.

    The line element in `(t, r, theta, phi)` is
    `ds² = -dt² + (∂R/∂r)² dr² / (1 + 2 E(r)) + R(t, r)² (dθ² + sin²θ dφ²)`, where the areal radius `R(t, r)` of the
    shell of comoving radius `r` is the unknown and `E(r)` is the energy of the shell per unit mass. They are the
    functions `R` and `energy`, a state and a parameter of the target of `EinsteinFieldEquationsInteraction`.

    Args:
        label:
            The label of the space in its system.
    """

    def __init__(self, *, label: str = 'space') -> None:
        super().__init__(curvature=True, label=label)

    def _get_coordinates(self) -> tuple[Expression, ...]:
        """Return the coordinates `(t, r, theta, phi)`."""
        return tuple(SR.var(name) for name in COORDINATES)

    def _get_metric(self) -> Matrix:
        """Return the Lemaître-Tolman-Bondi metric.

        The metric is that of the areal radius `R(t, r)` and the energy `E(r)`.
        """
        t, r, theta, _ = self._get_coordinates()
        radius = function('R')(t, r)
        energy = function('energy')(r)
        return diagonal_matrix(
            SR,
            [-1, radius.diff(r) ** 2 / (1 + 2 * energy), radius**2, radius**2 * sin(theta) ** 2],
        )


class DustShellElement(Element):
    """Shell of a spherical ball of dust.

    The shell has the areal radius `R`, and the rate of the radius is the derivative `R'`. A `DustShellsInteraction`
    holds the energy of every shell. On a space, the element holds one shell per site.

    Args:
        label:
            The label of the shell.

        R:
            The initial areal radius, or one radius per site.

        space:
            The space whose sites hold the shells, or `None` for a single shell.
    """

    def __init__(
        self,
        label: str,
        *,
        R: Annotated[float | npt.ArrayLike, RealSet.open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.R = R


class DustShellsInteraction(EinsteinFieldEquationsInteraction):
    """Einstein equations of the shells of a spherical ball of dust in the Lemaître-Tolman-Bondi metric.

    The areal radius `R` of every shell is a state of the target, and the interaction holds the energy per unit mass
    `energy` of every shell, the function `E(r)` of the metric, so the radius follows the `(1, 1)` equation
    `R'' = -M(r) / R²` with the mass `M(r)` inside the shell fixed by `R'² = 2 M / R + 2 E`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the field of shells.

        energy:
            The energy per unit mass of every shell, negative for a bound shell, or one energy for all.

        coupling:
            The coupling `κ = 8 π G / c⁴` of the source.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        energy: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(-0.5, oo)] = 0.0,
        coupling: float = COUPLING,
    ) -> None:
        super().__init__(
            label,
            target=target,
            states='R',
            space=LemaitreTolmanBondiSpace(),
            components=[(1, 1)],
            coupling=coupling,
            axes={1: 0},
        )
        self.energy = energy


class OppenheimerSnyderCollapseSystem(BaseSystem):
    """A ball of dust at rest that collapses under its own gravity into a black hole.

    The collapse follows Oppenheimer and Snyder.

    The ball is a field of comoving shells on a radial lattice, the Lemaître-Tolman-Bondi ansatz of
    `LemaitreTolmanBondiSpace` in units with `G = c = 1`. Dust has no pressure, so the radial component of the Einstein
    equations, `G^r_r = -(R'² + 2 R R'' - 2 E) / R² = 0` with `'` the derivative by proper time, is the law of the areal
    radius `R` of every shell, and its first integral `R'² = 2 M(r) / R + 2 E(r)`, from `G^t_t`, holds the mass `M(r)`
    inside the shell. A uniform ball of mass `M` and radius `R₀` at rest has `M(r) = M (r / R₀)³` and `E(r) = -M(r) /
    r`, so every shell follows the same cycloid `R = r (1 + cos η) / 2` with `t = (η + sin η) / (2 √k)` and `k = 2 M /
    R₀³`, as the interior of Oppenheimer and Snyder. The surface crosses its Schwarzschild radius `2 M` and the ball
    reaches zero size at the proper time `π / (2 √k)`. The system has the areal radius `ball.R` of every shell and its
    rate `ball.R'`.

    Args:
        n_shells:
            The number of shells, which split the comoving radius `R₀` evenly, the outermost at the surface.

        radius:
            The initial radius `R₀` of the ball.

        mass:
            The mass `M` of the ball.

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
            The ball starts inside its Schwarzschild radius.

    References:
        - Schwichtenberg 2020
        - Satz 2022
        - Oppenheimer and Snyder 1939
        - Tolman 1934
        - Bondi 1947
    """

    _topics = ('cosmology', 'general relativity', 'pde', 'second order', 'gravity', 'black holes')
    _extras = ('physics-relativity',)

    def __init__(
        self,
        *,
        n_shells: int = 32,
        radius: float = 10.0,
        mass: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ACCURATE,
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
        self.n_shells = n_shells
        self.radius = radius
        self.mass = mass

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The radius is inside the Schwarzschild radius, named in the message.
        """
        super()._check()
        if self.radius <= 2 * self.mass:
            error_msg = (
                f'The radius of {self._get_owner()} is {self.radius!r}, inside the Schwarzschild radius 2 M = '
                f'{2 * self.mass}. Give a larger radius.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a ball of dust shells that collapses under its own gravity."""
        radii = self.radius * np.arange(1, self.n_shells + 1) / self.n_shells
        energies = -self.mass * radii**2 / self.radius**3
        ball = DustShellElement(
            'ball',
            R=radii,
            space=LatticeSpace((self.n_shells,), spacing=self.radius / self.n_shells),
        )
        einstein = DustShellsInteraction('einstein', target='ball', energy=energies)
        return System(self.label, elements=[ball], interactions=[einstein])


SYSTEM = 'oppenheimer_snyder_collapse'

solver = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)
system = OppenheimerSnyderCollapseSystem(n_shells=16, radius=10.0, mass=1.0, solver=solver)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=4)
trajectory = system.prepare().simulate(horizon=np.arange(346) * 0.1, observers=[observer])

# %%
# The cycloid of every shell
# --------------------------
# A uniform ball stays uniform: every shell keeps `R = r a(t)` with the cycloid `a = (1 + cos η) / 2`,
# `t = (η + sin η) / (2 √k)` and `k = 2 M / R₀³`. The surface crosses `2 M`, where light can no longer leave it.

times = np.asarray(trajectory.times)
radii = np.asarray(trajectory.get_values('ball.R'))
k = 2 / 10.0**3
eta = np.linspace(0, 0.99 * np.pi, 400)
fig, (shells, ratio) = plt.subplots(1, 2, figsize=(10, 4))
shells.plot(times, radii[:, ::3])
shells.axhline(2.0, color='black', linestyle='--', label='Schwarzschild radius 2 M')
shells.set_xlabel('proper time')
shells.set_ylabel('areal radius R')
shells.set_title('Every shell falls in')
shells.legend()
ratio.plot(times, radii[:, -1] / 10.0, label='surface R / R₀')
ratio.plot((eta + np.sin(eta)) / (2 * np.sqrt(k)), (1 + np.cos(eta)) / 2, '--', color='black', label='cycloid')
ratio.set_xlabel('proper time')
ratio.set_title('Oppenheimer-Snyder cycloid')
ratio.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Every shell of a ball of eight shells keeps `R = r a(t)` on
# the Oppenheimer-Snyder cycloid, the surface falls inside `2 M` when the cycloid predicts, and a ball that starts
# inside its Schwarzschild radius is rejected.

check_system(OppenheimerSnyderCollapseSystem(n_shells=16, radius=10.0, mass=1.0, solver=solver))
run = OppenheimerSnyderCollapseSystem(n_shells=8, solver=ACCURATE).prepare().simulate(horizon=np.arange(70) * 0.5)
times, radii = np.asarray(run.times), np.asarray(run.get_values('ball.R'), dtype=float)
comoving = 10.0 * np.arange(1, 9) / 8
k = 2 * 1.0 / 10.0**3
angles = [brentq(lambda eta, t=t: (eta + math.sin(eta)) / (2 * math.sqrt(k)) - t, 0.0, math.pi) for t in times]
scale = (1 + np.cos(angles)) / 2
np.testing.assert_allclose(radii / comoving, np.repeat(scale[:, None], 8, axis=1), rtol=1e-7)
eta = math.acos(2 * 2.0 / 10.0 - 1)
crossing = (eta + math.sin(eta)) / (2 * math.sqrt(k))
index = int(np.flatnonzero(radii[:, -1] < 2.0)[0])
assert times[index - 1] < crossing <= times[index]
assert times[-1] < math.pi / (2 * math.sqrt(k))
with expect_error(ValidationError, 'inside the Schwarzschild radius'):
    OppenheimerSnyderCollapseSystem(radius=1.5).prepare()
