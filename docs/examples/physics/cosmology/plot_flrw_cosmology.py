"""
# FLRW cosmology

The Einstein equations of a homogeneous and isotropic metric give the Friedmann equations of the scale factor, so the
expansion of the universe follows from the metric and what fills it.
"""

# %%
# The space derives the Einstein tensor of the Robertson-Walker metric with the unknown scale factor `a(t)`, and the
# interaction keeps its radial component, the acceleration equation of a perfect fluid of matter, radiation, and a
# cosmological constant. The run starts at `a = 0.3` with today's mixture `Ω_m = 0.3` and `Ω_Λ = 0.7`. The default
# blueprint shows `a` and its rate.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import QQ, SR, Expression, diagonal_matrix, function, oo, sin
from sage.sets.real_set import RealSet
from sage.structure.element import Matrix

from shared.checks import check_system, expect_error
from shared.physics.metric_cosmologies import (
    ACCURATE,
    COORDINATES,
    COUPLING,
    EinsteinFieldEquationsInteraction,
)
from shared.physics.relativity import SpacetimeSpace
from skcomplex.components.laws.utils import partial
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import SpaceError, ValidationError
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable


class RobertsonWalkerSpace(SpacetimeSpace):
    """Homogeneous and isotropic spacetime of the Robertson-Walker ansatz.

    The scale factor `a(t)` is unknown.

    The line element in the comoving coordinates `(t, r, theta, phi)` is
    `ds² = -dt² + a(t)² (dr² / (1 - k r²) + r² (dθ² + sin²θ dφ²))`, with the spatial curvature `k`. The scale factor
    is the function `a` that `EinsteinFieldEquationsInteraction` solves for, the state `a` of its target.

    Args:
        k:
            The spatial curvature, negative for an open, zero for a flat, and positive for a closed universe.

        label:
            The label of the space in its system.
    """

    def __init__(self, k: float = 0.0, *, label: str = 'space') -> None:
        super().__init__(curvature=True, label=label)
        self.k = k

    def _get_coordinates(self) -> tuple[Expression, ...]:
        """Return the coordinates `(t, r, theta, phi)`."""
        return tuple(SR.var(name) for name in COORDINATES)

    def _get_metric(self) -> Matrix:
        """Return the Robertson-Walker metric of the scale factor `a(t)`."""
        t, r, theta, _ = self._get_coordinates()
        a = function('a')(t)
        return diagonal_matrix(SR, [-1, a**2 / (1 - QQ(self.k) * r**2), a**2 * r**2, a**2 * r**2 * sin(theta) ** 2])


class HomogeneousUniverseElement(Element):
    """Homogeneous universe of matter, radiation, and vacuum energy.

    The universe has the scale factor `a`, and its rate is the derivative `a'`. The densities of its matter, radiation,
    and vacuum energy belong to the source of the Einstein equations that moves it.

    Args:
        label:
            The label of the universe.

        a:
            The initial scale factor.

        states:
            Further values by name, such as the initial rate `a'` of the scale factor, or `None`.
    """

    def __init__(
        self,
        label: str,
        *,
        a: Annotated[float, RealSet.open(0, oo)] = 1.0,
        states: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, states=states)
        self.a = a


class FLRWCosmologySystem(BaseSystem):
    """A homogeneous universe whose expansion follows from the Einstein equations.

    The equations are those of the Robertson-Walker metric.

    The metric of `RobertsonWalkerSpace` gives, through its Einstein tensor, the two Friedmann equations of a perfect
    fluid of density `rho` and pressure `p`. The space-space component `G^r_r = -(2 a a'' + a'² + k) / a² = κ p` is the
    law of the scale factor, and the time-time component `G^t_t = -3 (a'² + k) / a² = -κ rho` is the constraint `(a'/a)²
    = κ rho / 3 - k / a²`, which sets the initial rate and which the evolution keeps. The fluid holds matter of pressure
    0, radiation of pressure `rho / 3`, and the vacuum energy of a cosmological constant of pressure `-rho`, with the
    density constants today, at `a = 1`, and the curvature `k = -Ω_k H0²` of the remainder `Ω_k = 1 - Ω_m - Ω_r - Ω_Λ`.
    Units have `G = c = 1`. The system has the scale factor `universe.a` and its rate `universe.a'`.

    Args:
        a:
            The initial scale factor.

        H0:
            The Hubble constant, the expansion rate at `a = 1`.

        omega_matter:
            The density constant of matter.

        omega_radiation:
            The density constant of radiation.

        omega_lambda:
            The density constant of the cosmological constant.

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
            The universe does not expand at the initial scale factor.

    References:
        - Schwichtenberg 2020
        - Satz 2022
        - Friedmann 1922
        - Lemaître 1927
        - Carroll 2004
    """

    _topics = ('cosmology', 'general relativity', 'ode', 'second order', 'gravity', 'dark energy')

    def __init__(
        self,
        *,
        a: float = 0.3,
        H0: float = 1.0,
        omega_matter: float = 0.3,
        omega_radiation: float = 0.0,
        omega_lambda: float = 0.7,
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
        self.a = a
        self.H0 = H0
        self.omega_matter = omega_matter
        self.omega_radiation = omega_radiation
        self.omega_lambda = omega_lambda

    @staticmethod
    def _get_perfect_fluid(s: SimpleNamespace) -> Matrix:
        """Return the mixed energy-momentum tensor `diag(-rho, p, p, p)`.

        The tensor is that of matter, radiation, and vacuum at rest, with the densities measured by the constants of
        the interaction today relative to the critical density `3 H0² / κ`.
        """
        a, vacuum = s.get_value('universe.a'), s.get_value('omega_lambda')
        critical = 3 * s.get_value('H0') ** 2 / COUPLING
        matter = s.get_value('omega_matter') / a**3
        radiation = s.get_value('omega_radiation') / a**4
        density = critical * (matter + radiation + vacuum)
        pressure = critical * (radiation / 3 - vacuum)
        return diagonal_matrix(SR, [-density, pressure, pressure, pressure])

    def _get_curvature(self) -> float:
        """Return the curvature density constant, what the density constants leave of 1."""
        return 1 - self.omega_matter - self.omega_radiation - self.omega_lambda

    def _get_square(self) -> float:
        """Return the squared expansion rate that the Friedmann constraint gives at the starting scale factor."""
        return self.H0**2 * (
            self.omega_matter / self.a
            + self.omega_radiation / self.a**2
            + self.omega_lambda * self.a**2
            + self._get_curvature()
        )

    def _check(self) -> None:
        """Raise an error for a model constant the system cannot take.

        Raises:
            ValidationError:
                The scale factor and the density constants give a negative squared expansion rate, named in the
                message.
        """
        super()._check()
        square = self._get_square()
        if square < 0:
            error_msg = (
                f'The a and the density constants of {self._get_owner()} give a negative squared expansion rate '
                f'{square} at a = {self.a}. Choose a and the density constants for which it is positive.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of a homogeneous universe whose expansion follows from the Einstein equations."""
        square = self._get_square()
        universe = HomogeneousUniverseElement(
            'universe',
            a=self.a,
            states={"a'": math.sqrt(square)},
        )
        einstein = EinsteinFieldEquationsInteraction(
            'einstein',
            target='universe',
            unknowns='a',
            space=RobertsonWalkerSpace(k=-self._get_curvature() * self.H0**2),
            index_pairs=[(1, 1)],
            source=self._get_perfect_fluid,
            coupling=COUPLING,
            constants={
                'H0': self.H0,
                'omega_matter': self.omega_matter,
                'omega_radiation': self.omega_radiation,
                'omega_lambda': self.omega_lambda,
            },
        )
        return System(self.label, components=[universe, einstein])


SYSTEM = 'flrw_cosmology'

solver = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)
system = FLRWCosmologySystem(a=0.3, omega_matter=0.3, omega_lambda=0.7, solver=solver)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(101) * 0.02, observers=[observer])

# %%
# Matter, radiation, and vacuum
# -----------------------------
# A universe of one component has an exact scale factor: `a ∝ t^(2/3)` for matter, `a ∝ t^(1/2)` for radiation, and
# `a ∝ e^(H0 t)` for a cosmological constant. Starting each at `a = 0.5`, the simulated curves should lie on them.

cases = {
    'matter': ({'omega_matter': 1.0, 'omega_lambda': 0.0}, lambda t: (1.5 * t + 0.5**1.5) ** (2 / 3)),
    'radiation': ({'omega_matter': 0.0, 'omega_radiation': 1.0, 'omega_lambda': 0.0}, lambda t: np.sqrt(2 * t + 0.25)),
    'vacuum': ({'omega_matter': 0.0, 'omega_lambda': 1.0}, lambda t: 0.5 * np.exp(t)),
}
fig, (mixture, single) = plt.subplots(1, 2, figsize=(10, 4))
mixture.plot(trajectory.times, np.ravel(trajectory.get_values('universe.a')))
mixture.set_xlabel('time')
mixture.set_ylabel('scale factor a')
mixture.set_title('Matter, then dark energy')
for name, (densities, exact) in cases.items():
    run = FLRWCosmologySystem(a=0.5, **densities, solver=solver).prepare().simulate(horizon=np.arange(31) * 0.05)
    times = np.asarray(run.times)
    single.plot(times, np.ravel(run.get_values('universe.a')), label=name)
    single.plot(times, exact(times), '--', color='black')
single.set_xlabel('time')
single.set_title('Exact solutions (dashed)')
single.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The scale factor follows the analytic solutions of dust,
# radiation, vacuum, and the empty Milne universe, a mixed universe keeps the Friedmann constraint and accelerates late,
# and a closed universe beyond its turning point is rejected. The Einstein field equations reduce a dust universe to
# the Einstein-de Sitter solution and a warped plane to the wave equation of a field, and they reject equations that do
# not reduce and invalid arguments.


def _run(system, until, dt):
    """Return an accurate run of a system from 0 to a time every `dt`."""
    horizon = np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * dt, until)
    return system.set_params(solver=ACCURATE).prepare().simulate(horizon=horizon)


def _flat_universe():
    """Return the flat Robertson-Walker ansatz of the scale factor `a(t)`."""
    t, r, theta, phi = SR.var('t r theta phi')
    a = function('a')(t)
    return SpacetimeSpace(
        diagonal_matrix(SR, [-1, a**2, a**2 * r**2, a**2 * r**2 * sin(theta) ** 2]),
        (t, r, theta, phi),
    )


def _warped_plane():
    """Return the ansatz `ds² = -dt² + dx² + u(t, x)² (dy² + dz²)`, whose `G^y_y = 0` is the wave equation of `u`."""
    t, x, y, z = SR.var('t x y z')
    u = function('u')(t, x)
    return SpacetimeSpace(diagonal_matrix(SR, [-1, 1, u**2, u**2]), (t, x, y, z))


def _warped_einstein(components, axes):
    """Return the Einstein interaction of the warped plane."""
    return EinsteinFieldEquationsInteraction(
        'einstein',
        target='plane',
        unknowns='u',
        space=_warped_plane(),
        index_pairs=components,
        axes=axes,
    )


check_system(FLRWCosmologySystem(a=0.3, omega_matter=0.3, omega_lambda=0.7, solver=solver))
analytic = [
    ({'omega_matter': 1.0, 'omega_lambda': 0.0}, lambda t: (1.5 * t + 0.5**1.5) ** (2 / 3)),
    ({'omega_matter': 0.0, 'omega_radiation': 1.0, 'omega_lambda': 0.0}, lambda t: np.sqrt(2 * t + 0.25)),
    ({'omega_matter': 0.0, 'omega_lambda': 1.0}, lambda t: 0.5 * np.exp(t)),
    ({'omega_matter': 0.0, 'omega_lambda': 0.0}, lambda t: 0.5 + t),
]
for densities, exact in analytic:
    run = _run(FLRWCosmologySystem(a=0.5, **densities), 2.0, 0.1)
    np.testing.assert_allclose(np.ravel(run.get_values('universe.a')), exact(np.asarray(run.times)), rtol=1e-8)
run = _run(FLRWCosmologySystem(a=0.3, omega_matter=0.3, omega_radiation=0.01, omega_lambda=0.8), 3.0, 0.05)
a, rate = (np.ravel(run.get_values(name)) for name in ('universe.a', "universe.a'"))
constraint = rate**2 - (0.3 / a + 0.01 / a**2 + 0.8 * a**2 + (1 - 0.3 - 0.01 - 0.8))
assert np.abs(constraint).max() < 1e-8
assert rate[-1] > rate[len(rate) // 2]
with expect_error(ValidationError, 'negative squared expansion rate'):
    FLRWCosmologySystem(a=3.0, omega_matter=3.0, omega_lambda=0.0).prepare()

rho = 3 / (8 * math.pi)
dust = EinsteinFieldEquationsInteraction(
    'einstein',
    target='universe',
    unknowns='a',
    space=_flat_universe(),
    index_pairs=[(1, 1)],
    source=lambda s: diagonal_matrix(SR, [-s.get_value('universe.rho') / s.get_value('universe.a') ** 3, 0, 0, 0]),
)
universe = Element('universe', states={'a': 1.0, "a'": 1.0}, constants={'rho': rho})
run = System(components=[universe, dust], solver=ACCURATE).prepare().simulate(horizon=np.arange(21) * 0.1)
expected = (1.5 * np.asarray(run.times) + 1) ** (2 / 3)
np.testing.assert_allclose(np.ravel(run.get_values('universe.a')), expected, rtol=1e-8)

n_sites = 64
spacing = 2 * math.pi / n_sites
positions = spacing * np.arange(n_sites)
lattice = LatticeSpace((n_sites,), spacing=spacing, boundary='periodic', discretization='spectral')
plane = Element('plane', states={'u': 2 + 0.1 * np.sin(positions), "u'": 0.0}, space=lattice)
wave = System(components=[plane, _warped_einstein([(2, 2)], {1: 0})], solver=ACCURATE).prepare()
run = wave.simulate(horizon=np.arange(11) * 0.1)
expected = 2 + 0.1 * np.sin(positions) * np.cos(1.0)
np.testing.assert_allclose(np.asarray(run.get_values('plane.u'))[-1], expected, rtol=0, atol=1e-6)

# `function` of Sage binds its name in the globals of the caller, so the symbols of these checks keep other names.
warped = _warped_einstein([(2, 2)], {1: 0})
field = SR.var('u')
(law,) = warped._prepare_in(SimpleNamespace(target=SimpleNamespace(u=field), t=SR.var('t'))).laws_
assert bool(SR(law.rate) == partial(partial(field, SR(0)), SR(0)))
for components, axes, message in [
    ([(0, 1)], {1: 0}, 'mixes coordinates'),
    ([(2, 2)], {}, 'has no lattice axis'),
    ([(0, 0)], {1: 0}, 'do not fix the second derivatives'),
]:
    with expect_error(ValidationError, message):
        _warped_einstein(components, axes)._prepare_in(
            SimpleNamespace(target=SimpleNamespace(u=SR.var('u')), t=SR.var('t')),
        )

t, r, theta, phi = SR.var('t r theta phi')
kept = SpacetimeSpace(
    diagonal_matrix(
        SR,
        [-1, function('a')(t) ** 2, function('a')(t) ** 2 * r**2, function('a')(t) ** 2 * r**2 * sin(theta) ** 2 + r],
    ),
    (t, r, theta, phi),
)
keeping = EinsteinFieldEquationsInteraction(
    'einstein',
    target='universe',
    unknowns='a',
    space=kept,
    index_pairs=[(1, 1)],
)
with expect_error(ValidationError, 'keep the coordinates'):
    keeping._prepare_in(SimpleNamespace(target=SimpleNamespace(a=SR.var('a')), t=SR.var('t')))
nameless = EinsteinFieldEquationsInteraction(
    'einstein',
    target='universe',
    unknowns='b',
    space=_flat_universe(),
    index_pairs=[(1, 1)],
)
with expect_error(ValidationError, 'time derivative of'):
    nameless._prepare_in(SimpleNamespace(target=SimpleNamespace(b=SR.var('b')), t=SR.var('t')))
for einstein, error, message in [
    (
        EinsteinFieldEquationsInteraction('einstein', target='u', unknowns='1a', index_pairs=[(1, 1)]),
        ValidationError,
        'names',
    ),
    (
        EinsteinFieldEquationsInteraction('einstein', target='u', unknowns='a', index_pairs=[(1, 1), (2, 2)]),
        ValidationError,
        'pair',
    ),
    (
        EinsteinFieldEquationsInteraction('einstein', target='u', unknowns='a', index_pairs=[(1, 1)], source=1.0),
        ValidationError,
        'source',
    ),
    (
        EinsteinFieldEquationsInteraction('einstein', target='u', unknowns='a', index_pairs=[(1, 1)]),
        SpaceError,
        'curvature=True',
    ),
]:
    with expect_error(error, message):
        einstein.prepare()
flat = _flat_universe().set_params(curvature=False)
with expect_error(SpaceError, 'curvature=True'):
    EinsteinFieldEquationsInteraction('einstein', target='u', unknowns='a', space=flat, index_pairs=[(1, 1)]).prepare()
