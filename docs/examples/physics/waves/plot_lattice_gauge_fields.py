"""
# Lattice gauge fields

Angles on the links of a periodic lattice sample the Wilson action `-beta sum_p cos(theta_p)`, where `theta_p` is the
oriented sum of the angles around a plaquette. In two dimensions the plaquettes are independent, so the mean plaquette
has the exact value `I_1(beta) / I_0(beta)`.
"""

# %%
# A run at `beta = 2` on a 16 by 16 lattice records the mean plaquette at every sweep, and the Rerun view shows the
# links and the plaquette sums with a cyclic palette.

import math
from collections.abc import Mapping, Sequence
from functools import partial
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from scipy.special import iv

from shared.checks import check_system, expect_error
from shared.physics.fields import WilsonSamplingInteraction
from shared.physics.yang_mills import gauge_observables
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import codifferential, exterior_derivative
from skcomplex.core.components.spaces import BaseSpace, CellComplexSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, MetropolisSolver, SymplecticSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import AnalysisError, ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Period, Role, check_random_state

DYNAMICS = ('monte-carlo', 'hamiltonian')


MAXWELL_SOLVER = SymplecticSolver(dt=0.02)


SOLVER_TOLERANCE = 1e-15


NEUTRAL_TOTAL = 1e-12


class GaugeLinkElement(Element):
    """Link of a lattice with an angle `theta`.

    The angle is the U(1) or Z_N variable of a lattice gauge theory.

    Args:
        label:
            The label of the link or the group on the links.

        theta:
            The angle of the link, or one angle per link, which wraps around the circle.

        space:
            The cell complex of the links, or `None` for one link.

        on:
            `'edges'` for one link on every edge of the complex, or `None`.
    """

    _visual = ('cell', {'state': 'theta'})

    def __init__(
        self,
        label: str,
        *,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.theta = theta


class MaxwellLinkElement(Element):
    """Link of a lattice with a vector potential `A`.

    Its velocity `A'` is the field `-E`.

    Args:
        label:
            The label of the link or the group on the links.

        A:
            The initial vector potential, or one per link.

        space:
            The cell complex of the links, or `None` for one link.

        on:
            `'edges'` for one link on every edge of the complex, or `None`.

        values:
            Further values by name, such as the initial velocity `A'`, minus the electric field, or `None`.
    """

    _visual = ('cell', {'state': 'A'})

    def __init__(
        self,
        label: str,
        *,
        A: object = 0.0,
        space: BaseSpace | None = None,
        on: str | None = None,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values, space=space, on=on)
        self.A = A


class MaxwellInteraction(Interaction):
    """Lattice Maxwell equations of a potential `A` on the links of a cell complex.

    The potential follows `A'' = -codifferential(dA)`, so its velocity `A' = -E` and the field `E` follows
    `E' = codifferential(dA)`, as light in a vacuum or a wave on a crystal lattice.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the links with the potential `A`.

        charges:
            The static charge of every site, whose codifferential the electric field keeps, or `()` for none.
    """

    _law_classes = (RateLaw,)

    def __init__(self, label: str, *, target: Role, charges: Sequence[float] = ()) -> None:
        super().__init__(label)
        self.target = target
        self.charges = charges

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the potential.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        potential = context.target.A
        self.laws_ = [RateLaw(potential.diff(context.t, 2), -codifferential(exterior_derivative(potential)))]


class LatticeGaugeFieldsSystem(BaseSystem):
    """Link variables on the cell complex of a periodic lattice.

    The variables are sampled or evolved in real time.

    With Monte Carlo dynamics, link angles sample the Wilson action `-beta sum_p cos(theta_p)` under discrete time, as
    U(1) angles or as the angles `2 pi k / n` of Z_n. With Hamiltonian dynamics, a potential on the links follows the
    lattice Maxwell equations `A_t = -E` and `E_t = codifferential(dA)` under continuous time, from static charges on
    the sites and a transverse wave. In two dimensions the U(1) mean plaquette at large size is `I_1(beta) / I_0(beta)`.

    Args:
        shape:
            The number of sites along every axis.

        dimension:
            The number of axes of the lattice.

        n:
            The order of the Z_n group, or `None` for U(1).

        beta:
            The inverse coupling of the Wilson action.

        dynamics:
            `'monte-carlo'` or `'hamiltonian'`.

        charges:
            The static charge of every site, of total 0, or `None` for none, with Hamiltonian dynamics.

        angles:
            The initial link angles, or `None` for random angles, with Monte Carlo dynamics.

        amplitude:
            The amplitude of the initial transverse wave, with Hamiltonian dynamics.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial link angles.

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
            The dynamics are unknown, or the charges do not hold one value per site of total 0.

    References:
        - Schwichtenberg 2020
        - Wilson 1974
    """

    _topics = ('gauge', 'lattice', 'monte carlo', 'maxwell', 'cell complex')

    @staticmethod
    def _get_mean_plaquette(faces: scipy.sparse.csr_array, t: float, values: Mapping[str, object]) -> float:
        """Return the mean cosine of the oriented link angle sums around the plaquettes."""
        del t
        return float(np.cos(faces @ np.ravel(np.asarray(values['links.theta'], dtype=float))).mean())

    @staticmethod
    def _get_gauss_residual(
        edges: scipy.sparse.csr_array,
        charges: Array,
        t: float,
        values: Mapping[str, object],
    ) -> float:
        """Return the Gauss residual of the electric field.

        The residual is the largest absolute difference of the codifferential of the field and the static charge of
        every site, which only the starting field holds.
        """
        del t
        electric = -np.ravel(np.asarray(values["links.A'"], dtype=float))
        return float(np.abs(-(edges.T @ electric) - charges).max())

    @staticmethod
    def _get_field_energy(faces: scipy.sparse.csr_array, t: float, values: Mapping[str, object]) -> float:
        """Return the energy of the electric and magnetic fields.

        The electric field lives on the links and the magnetic field on the plaquettes.
        """
        del t
        velocity = np.ravel(np.asarray(values["links.A'"], dtype=float))
        magnetic = faces @ np.ravel(np.asarray(values['links.A'], dtype=float))
        return float((velocity @ velocity + magnetic @ magnetic) / 2)

    @staticmethod
    def _get_electric_field(space: CellComplexSpace, charges: Array) -> Array:
        """Return the electric field of least norm whose codifferential is the charge.

        The codifferential matches the charge of every site.
        """
        field = scipy.sparse.linalg.lsqr(
            -space.incidences_[0].T,
            charges,
            atol=SOLVER_TOLERANCE,
            btol=SOLVER_TOLERANCE,
            conlim=0.0,
            iter_lim=100 * charges.size,
        )[0]
        return np.asarray(field, dtype=float)

    def __init__(
        self,
        *,
        shape: int = 32,
        dimension: int = 2,
        n: int | None = None,
        beta: float = 2.0,
        dynamics: str = 'monte-carlo',
        charges: Sequence[float] | None = None,
        angles: Sequence[float] | None = None,
        amplitude: float = 0.1,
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
        self.shape = shape
        self.dimension = dimension
        self.n = n
        self.beta = beta
        self.dynamics = dynamics
        self.charges = charges
        self.angles = angles
        self.amplitude = amplitude

    def _get_maxwell_system(self, space: CellComplexSpace) -> System:
        """Return a lattice Maxwell field on the links.

        The field comes from static charges and a transverse wave.
        """
        sources = space.edges_[None][0]
        along_last = space.link_axes_ == self.dimension - 1
        first = np.unravel_index(sources, (self.shape,) * self.dimension)[0]
        wave = self.amplitude * np.cos(2 * np.pi * first / self.shape) * along_last
        links = MaxwellLinkElement(
            'links',
            A=wave,
            space=space,
            on='edges',
            values={"A'": -LatticeGaugeFieldsSystem._get_electric_field(space, self._get_density(space))},
        )
        maxwell = MaxwellInteraction('maxwell', target='links', charges=tuple(self._get_density(space)))
        return System(self.label, elements=[links], interactions=[maxwell], solver=MAXWELL_SOLVER)

    def _get_monte_carlo_system(self, space: CellComplexSpace) -> System:
        """Return U(1) or Z_N link angles sampled by the Wilson action under discrete time."""
        rng = check_random_state(self.random_state)
        size = space.incidences_[0].shape[0]
        values = () if self.n is None else tuple(2 * np.pi * np.arange(self.n) / self.n)
        drawn = rng.uniform(-np.pi, np.pi, size) if self.n is None else rng.choice(values, size)
        links = GaugeLinkElement(
            'links',
            theta=drawn if self.angles is None else np.asarray(self.angles, dtype=float),
            space=space,
            on='edges',
        )
        sampling = WilsonSamplingInteraction('wilson', target='links', beta=self.beta)
        if self.n is None:
            solver = MetropolisSolver(moves={'links.theta': 'rotate'}, schedule='colored', width=1.5)
        else:
            solver = MetropolisSolver(
                moves={'links.theta': 'random-value'},
                rule='heat-bath',
                schedule='colored',
                values={'links.theta': values},
            )
        return System(self.label, elements=[links], interactions=[sampling], solver=solver)

    def _get_density(self, space: CellComplexSpace) -> Array:
        """Return the static charge of every site, zero without charges."""
        return np.zeros(space.size_) if self.charges is None else np.asarray(self.charges, dtype=float)

    def _get_gauge_observables(self, space: CellComplexSpace, system: System) -> list[Observable]:
        """Return the observables of the dynamics.

        They are the mean plaquette of a sampled system, or the Gauss residual and the field energy of a Maxwell one,
        whose charges the residual reads from the Maxwell interaction.
        """
        if self.dynamics != 'hamiltonian':
            return [
                Observable(
                    'mean_plaquette',
                    function=partial(LatticeGaugeFieldsSystem._get_mean_plaquette, space.incidences_[1]),
                ),
            ]
        return [
            Observable(
                'gauss_residual',
                function=partial(
                    LatticeGaugeFieldsSystem._get_gauss_residual,
                    space.incidences_[0],
                    np.asarray(system.get_params()['maxwell__charges'], dtype=float),
                ),
            ),
            Observable(
                'field_energy',
                function=partial(LatticeGaugeFieldsSystem._get_field_energy, space.incidences_[1]),
            ),
        ]

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The dynamics are unknown, or the charges do not hold one value per site of total 0.
        """
        super()._check()
        owner = self._get_owner()
        if self.dynamics not in DYNAMICS:
            error_msg = f'The dynamics of {owner} is {self.dynamics!r}. Use one of {", ".join(DYNAMICS)}.'
            raise ValidationError(error_msg)
        if self.charges is None:
            return
        density = np.asarray(self.charges, dtype=float)
        sites = self.shape**self.dimension
        if density.size != sites or abs(density.sum()) > NEUTRAL_TOTAL:
            error_msg = (
                f'The charges of {owner} are {density.size} values of total {density.sum()}, but a periodic lattice '
                f'takes one charge per site of its {sites} sites, of total 0.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the link variables on the cell complex of a periodic lattice, sampled or evolved in real time."""
        space = CellComplexSpace(LatticeSpace((self.shape,) * self.dimension)).prepare()
        if self.dynamics == 'hamiltonian':
            system = self._get_maxwell_system(space)
        else:
            system = self._get_monte_carlo_system(space)
        observables = () if self.observables else tuple(self._get_gauge_observables(space, system))
        return system.set_params(observables=observables)


SYSTEM = 'lattice_gauge_fields'

system = LatticeGaugeFieldsSystem(shape=16, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=10)
trajectory = system.prepare().simulate(observers=[observer], horizon=400)
series = trajectory.get_values('mean_plaquette')

# %%
# The plaquette against the exact result
# --------------------------------------
# The series relaxes from random links to the exact value in a few sweeps.

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(series, label='mean plaquette')
ax.axhline(iv(1, 2) / iv(0, 2), color='black', linestyle='--', label='I_1(2) / I_0(2)')
ax.set_xlabel('sweep')
ax.set_ylabel('mean cosine of the plaquette sums')
ax.set_title(f'Wilson action at beta = 2, mean {np.mean(series[100:]):.3f}')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the sampled plaquette is the exact `I_1(2) / I_0(2)`,
# a gauge transformation changes neither the plaquettes nor the loops, Z_n links stay on their group, the
# Maxwell dynamics keep the Gauss law and the energy, and `gauge_observables` measures loops, charges, and the
# Gauss residual.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(LatticeGaugeFieldsSystem(shape=16, random_state=0))
SIDE = 32


def _space(size=SIDE, dimension=2):
    """Return the prepared complex of a periodic lattice."""
    return CellComplexSpace(LatticeSpace((size,) * dimension)).prepare()


def _gauge_transform(angles, space, seed=4):
    """Return link angles after a random gauge transformation of the sites."""
    return angles + space.incidences_[0] @ np.random.default_rng(seed).uniform(-np.pi, np.pi, space.size_)


def _random_angles(space, seed=5):
    """Return random link angles of a complex."""
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, space.incidences_[0].shape[0])


series = (
    LatticeGaugeFieldsSystem(random_state=0).prepare().simulate(horizon=np.arange(5001)).get_values('mean_plaquette')
)
assert abs(series[1001:].mean() - iv(1, 2) / iv(0, 2)) < 0.01
space = _space(16)
angles = _random_angles(space)
runs = [
    LatticeGaugeFieldsSystem(shape=16, angles=initial, random_state=2).prepare().simulate(horizon=np.arange(201.0))
    for initial in (angles, _gauge_transform(angles, space))
]
assert np.abs(runs[0].get_values('mean_plaquette') - runs[1].get_values('mean_plaquette')).max() < 1e-12
states = LatticeGaugeFieldsSystem(shape=6, n=3, random_state=0).prepare().simulate(horizon=np.arange(6.0))
assert set(np.round(np.mod(states.get_values('links.theta')[-1], 2 * np.pi) / (2 * np.pi / 3), 6)) <= {0.0, 1.0, 2.0}
charges = np.zeros(SIDE * SIDE)
charges[100], charges[612] = 1.0, -1.0
maxwell = LatticeGaugeFieldsSystem(dynamics='hamiltonian', charges=charges, random_state=0)
maxwell = maxwell.prepare().simulate(horizon=_horizon(50, 0.5))
assert maxwell.get_values('gauss_residual').max() < 1e-10
energy = maxwell.get_values('field_energy')
assert np.abs(energy - energy[0]).max() / energy[0] < 1e-3
assert np.ptp(maxwell.get_values('links.A')[-1]) > 0
charges = np.zeros(16)
charges[0], charges[5] = 1.0, -1.0
system = LatticeGaugeFieldsSystem(shape=4, dynamics='hamiltonian', charges=charges).prepare().system_
np.testing.assert_array_equal(system.get_params()['maxwell__charges'], charges)
assert [element.label for element in system.elements] == ['links']
for charges in (np.ones(16), np.zeros(5)):
    with expect_error(ValidationError, 'total 0'):
        LatticeGaugeFieldsSystem(shape=4, dynamics='hamiltonian', charges=charges).prepare()
with expect_error(ValidationError, 'The dynamics of'):
    LatticeGaugeFieldsSystem(shape=4, dynamics='quantum').prepare()

for extents in ((1, 1), (2, 2)):
    space = _space(8)
    angles = _random_angles(space)
    values = [
        gauge_observables(item, kind='wilson', space=space, extents=extents).value[0]
        for item in (angles, _gauge_transform(angles, space))
    ]
    assert abs(values[0] - values[1]) < 1e-12
space = _space(6)
angles = _random_angles(space)
sums = space.incidences_[1] @ angles
assert math.isclose(gauge_observables(angles, kind='wilson', space=space).value[0], np.cos(sums).mean(), rel_tol=1e-6)
space = _space(4)
angles = np.where(space.link_axes_ == 1, np.pi / 4, 0.0)
assert math.isclose(gauge_observables(angles, kind='polyakov', space=space).value[0], -1.0, rel_tol=1e-6)
random = _random_angles(space)
values = [
    gauge_observables(item, kind='polyakov', space=space).value[0] for item in (random, _gauge_transform(random, space))
]
assert abs(values[0] - values[1]) <= 1e-12
space = _space(8)
values = gauge_observables(np.stack([_random_angles(space, s) for s in range(5)]), kind='charge', space=space).value
assert np.abs(values - np.round(values)).max() < 1e-9
assert np.any(np.round(values) != 0)
space = _space(4)
field = np.zeros(32)
field[0] = 1.0
assert gauge_observables(field, kind='gauss', space=space, charges=-space.incidences_[0].T @ field).value[0] == 0.0
assert gauge_observables(field, kind='gauss', space=space).value[0] == 1.0
run = LatticeGaugeFieldsSystem(shape=4, random_state=0).prepare().simulate(horizon=np.arange(4.0))
assert gauge_observables(run, kind='wilson', space=_space(4), variables='links.theta').value.shape == (4,)
with expect_error(AnalysisError, 'periodic'):
    gauge_observables(np.zeros(32), kind='wilson', space=CellComplexSpace(LatticeSpace((4, 4), boundary='fixed')))
with expect_error(AnalysisError, 'kind'):
    gauge_observables(np.zeros(32), kind='volume', space=_space(4))
with expect_error(AnalysisError, 'two-dimensional'):
    gauge_observables(np.zeros(32), kind='charge', space=CellComplexSpace(LatticeSpace((3, 3, 3))))
