"""
# Lattice Yang-Mills and pure lattice QCD

SU(2) or SU(3) matrices on the links of a periodic lattice sample the Wilson action `-(beta / N) sum_p Re tr U_p`,
where `U_p` is the ordered product of the link matrices around a plaquette. The matrices do not commute, so the order of
the product matters, and SU(3) is the gauge group of quantum chromodynamics. In two dimensions the plaquettes are
independent, so the mean plaquette is a one-plaquette integral over the group. With two time slices, the Polyakov loop
that winds along the time axis orders above a critical coupling, the deconfinement of quarks into a plasma.
"""

# %%
# The plaquette against the one-plaquette integral
# ------------------------------------------------
# On an 8 by 8 lattice the mean plaquette matches `I_2(beta) / I_1(beta)` for SU(2) and the integral over the
# eigenvalue angles of SU(3), weighted by the Haar measure.

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from scipy.special import iv

from shared.checks import check_system, expect_error
from shared.physics.fields import WilsonSamplingInteraction
from shared.physics.yang_mills import gauge_observables
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, CellComplexSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import AnalysisError, ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import MatrixGroup, Observable, check_random_state

COLOR = MatrixGroup('SU', 3)


ISOSPIN = MatrixGroup('SU', 2)


class ColorLinkElement(Element):
    """Link of a lattice with an SU(3) matrix `U`.

    The matrix is the parallel transport of color along the link.

    Args:
        label:
            The label of the link or the group on the links.

        U:
            The real components of the matrix of the link, the identity by default.

        space:
            The cell complex whose edges hold one link each, or `None` for one link.

        on:
            `'edges'` for one link per edge of the space.
    """

    def __init__(
        self,
        label: str,
        *,
        U: Annotated[object, COLOR] = tuple(COLOR.identity),
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.U = U


class IsospinLinkElement(Element):
    """Link of a lattice with an SU(2) matrix `U`.

    The matrix is the parallel transport of isospin along the link.

    Args:
        label:
            The label of the link or the group on the links.

        U:
            The real components of the matrix of the link, the identity by default.

        space:
            The cell complex whose edges hold one link each, or `None` for one link.

        on:
            `'edges'` for one link per edge of the space.
    """

    def __init__(
        self,
        label: str,
        *,
        U: Annotated[object, ISOSPIN] = tuple(ISOSPIN.identity),
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.U = U


LINKS = {2: (IsospinLinkElement, ISOSPIN), 3: (ColorLinkElement, COLOR)}


class LatticeYangMillsSystem(BaseSystem):
    """SU(2) or SU(3) matrices on the links of a periodic lattice.

    The matrices are sampled by the Wilson action.

    The link matrices sample the Wilson action `-(beta / N) sum_p Re tr U_p` under discrete time, where `U_p` is the
    ordered product of the link matrices around the plaquette `p`, with the inverse of a link traversed against its
    orientation. Every sweep proposes `hits` Metropolis moves per link, each a product with a random matrix of the group
    near the identity, and projects the links back onto the group. SU(2) is the isospin connection of the weak force,
    and SU(3) the color connection of the strong force, so that SU(3) is pure lattice QCD. The last axis has `extent`
    sites, the inverse temperature of the lattice, along which the Polyakov loop winds. In two dimensions the plaquettes
    are independent, and the SU(2) mean plaquette at large size is `I_2(beta) / I_1(beta)`.

    Args:
        shape:
            The number of sites along every axis but the last.

        dimension:
            The number of axes of the lattice.

        extent:
            The number of sites along the last axis, or `None` for `shape`.

        colors:
            The degree `N` of the group SU(N), 2 or 3.

        beta:
            The inverse coupling of the Wilson action, `2 N / g^2`.

        width:
            The spread around the identity of the matrices that move a link.

        hits:
            The number of moves proposed per link and sweep.

        links:
            The initial link matrices, one `N` by `N` complex matrix per link, or `None` for matrices drawn from the
            Haar measure of the group.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial link matrices.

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
            The number of colors is not 2 or 3, or the initial links do not hold one matrix of the group per link.

    References:
        - Satz 2022
        - Schwichtenberg 2020
        - Wilson 1974
        - Creutz 1980
    """

    _topics = ('gauge', 'lattice', 'monte carlo', 'yang-mills', 'qcd', 'cell complex')

    @staticmethod
    def _get_mean_plaquette(
        space: CellComplexSpace,
        group: MatrixGroup,
        t: float,
        values: Mapping[str, object],
    ) -> float:
        """Return the mean of `Re tr U_p / N` over the plaquettes."""
        del t
        matrices = group.get_matrices_of(np.reshape(np.asarray(values['links.U'], dtype=float), (-1, group.size)))
        plaquettes = group.get_holonomy_of(matrices, space.boundaries_, space.boundary_signs_)
        return float(np.trace(plaquettes, axis1=-2, axis2=-1).real.mean() / group.degree)

    @staticmethod
    def _get_polyakov_loop(
        space: CellComplexSpace,
        group: MatrixGroup,
        t: float,
        values: Mapping[str, object],
    ) -> float:
        """Return the modulus of the mean of `tr P / N` over the loops along the last axis.

        The loops wind along the last axis.
        """
        del t
        links = np.reshape(np.asarray(values['links.U'], dtype=float), (-1, group.size))
        return float(gauge_observables(links, kind='polyakov', space=space, group=group).value[0])

    def __init__(
        self,
        *,
        shape: int = 6,
        dimension: int = 4,
        extent: int | None = None,
        colors: int = 2,
        beta: float = 2.3,
        width: float = 0.5,
        hits: int = 4,
        links: npt.ArrayLike | None = None,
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
        self.extent = extent
        self.colors = colors
        self.beta = beta
        self.width = width
        self.hits = hits
        self.links = links

    @staticmethod
    def _get_yang_mills_observables(space: CellComplexSpace, group: MatrixGroup) -> list[Observable]:
        """Return the mean plaquette and the Polyakov loop of the links."""
        return [
            Observable(
                'mean_plaquette',
                function=partial(LatticeYangMillsSystem._get_mean_plaquette, space, group),
            ),
            Observable('polyakov_loop', function=partial(LatticeYangMillsSystem._get_polyakov_loop, space, group)),
        ]

    def _check(self) -> None:
        """Raise an error for a model parameter the system cannot take.

        Raises:
            ValidationError:
                The number of colors is not 2 or 3, or the initial links do not fit the lattice and the group.
        """
        super()._check()
        owner = self._get_owner()
        if self.colors not in LINKS:
            error_msg = (
                f'The colors of {owner} is {self.colors!r}. The lattice gauge group is SU(2) or SU(3), so give 2 or 3.'
            )
            raise ValidationError(error_msg)
        if self.links is None:
            return
        _, group = LINKS[self.colors]
        count = self._get_space().incidences_[0].shape[0]
        matrices = np.asarray(self.links, dtype=complex)
        if matrices.shape != (count, self.colors, self.colors) or not np.allclose(
            group.get_projection_of(matrices),
            matrices,
        ):
            error_msg = (
                f'The links of {owner} are {matrices.shape[0]} matrices of the shape {matrices.shape[1:]}, but the '
                f'lattice takes {count} matrices of SU({self.colors}), one per link.'
            )
            raise ValidationError(error_msg)

    def _get_space(self) -> CellComplexSpace:
        """Return the prepared cell complex of the periodic lattice, longer along time when an extent is given."""
        shape = (self.shape,) * (self.dimension - 1) + (self.shape if self.extent is None else self.extent,)
        return CellComplexSpace(LatticeSpace(shape)).prepare()

    def _build_system(self) -> System:
        """Return SU(2) or SU(3) matrices on the links of a periodic lattice, sampled by the Wilson action."""
        element, group = LINKS[self.colors]
        space = self._get_space()
        count = space.incidences_[0].shape[0]
        if self.links is None:
            matrices = group.get_uniform_of(check_random_state(self.random_state), count)
        else:
            matrices = np.asarray(self.links, dtype=complex)
        group_links = element('links', U=group.get_components_of(matrices), space=space, on='edges')
        sampling = WilsonSamplingInteraction(
            'wilson',
            target='links',
            beta=self.beta,
            state='U',
            width=self.width,
            group=group,
            hits=self.hits,
        )
        observables = tuple(self._get_yang_mills_observables(space, group))
        return System(self.label, elements=[group_links], interactions=[sampling], observables=observables)


SYSTEM = 'lattice_yang_mills'


def _su3_plaquette(beta):
    """Return the mean of `Re tr U / 3` over SU(3) with the weight `exp(beta Re tr U / 3)` and the Haar measure."""
    angles = np.linspace(-np.pi, np.pi, 200, endpoint=False)
    first, second = np.meshgrid(angles, angles)
    phases = np.exp(1j * np.stack([first, second, -first - second]))
    haar = np.prod([np.abs(phases[i] - phases[j]) ** 2 for i, j in ((0, 1), (0, 2), (1, 2))], axis=0)
    traces = phases.sum(axis=0).real / 3
    weights = haar * np.exp(beta * traces)
    return (weights * traces).sum() / weights.sum()


couplings = {2: [0.5, 1.5, 3.0, 5.0], 3: [1.0, 3.0, 6.0, 10.0]}
measured = {}
for colors, betas in couplings.items():
    measured[colors] = [
        LatticeYangMillsSystem(shape=8, dimension=2, colors=colors, beta=beta, random_state=0)
        .prepare()
        .simulate(horizon=150)
        .get_values('mean_plaquette')[50:]
        .mean()
        for beta in betas
    ]

grid = np.linspace(0.1, 10.0, 100)
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(grid, iv(2, grid) / iv(1, grid), color='tab:blue', label='SU(2), I_2 / I_1')
ax.plot(grid, [_su3_plaquette(beta) for beta in grid], color='tab:orange', label='SU(3), Haar integral')
ax.plot(couplings[2], measured[2], 'o', color='tab:blue', label='SU(2), sampled')
ax.plot(couplings[3], measured[3], 's', color='tab:orange', label='SU(3), sampled')
ax.set_xlabel('beta')
ax.set_ylabel('mean plaquette')
ax.set_title('Two-dimensional Wilson action')
ax.legend()
plt.show()

# %%
# Deconfinement of SU(2)
# ----------------------
# On a 6 by 6 by 6 lattice with two time slices, the modulus of the mean Polyakov loop is small in the confined phase
# and grows above the critical coupling near `beta = 1.9`.

betas = np.linspace(1.4, 2.6, 5)
loops = [
    LatticeYangMillsSystem(shape=6, extent=2, beta=beta, random_state=0)
    .prepare()
    .simulate(horizon=150)
    .get_values('polyakov_loop')
    for beta in betas
]

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(betas, [series[50:].mean() for series in loops], 'o-')
ax.set_xlabel('beta')
ax.set_ylabel('|mean Polyakov loop|')
ax.set_title('SU(2) with two time slices')
plt.show()

# %%
# Thermalization of pure lattice QCD
# ----------------------------------
# SU(3) links on a 4^4 lattice at `beta = 5`, from random matrices and from the identity, relax to the same mean
# plaquette. The default blueprint records the hot start.

cold = np.broadcast_to(np.eye(3), (1024, 3, 3))
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=10)
fig, ax = plt.subplots(figsize=(6, 4))
for label, links in (('hot start', None), ('cold start', cold)):
    system = LatticeYangMillsSystem(shape=4, colors=3, beta=5.0, width=0.3, links=links, random_state=0)
    observers = [observer] if links is None else []
    ax.plot(system.prepare().simulate(horizon=100, observers=observers).get_values('mean_plaquette'), label=label)
ax.set_xlabel('sweep')
ax.set_ylabel('mean plaquette')
ax.set_title('SU(3) Wilson action at beta = 5')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, SU(2) on a 4^4 lattice has the known plaquette and
# deconfines at strong coupling, SU(3) links stay in the group, matrix loops are gauge invariant, and the Wilson
# sampling the system is built on reproduces the exact plaquettes of two dimensions, keeps its links in the
# group, and rejects the moves, rules, and schedules of scalars.

check_system(LatticeYangMillsSystem(shape=4, colors=3, beta=5.0, width=0.3, random_state=0))


def _space(shape):
    """Return the prepared complex of a periodic lattice."""
    return CellComplexSpace(LatticeSpace(shape)).prepare()


def _random_links(space, group, seed=0):
    """Return random link matrices of a complex."""
    return group.get_uniform_of(np.random.default_rng(seed), space.incidences_[0].shape[0])


def _gauge_transform(links, space, group, seed=1):
    """Return link matrices after a random gauge transformation of the sites, `g_x U g_y^-1` on a link from x to y."""
    gauge = group.get_uniform_of(np.random.default_rng(seed), space.size_)
    sources, targets = space.edges_[None]
    return gauge[sources] @ links @ np.conj(np.swapaxes(gauge[targets], -1, -2))


series = LatticeYangMillsSystem(shape=4, random_state=0).prepare().simulate(horizon=100)
assert abs(series.get_values('mean_plaquette')[30:].mean() - 0.60) < 0.03
polyakov = [
    LatticeYangMillsSystem(shape=4, extent=2, beta=beta, random_state=0)
    .prepare()
    .simulate(horizon=100)
    .get_values('polyakov_loop')[30:]
    .mean()
    for beta in (1.5, 2.6)
]
assert polyakov[1] > 3 * polyakov[0]
space = _space((4, 4, 4))
cold = np.broadcast_to(np.eye(3), (space.incidences_[0].shape[0], 3, 3))
run = (
    LatticeYangMillsSystem(shape=4, dimension=3, colors=3, beta=1.0, links=cold, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(11.0))
)
plaquettes = run.get_values('mean_plaquette')
assert abs(plaquettes[0] - 1.0) <= 1e-6
assert plaquettes[-1] < 0.5
matrices = COLOR.get_matrices_of(run.get_values('links.U')[-1])
assert np.allclose(COLOR.get_projection_of(matrices), matrices, atol=1e-12)
for group, kind in [(ISOSPIN, 'wilson'), (COLOR, 'wilson'), (COLOR, 'polyakov')]:
    space = _space((4, 4, 3))
    links = _random_links(space, group)
    values = [
        gauge_observables(group.get_components_of(item), kind=kind, space=space, extents=(2, 1), group=group).value[0]
        for item in (links, _gauge_transform(links, space, group))
    ]
    assert abs(values[0] - values[1]) <= 1e-12
space = _space((4, 4))
links = _random_links(space, COLOR)
holonomies = COLOR.get_holonomy_of(links, space.boundaries_, space.boundary_signs_)
expected = np.trace(holonomies, axis1=1, axis2=2).real.mean() / 3
loop = gauge_observables(COLOR.get_components_of(links), kind='wilson', space=space, group=COLOR).value[0]
assert abs(loop - expected) <= 1e-12
space = _space((3, 2))
links = np.broadcast_to(np.eye(2, dtype=complex), (space.incidences_[0].shape[0], 2, 2)).copy()
links[space.link_axes_ == 1] = np.diag([1j, -1j])
result = gauge_observables(ISOSPIN.get_components_of(links)[None], kind='polyakov', space=space, group=ISOSPIN)
np.testing.assert_allclose(result.value, [1.0], rtol=1e-6)
run = LatticeYangMillsSystem(shape=3, dimension=2, random_state=0).prepare().simulate(horizon=np.arange(4.0))
assert gauge_observables(run, kind='wilson', space=_space((3, 3)), variables='links.U', group=ISOSPIN).value.shape == (
    4,
)
for kind in ('charge', 'gauss'):
    with expect_error(AnalysisError, 'Matrix links'):
        gauge_observables(np.zeros(32), kind=kind, space=_space((4, 4)), group=ISOSPIN)
for arguments, match in [
    ({'colors': 4}, 'SU\\(2\\) or SU\\(3\\)'),
    ({'links': np.zeros((8, 2, 2))}, 'one per link'),
    ({'links': 2 * np.broadcast_to(np.eye(2), (8, 2, 2))}, 'one per link'),
]:
    with expect_error(ValidationError, match):
        LatticeYangMillsSystem(shape=2, dimension=2, **arguments).prepare()

# The Wilson sampling of matrix links, on links that also carry a coupling.


class _IsospinLinks(Element):
    """Links with a matrix of SU(2) each and a coupling `beta`."""

    def __init__(
        self,
        label: str,
        *,
        U: Annotated[object, ISOSPIN] = tuple(ISOSPIN.identity),
        beta: float = 2.0,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.U = U
        self.beta = beta


class _ColorLinks(Element):
    """Links with a matrix of SU(3) each and a coupling `beta`."""

    def __init__(
        self,
        label: str,
        *,
        U: Annotated[object, COLOR] = tuple(COLOR.identity),
        beta: float = 4.0,
        space: BaseSpace | None = None,
        on: str | None = None,
    ) -> None:
        super().__init__(label, space=space, on=on)
        self.U = U
        self.beta = beta


def _matrix_system(shape, group, sampling, seed=0, element=_IsospinLinks, *, beta=4.0):
    """Return a system of matrix links of a lattice complex from random links, sampled by an interaction."""
    space = CellComplexSpace(LatticeSpace(shape)).prepare()
    initial = group.get_components_of(group.get_uniform_of(np.random.default_rng(seed), space.incidences_[0].shape[0]))
    links = element('links', U=initial, beta=beta, space=space, on='edges')
    return space, System(elements=[links], interactions=[sampling]).prepare()


def _matrix_sampling(group, **arguments):
    """Return the sampling of matrix links by the Wilson action at the inverse coupling 4."""
    settings = {'move': 'rotate', 'width': 0.6, 'schedule': 'colored', 'hits': 4, 'beta': 4.0, **arguments}
    return WilsonSamplingInteraction('wilson', target='links', state='U', group=group, **settings)


def _plaquettes(space, group, values):
    """Return the mean of `Re tr U_p / N` over the plaquettes at every frame."""
    loops = [
        group.get_holonomy_of(group.get_matrices_of(frame), space.boundaries_, space.boundary_signs_)
        for frame in values
    ]
    return np.trace(np.stack(loops), axis1=-2, axis2=-1).real.mean(axis=1) / group.degree


space, sampled = _matrix_system((16, 16), ISOSPIN, _matrix_sampling(ISOSPIN, beta=2.0), beta=2.0)
values = sampled.set_params(random_state=3).prepare().simulate(horizon=400).get_values('links.U')
assert abs(_plaquettes(space, ISOSPIN, values)[101:].mean() - iv(2, 2) / iv(1, 2)) < 0.01
space, sampled = _matrix_system((12, 12), COLOR, _matrix_sampling(COLOR), element=_ColorLinks)
values = sampled.set_params(random_state=4).prepare().simulate(horizon=300).get_values('links.U')
assert abs(_plaquettes(space, COLOR, values)[101:].mean() - _su3_plaquette(4.0)) < 0.01
for schedule in ('colored', 'random-sequential'):
    _, sampled = _matrix_system((4, 4), COLOR, _matrix_sampling(COLOR, schedule=schedule), element=_ColorLinks)
    values = sampled.set_params(random_state=0).prepare().simulate(horizon=20).get_values('links.U')
    matrices = COLOR.get_matrices_of(values[-1])
    assert np.abs(matrices @ np.conj(np.swapaxes(matrices, -1, -2)) - np.eye(3)).max() < 1e-12
    assert np.abs(np.linalg.det(matrices) - 1.0).max() < 1e-12
sampling = _matrix_sampling(ISOSPIN, beta=1e12, move='random-value', hits=1)
space, sampled = _matrix_system((5, 4), ISOSPIN, sampling, beta=1e12)
plaquettes = _plaquettes(
    space,
    ISOSPIN,
    sampled.set_params(random_state=1).prepare().simulate(horizon=10).get_values('links.U'),
)
assert np.all(np.diff(plaquettes) >= -1e-12)
assert plaquettes[-1] > plaquettes[0]


def _move(matrices, random):
    """Return the matrices moved by a random rotation near the identity."""
    return ISOSPIN.get_near_identity_of(random, 0.3, len(matrices)) @ matrices


runs = []
for seed in (5, 5, 6):
    _, sampled = _matrix_system((4, 4), ISOSPIN, _matrix_sampling(ISOSPIN, move=_move, rule='glauber'))
    runs.append(sampled.set_params(random_state=seed).prepare().simulate(horizon=5).get_values('links.U'))
assert np.array_equal(runs[0], runs[1])
assert not np.array_equal(runs[0], runs[2])
for arguments, match in [
    ({'move': 'flip'}, 'moves matrices of a group'),
    ({'rule': 'heat-bath'}, "takes the rule 'metropolis' or 'glauber'"),
    ({'schedule': 'checkerboard'}, 'updates edges of a cell complex'),
]:
    with expect_error(ValidationError, match):
        _matrix_sampling(ISOSPIN, **arguments).prepare()
for group, arguments, match in [
    ('SU(2)', {}, "group of sampling 'wilson' is a MatrixGroup"),
    (ISOSPIN, {'hits': 0}, "sampling 'wilson' proposes at least one move"),
]:
    with expect_error(ValidationError, match):
        _matrix_sampling(group, **arguments).prepare()
sites = _IsospinLinks('links', U=np.tile(ISOSPIN.identity, (16, 1)), space=LatticeSpace((4, 4)))
with expect_error(ValidationError, 'edges of a CellComplexSpace'):
    System(elements=[sites], interactions=[_matrix_sampling(ISOSPIN)], random_state=0).prepare().simulate(horizon=1)
