"""
# Trimorphic multilevel selection

Groups hold cooperators, defectors, and altruistic punishers, so their compositions are points of a triangle, the
2-simplex of three frequencies. Within groups, defectors outcompete cooperators and punishers, and punishers pay to
punish defectors. Between groups, a group wins a pairwise conflict with a probability that grows with the difference of
the fractions of non-defectors. The image shows the density of groups on the simplex, with the fraction of cooperators
down and the fraction of defectors across, empty beyond the slanted face.
"""

# %%
# The example builds `TrimorphicMultilevelSelectionSystem` on a simplex of 30 cells per axis, with a benefit of 3, a
# punishment of 0.5, a per-interaction cost of 0.1, and between-group conflict of strength `lambda = 4`. The density
# starts uniform. The observer saves every frame of 1 up to `t = 30`.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet
from scipy.stats import irwinhall

from shared.checks import check_system, expect_error
from shared.social.cooperation import (
    SIMPLEX_SAMPLES,
    Fraction,
    NonlinearPairwiseGroupConflictSystem,
    SelectionDriftInteraction,
)
from shared.social.kinetics import ActivityDensityElement
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    coordinate,
    divergence,
    integral_transform,
    integration_variable,
    moment,
)
from skcomplex.components.spaces import BaseSpace, LatticeSpace, PhaseSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable

TRIMORPHIC_MULTILEVEL_SELECTION_SOLVER = RungeKuttaSolver(dt=0.01)


TRIMORPHIC_VICTORIES = ('defectors', 'payoff')


DISCRETIZED_OPERATORS = ('laplacian', 'partial', 'upwind', 'inverse_helmholtz')


class SimplexSpace(PhaseSpace):
    """A space whose extra axes are frequencies that sum to at most one.

    A simplex is the set of frequencies that are nonnegative and sum to one, such as the shares of three strategies. The
    class axes run over `[0, 1]` with the same number of cells, and the last frequency is one minus the sum of the
    others, so two class axes hold the simplex of three frequencies. The cells cut by the slanted face are partial, and
    each cell and face keeps the fraction of its volume or area inside the simplex. Finite-volume fluxes pass only
    through the open part of each face, and reductions over the class axes weight each cell by its volume.

    Unlike `PhaseSpace`, whose class axes are independent, it constrains the frequencies to a simplex. Choose it when a
    density lives over the shares of several types.

    It appears in many fields. Populations evolve over the shares of strategies in evolutionary game theory, genotypes
    over allele frequencies in population genetics, and voters over the shares of parties.

    Args:
        position:
            The lattice of the positions.

        axes:
            The class axes, each on `[0, 1]` with the same number of cells and not periodic.

        limit:
            The largest number of sites of the space.

        label:
            The name of the space in its system, such as `'grid'`.

    Attributes:
        volumes_:
            The fraction of the volume of every cell inside the simplex, with one entry along every position axis.

        apertures_:
            The fraction of the area inside the simplex of every face along every axis of the product, one more face
            than cells along a class axis, and one entry along the position axes.

    Raises:
        PhaseSpaceTooLargeError:
            The product has more sites than the limit.
    """

    def _prepare(self, context: None = None) -> None:
        """Set the sites of the phase space and the cell volumes and face apertures.

        It first raises an error for class axes that are not intervals on `[0, 1]` of equal cells. They must have the
        same number of cells.
        """
        super()._prepare(context)
        sizes = {int(size) for _, size, _, _, _ in self.axes}
        unit = all(low == 0.0 and high == 1.0 and not periodic for _, _, low, high, periodic in self.axes)
        if len(sizes) != 1 or not unit:
            error_msg = (
                'The class axes of a simplex space are intervals on [0, 1] with the same number of cells, such as '
                f"`('x', 30, 0.0, 1.0, False)`, but they are {list(self.axes)!r}."
            )
            raise ValidationError(error_msg)
        dimensions = len(self.axes)
        cells = sizes.pop()
        positions = (1,) * len(self.position_axes_)
        indices = np.indices((cells,) * dimensions).sum(axis=0)
        self.volumes_ = np.reshape(self._get_fraction(cells - indices, dimensions), (*positions, *indices.shape))
        apertures = [np.ones((1,) * self.n_dim_) for _ in self.position_axes_]
        for axis in range(dimensions):
            faces = [cells] * dimensions
            faces[axis] = cells + 1
            grid = np.indices(faces)
            others = grid.sum(axis=0) - grid[axis]
            fraction = self._get_fraction(cells - grid[axis] - others, dimensions - 1)
            apertures.append(np.reshape(fraction, (*positions, *fraction.shape)))
        self.apertures_ = tuple(apertures)

    def _get_volumes(self) -> npt.NDArray[np.float64]:
        """Return the fraction of the volume of every cell inside the simplex."""
        return self.volumes_

    def _get_apertures(self) -> tuple[npt.NDArray[np.float64], ...]:
        """Return the fraction of every face inside the simplex along every axis."""
        return self.apertures_

    def _supports_operator(self, name: str) -> bool:
        """Check whether a field on the simplex takes an operator.

        The partial cells along the slanted face take finite-volume fluxes, reductions, and integrals, but no local
        operator of finite differences, such as `laplacian`, nor a spectral inversion.
        """
        return name not in DISCRETIZED_OPERATORS

    @staticmethod
    def _get_fraction(room: npt.NDArray[np.int_], dimensions: int) -> npt.NDArray[np.float64]:
        """Return the fraction of a unit cube whose coordinates sum to at most the room.

        The cube has a dimension, and the room is that of every cell.
        """
        if dimensions == 0:
            return (room > 0).astype(float)
        return np.asarray(irwinhall(dimensions).cdf(room), dtype=float)


class GroupDensityElement(ActivityDensityElement):
    """Density of groups over their strategy fractions, drawn as a simplex."""

    _visual = ('image', {'slices': {0: 0}})


class TrimorphicMultilevelSelectionSystem(BaseSystem):
    """The density of groups of cooperators, defectors, and altruistic punishers.

    It lives on the 2-simplex. The density `f(x, y)` of groups with fractions `x` of cooperators, `y` of defectors, and
    `1 - x - y` of punishers lives on the 2-simplex. The replicator dynamics within groups advect it, and groups win
    pairwise conflicts at the rate `group_strength f(x, y) int (rho(x, y; u, v) - rho(u, v; x, y)) f(u, v) du dv` over
    the simplex. The victory probability is `1/2 + (v - y) / 2` of the fraction of non-defectors (`'defectors'`), or the
    difference of the average payoffs normalized by their largest difference on the simplex (`'payoff'`) (Cooney 2024,
    arXiv 2405.18419 §3.2 and §7). The density starts uniform at two, so its integral is one, the cells along the
    slanted face are half cells, and no flux leaves the simplex.

    The system has the density `groups.x`.

    Args:
        n_cells:
            The number of cells of each axis of the simplex.

        victory:
            The victory probability, `'defectors'` or `'payoff'`.

        group_strength:
            The relative strength `lambda` of between-group conflict.

        benefit:
            The benefit `b` of the donation game.

        cost:
            The cost `c` of cooperating.

        punishment:
            The punishment `p` of a defector by every punisher it meets.

        interaction_cost:
            The cost `k` a punisher pays per defector it meets.

        fixed_cost:
            The fixed cost `q` of being able to punish.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    Raises:
        ValidationError:
            The victory probability is unknown.

    References:
        - Cooney 2024
    """

    _topics = ('field', 'multilevel selection', 'punishment', 'simplex', 'integral operator', 'pde')

    @staticmethod
    def _get_trimorphic_payoff(x: Fraction, y: Fraction, payoffs: tuple[float, ...]) -> Fraction:
        """Return the average payoff `G(x, y)` of a group of three kinds.

        The kinds are cooperators `x`, defectors `y`, and punishers, and the payoff follows equation 2.5.
        """
        benefit, cost, punishment, interaction, fixed = payoffs
        strength = punishment + interaction
        return (
            benefit
            - cost
            - fixed
            + fixed * x
            - (benefit - cost - fixed + strength) * y
            + strength * x * y
            + strength * y**2
        )

    @staticmethod
    def _get_payoff_range(payoffs: tuple[float, ...]) -> float:
        """Return the largest difference `G* - G_*` of the average payoffs of two groups.

        The groups lie on the simplex.
        """
        grid = np.linspace(0.0, 1.0, SIMPLEX_SAMPLES)
        x, y = np.meshgrid(grid, grid, indexing='ij')
        values = np.asarray(TrimorphicMultilevelSelectionSystem._get_trimorphic_payoff(x, y, payoffs))[x + y <= 1]
        return float(values.max() - values.min())

    def __init__(
        self,
        *,
        n_cells: int = 30,
        victory: str = 'defectors',
        group_strength: float = 4.0,
        benefit: float = 3.0,
        cost: float = 1.0,
        punishment: float = 0.5,
        interaction_cost: float = 0.1,
        fixed_cost: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TRIMORPHIC_MULTILEVEL_SELECTION_SOLVER,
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
        self.n_cells = n_cells
        self.victory = victory
        self.group_strength = group_strength
        self.benefit = benefit
        self.cost = cost
        self.punishment = punishment
        self.interaction_cost = interaction_cost
        self.fixed_cost = fixed_cost

    @staticmethod
    def _get_trimorphic_victory_gain(victory: str, payoffs: tuple[float, ...]) -> Expression:
        """Return `rho(x, y; u, v) - rho(u, v; x, y)` of the victory of a group.

        The victory is over another group on the simplex.
        """
        x, y = coordinate('x'), coordinate('y')
        u, v = integration_variable('x'), integration_variable('y')
        if victory == 'defectors':
            return v - y
        own, other = TrimorphicMultilevelSelectionSystem._get_trimorphic_payoff(
            x,
            y,
            payoffs,
        ), TrimorphicMultilevelSelectionSystem._get_trimorphic_payoff(u, v, payoffs)
        return (own - other) / TrimorphicMultilevelSelectionSystem._get_payoff_range(payoffs)

    @staticmethod
    def _get_simplex_drift(payoffs: tuple[float, ...]) -> list[Expression]:
        """Return the replicator dynamics of cooperators and defectors in a group.

        It follows equation E.20.
        """
        _, cost, punishment, interaction, fixed = payoffs
        x, y = coordinate('x'), coordinate('y')
        punished = fixed + interaction * y
        exploited = cost + fixed - punishment + punishment * x + (punishment + interaction) * y
        return [0, x * ((1 - x) * punished - y * exploited), y * ((1 - y) * exploited - x * punished)]

    def _check(self) -> None:
        """Raise an error for an unknown victory probability.

        Raises:
            ValidationError:
                The victory probability is not one of `TRIMORPHIC_VICTORIES`.
        """
        super()._check()
        NonlinearPairwiseGroupConflictSystem._check_victory(type(self).__name__, self.victory, TRIMORPHIC_VICTORIES)

    def _build_system(self) -> System:
        """Return the components built from the model constants."""
        payoffs = (self.benefit, self.cost, self.punishment, self.interaction_cost, self.fixed_cost)
        gain = self._get_trimorphic_victory_gain(self.victory, payoffs)
        axes = [('x', self.n_cells, 0.0, 1.0, False), ('y', self.n_cells, 0.0, 1.0, False)]
        position = LatticeSpace((1,), discretization='finite-volume', scheme='rusanov', scheme_params={'limiter': None})
        space = SimplexSpace(position, axes)
        groups = GroupDensityElement('groups', x=2.0 * (space.prepare().volumes_ > 0), space=space)
        drift = self._get_simplex_drift(payoffs)
        within = SelectionDriftInteraction('within', target='groups', state='x', drift=lambda _: drift)
        between = Interaction(
            'between',
            roles={'target': 'groups'},
            constants={'group_strength': self.group_strength},
            laws=lambda s: [
                DynamicLaw(
                    target=s.target.x,
                    rate=s.group_strength * s.target.x * integral_transform(s.target.x, gain, ('x', 'y')),
                ),
            ],
        )
        return System(
            self.label,
            elements=[groups],
            interactions=[within, between],
        )


SYSTEM = 'trimorphic_multilevel_selection'
CELLS = 30

system = TrimorphicMultilevelSelectionSystem(n_cells=CELLS)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='groups/x', interval=1)
trajectory = (
    system.set_params(solver=RungeKuttaSolver(dt=0.01)).prepare().simulate(horizon=np.arange(31), observers=[observer])
)

# %%
# Where the groups go
# -------------------
# Between-group conflict over the fraction of non-defectors moves the density away from the defector corner, and the
# punishers, who keep defectors out within groups, collect most of it. The fraction of non-defectors should rise under
# both victory rules, the fraction of non-defectors (`'defectors'`) and the average payoff (`'payoff'`), while the
# integral of the density stays one.

space = system.prepare().system_.elements[0].space.prepare()
weights = space.volumes_[0] / CELLS**2
cooperators, defectors = np.meshgrid(space.coordinates_['x'], space.coordinates_['y'], indexing='ij')
final = trajectory.get_values('groups.x')[-1].reshape(CELLS, CELLS)
fig, (simplex, shares) = plt.subplots(1, 2, figsize=(11, 4.5))
image = simplex.imshow(np.where(weights > 0, final, np.nan).T, origin='lower', extent=(0, 1, 0, 1), cmap='viridis')
simplex.set_xlabel('fraction of cooperators x')
simplex.set_ylabel('fraction of defectors y')
simplex.set_title('Density of groups at t = 30')
fig.colorbar(image, ax=simplex)
for victory in ('defectors', 'payoff'):
    model = TrimorphicMultilevelSelectionSystem(n_cells=CELLS, victory=victory)
    run = model.set_params(solver=RungeKuttaSolver(dt=0.01)).prepare().simulate(horizon=np.arange(31))
    values = run.get_values('groups.x').reshape(-1, CELLS, CELLS)
    shares.plot(run.times, 1 - (values * weights * defectors).sum(axis=(1, 2)), label=f'non-defectors, {victory}')
    shares.plot(
        run.times,
        ((1 - cooperators - defectors) * values * weights).sum(axis=(1, 2)),
        '--',
        label=f'punishers, {victory}',
    )
shares.set_xlabel('time t')
shares.set_ylabel('mean fraction in a group')
shares.set_title('Conflict favours non-defectors')
shares.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the mean fraction of defectors falls on the simplex while
# the integral of the density stays one, for both victory probabilities, and an unknown one is rejected. The checks of
# `SimplexSpace` follow: it cuts cells along the slanted face, closes the faces beyond the simplex, holds the volume of
# a 3-simplex, rejects axes other than unit intervals of one size, weights a moment by the cell volumes, and keeps the
# total of a replicator flow.

SIZE = 12


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x


def _simplex(size=SIZE, position=None):
    """Return the 2-simplex of three frequencies at one position, the lattice of one site by default."""
    axes = [('x', size, 0.0, 1.0, False), ('y', size, 0.0, 1.0, False)]
    return SimplexSpace(LatticeSpace((1,)) if position is None else position, axes).prepare()


def _replicator_drift(_):
    """Return the replicator dynamics of three strategies whose payoffs make the third dominate the first two."""
    x, y = coordinate('x'), coordinate('y')
    first, second = 1 - 2 * x - y, 2 - x - 3 * y
    return [0, x * ((1 - x) * first - y * second), y * ((1 - y) * second - x * first)]


def _total(s):
    """Return the integral of the density over the simplex."""
    return moment(s.x, 0, axes=('x', 'y'))


def _final_density(system, until, dt=0.02):
    """Return the initial and final density of a system of group compositions."""
    trajectory = (
        system.set_params(solver=RungeKuttaSolver(dt=dt))
        .prepare()
        .simulate(horizon=np.arange(0.0, until + until / 2, until))
    )
    values = trajectory.get_values('groups.x')
    return values[0], values[-1]


check_system(TrimorphicMultilevelSelectionSystem(n_cells=CELLS))
for victory in ('defectors', 'payoff'):
    built = TrimorphicMultilevelSelectionSystem(n_cells=16, victory=victory).prepare().system_
    simplex = built.elements[0].space.prepare()
    cell_weights = simplex.volumes_.ravel() / 16**2
    defecting = np.broadcast_to(simplex.coordinates_['y'][None, None, :], simplex.shape_).ravel()
    start, final = _final_density(built, 5.0)
    assert abs((final * cell_weights).sum() - 1.0) < 1e-10
    assert (final * cell_weights * defecting).sum() < 0.8 * (start * cell_weights * defecting).sum()
with expect_error(ValidationError, 'defectors'):
    TrimorphicMultilevelSelectionSystem(victory='fermi').prepare()

volumes = _simplex(10).volumes_.ravel()
assert (volumes == 1.0).sum() == 45
assert (volumes == 0.5).sum() == 10
assert (volumes == 0.0).sum() == 45
assert abs(volumes.sum() / 100 - 0.5) < 1e-12
apertures = _simplex(4).apertures_
np.testing.assert_array_equal(apertures[0], np.ones((1, 1, 1)))
np.testing.assert_array_equal(apertures[1][0, :, 0], [1, 1, 1, 1, 0])
np.testing.assert_array_equal(apertures[2][0, 3, :], [1, 0, 0, 0, 0])
three = SimplexSpace(LatticeSpace((1,)), [(name, 6, 0.0, 1.0, False) for name in ('x', 'y', 'z')]).prepare()
assert abs(three.volumes_.sum() / 6**3 - 1 / 6) < 1e-12
for axes in (
    [('x', 10, 0.0, 1.0, False), ('y', 12, 0.0, 1.0, False)],
    [('x', 10, 0.0, 2.0, False), ('y', 10, 0.0, 2.0, False)],
    [('x', 10, 0.0, 1.0, True), ('y', 10, 0.0, 1.0, False)],
):
    with expect_error(ValidationError, r'intervals on \[0, 1\]'):
        SimplexSpace(LatticeSpace((1,)), axes).prepare()
simplex = _simplex()
uniform = AmountElement('groups', x=2.0 * (simplex.volumes_ > 0), space=simplex)
totals = (
    System(elements=[uniform], observables=[Observable('total', _total, group='groups')])
    .prepare()
    .simulate(horizon=_horizon(0.1, 0.1))
)
assert np.abs(np.asarray(totals.get_values('total'), dtype=float) - 1.0).max() < 1e-12
for solver in (RungeKuttaSolver(dt=0.01), RungeKuttaSolver(method='ssprk', dt=0.01)):
    simplex = _simplex(
        position=LatticeSpace((1,), discretization='finite-volume', scheme='rusanov', scheme_params={'limiter': None}),
    )
    start = 2.0 * (simplex.volumes_ > 0)
    groups = AmountElement('groups', x=start, space=simplex)
    flow = Interaction(
        'flow',
        roles={'target': 'groups'},
        laws=lambda s: [
            DynamicLaw(target=s.target.x, rate=-divergence([item * s.target.x for item in _replicator_drift(s)])),
        ],
    )
    run = System(elements=[groups], interactions=[flow], solver=solver).prepare().simulate(horizon=_horizon(2, 0.5))
    final = run.get_values('groups.x')[-1].reshape(simplex.shape_)
    assert abs((final * simplex.volumes_ / SIZE**2).sum() - 1.0) < 1e-10
    assert np.all(final[simplex.volumes_ == 0] == 0.0)
    assert not np.allclose(final, start)
