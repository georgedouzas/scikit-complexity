"""
# Size-structured forest

Trees grow in height, shade the trees below them, and compete for canopy space and resources, while their seeds
disperse to found saplings nearby. The density of trees over position and height follows a McKendrick-von Foerster
equation, where the light at a height is the exponential of the canopy integrated from that height to the top. On a
strip of forest whose surroundings were cleared, no seeds come from beyond the edges. The image shows the density over
position across the strip, down, and height, across.
"""

# %%
# The example builds `ForestSizeStructureSystem` on a strip of width 10 cut into 40 positions, with heights from the
# sapling height 0.1 to the asymptotic height 50 in 100 cells, a Hurst exponent of 1, and the dispersal length 1. The
# observer saves every frame of 5 up to `t = 200`.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, exp
from sage.modules.free_module_element import FreeModuleElement

from shared.biology.populations import PopulationDensityElement
from shared.checks import check_system, expect_error
from shared.general.elements import NonnegativeElement
from shared.general.reactions import ReactionInteraction
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.components.laws.utils import (
    convolve,
    coordinate,
    cumulative_integral,
    displacement,
    divergence,
    reduce_axes,
    where,
)
from skcomplex.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

HEIGHT_AXIS = 1


FOREST_SIZE_STRUCTURE_SOLVER = RungeKuttaSolver(dt=0.1)


class SizeGrowthInteraction(Interaction):
    """Size growth `du/dt + divergence(a u) = source(ns)` of a size density `u` by a growth rate.

    Ecology names it the growth of individuals along a size axis, the transport term of a size-structured population.
    The drift field is `a(ns)`. The interaction sets the rate `-divergence(a u)` of the drift times the state, in
    conservative form, so the total of the state on a periodic field stays constant and a finite-volume field takes
    the differences of the flux between cells under its scheme. The drift is one expression for a field of one
    dimension, or one per dimension, of the states and parameters of the field, and may read other states than the one
    it carries, such as the flow of a fluid derived from a streamfunction, or the drift of a probability density in a
    Fokker-Planck equation.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the field whose state is carried.

        state:
            The name of the carried state of the field.

        drift:
            A function of the namespace that returns the drift, or one drift per dimension.

        source:
            A function of the namespace that returns the source, or `None` for none.

        sources:
            The paths of other elements the drift and the source read, as the namespaces `sources`. A field over the
            position lattice of a target on a phase space is read broadcast along the class axes.

    Raises:
        ValidationError:
            The state is not a name, or a function is not callable.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'u',
        drift: Callable[[SimpleNamespace], object] | None = None,
        source: Callable[[SimpleNamespace], object] | None = None,
        sources: tuple[Role, ...] = (),
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.drift = drift
        self.source = source
        self.sources = sources

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The state is not a name, or a function is not callable.
        """
        super()._check()
        if not isinstance(self.state, str) or not self.state.isidentifier():
            error_msg = f'{type(self).__name__} {self.label!r} carries the state {self.state!r}, which is no name.'
            raise ValidationError(error_msg)
        if not callable(self.drift):
            error_msg = f'The drift of {self.label!r} is {self.drift!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)
        if self.source is not None and not callable(self.source):
            error_msg = f'The source of {self.label!r} is {self.source!r}. Give a function of the namespace.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of the divergence of the flux and of the source.

        Args:
            context:
                The namespace of the target and the sources, the time `t`, and the parameters.
        """
        super()._prepare(context)
        state = getattr(context.target, self.state)
        drift = cast('Callable[[SimpleNamespace], object]', self.drift)(context)
        components = drift if isinstance(drift, FreeModuleElement | list | tuple) else [drift]
        self.laws_ = [DynamicLaw(target=state, rate=-divergence([SR(component) * state for component in components]))]
        if self.source is not None:
            self.laws_.append(DynamicLaw(target=state, rate=self.source(context)))


class ForestSizeStructureSystem(BaseSystem):
    """The McKendrick-von Foerster density of trees over position and height.

    The position runs across a strip.

    The density `f(x, h)` of trees of height `h` at position `x` across a forest strip grows in height at the rate `I (1
    - h / top)`, where the light `I = exp(-shading int_h^top f(x, h') h'^(2H) dh')` falls through the canopy of taller
    trees by the Beer-Lambert law. Trees die from competition for canopy space at the rate `I h^(2H) f` and for
    resources at the rate `I (1 - h / top) a / h`, where `a = R / resources` and `R = int h^(1+2H) f dh` is the resource
    consumption of the trees at `x`. Saplings enter at the height `sapling` from the seeds `int K(x - x') R(x') dx'` of
    the trees around, dispersed by the exponential kernel `K` of length `dispersal` and integral `fecundity`, and no
    seed comes from beyond the edges of the strip, where the forest was removed. Time and density are rescaled so that
    the growth rate and the canopy mortality are one (Grilletta et al. 2026, arXiv 2608.11918 Eq. 9, 10, 16, and 25).
    The kernel is the exponential of Eq. 35 along the axis across the strip, normalized in one dimension. The system has
    the density `forest.x` over position and height.

    Args:
        positions:
            The number of positions across the strip.

        heights:
            The number of cells of the height axis.

        width:
            The width `L` of the strip.

        dispersal:
            The dispersal length `xi`.

        hurst:
            The Hurst exponent `H` of the crown radius, which scales as `h^H`.

        sapling:
            The height `h0` at which saplings enter.

        top:
            The asymptotic height `h_u`.

        shading:
            The light attenuation `gamma`.

        fecundity:
            The integral `kappa` of the dispersal kernel.

        resources:
            The resource flux `R_a`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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

    References:
        - Grilletta et al. 2026
    """

    _topics = ('field', 'size structure', 'forest', 'integral operator', 'dispersal', 'pde')

    def __init__(
        self,
        *,
        positions: int = 40,
        heights: int = 100,
        width: float = 10.0,
        dispersal: float = 1.0,
        hurst: float = 1.0,
        sapling: float = 0.1,
        top: float = 50.0,
        shading: float = 1.0,
        fecundity: float = 0.01,
        resources: float = 125.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = FOREST_SIZE_STRUCTURE_SOLVER,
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
        self.positions = positions
        self.heights = heights
        self.width = width
        self.dispersal = dispersal
        self.hurst = hurst
        self.sapling = sapling
        self.top = top
        self.shading = shading
        self.fecundity = fecundity
        self.resources = resources

    def _build_system(self) -> System:
        """Return the system of the McKendrick-von Foerster density of trees."""
        step = (self.top - self.sapling) / self.heights
        position = LatticeSpace(
            (self.positions,),
            spacing=self.width / self.positions,
            boundary='fixed',
            discretization='finite-volume',
            scheme='rusanov',
            scheme_params={'limiter': None},
        )
        space = PhaseSpace(position, [('h', self.heights, self.sapling, self.top, False)])
        centres = space.prepare().coordinates_['h']
        start = np.tile(0.1 * (centres / self.sapling) ** -2.0, (self.positions, 1))
        forest = PopulationDensityElement('forest', x=start, space=space)
        h = coordinate('h')
        growth = 1 - h / self.top
        kernel = self.fecundity / (2 * self.dispersal) * exp(-abs(displacement(0)) / self.dispersal)

        def light(s: SimpleNamespace) -> Expression:
            return exp(
                -self.shading * cumulative_integral(s.target.x * h ** (2 * self.hurst), HEIGHT_AXIS, reverse=True),
            )

        def demography(s: SimpleNamespace) -> Expression:
            consumption = reduce_axes(s.target.x * h ** (1 + 2 * self.hurst), ('h',))
            recruits = where(h < self.sapling + step, light(s) * growth * convolve(consumption, kernel) / step, 0)
            mortality = light(s) * (h ** (2 * self.hurst) * s.target.x + growth * consumption / (self.resources * h))
            return recruits - mortality * s.target.x

        grow = SizeGrowthInteraction(
            'growth',
            target='forest',
            state='x',
            drift=lambda s: [0, light(s) * growth],
        )
        demographics = Interaction(
            'demography',
            roles={'target': 'forest'},
            laws=lambda s: [DynamicLaw(target=s.target.x, rate=demography(s))],
        )
        return System(
            self.label,
            elements=[forest],
            interactions=[grow, demographics],
        )


SYSTEM = 'forest_size_structure'
POSITIONS, HEIGHTS = 40, 100

system = ForestSizeStructureSystem(positions=POSITIONS, heights=HEIGHTS).prepare().system_
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='forest/x', interval=1)
trajectory = (
    system.set_params(solver=RungeKuttaSolver(dt=0.1))
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(41) * 5.0)
)

# %%
# Edges deplete small trees
# -------------------------
# Near the edges a site receives seeds only from one side, so fewer saplings enter. The small trees, whose numbers are
# set by recruitment, should be strongly depleted there, while the tall trees, whose numbers are set by competition for
# canopy space, should barely change. In the bulk, the tree-size distribution should fall as a power of the height,
# close to `h^-(1 + 2H) = h^-3` among the tall trees.

space = system.elements[0].space.prepare()
heights = space.coordinates_['h']
positions = (np.arange(POSITIONS) + 0.5) * 10 / POSITIONS
density = trajectory.get_values('forest.x')[-1].reshape(POSITIONS, HEIGHTS)
bulk, edge = density[POSITIONS // 2], density[0]
fig, (sizes, profile) = plt.subplots(1, 2, figsize=(11, 4))
sizes.loglog(heights, bulk, label='bulk')
sizes.loglog(heights, edge, label='edge')
sizes.loglog(heights, bulk[20] * (heights / heights[20]) ** -3.0, 'k--', label='h^-3')
sizes.set_xlabel('height h')
sizes.set_ylabel('density of trees')
sizes.set_title('Tree-size distributions')
sizes.legend()
total = density.sum(axis=1) * space.spacings_[1]
small = density[:, heights < 1.0].sum(axis=1)
tall = density[:, heights > 10.0].sum(axis=1)
profile.plot(positions, total / total[POSITIONS // 2], label='all trees')
profile.plot(positions, small / small[POSITIONS // 2], label='trees below 1')
profile.plot(positions, tall / tall[POSITIONS // 2], label='trees above 10')
profile.set_xlabel('position across the strip')
profile.set_ylabel('density relative to the bulk')
profile.set_title('The edges lose small trees')
profile.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the edges deplete the small trees, the density becomes
# stationary, and the population density element behaves as a nonnegative element.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(ForestSizeStructureSystem(positions=POSITIONS, heights=HEIGHTS))

# Check that the strip edges hold fewer trees than the bulk, and deplete small trees more than tall ones.
system = ForestSizeStructureSystem(positions=20, heights=40, top=10.0).prepare().system_
trajectory = system.set_params(solver=RungeKuttaSolver(dt=0.1)).prepare().simulate(horizon=_horizon(60, 60))
density = trajectory.get_values('forest.x')[-1].reshape(20, 40)
edge, bulk = density[0], density[10]
assert edge.sum() < 0.8 * bulk.sum()
assert edge[0] / bulk[0] < edge[-10] / bulk[-10]
assert np.all(density >= 0)

# Check that the density of the strip settles, changing by less than one percent over the last ten time units.
system = ForestSizeStructureSystem(positions=10, heights=30, top=10.0, width=4.0).prepare().system_
trajectory = system.set_params(solver=RungeKuttaSolver(dt=0.1)).prepare().simulate(horizon=_horizon(120, 10))
values = trajectory.get_values('forest.x')
assert np.abs(values[-1] - values[-2]).max() < 0.01 * np.abs(values[-1]).max()

# Check that the realization subclasses the general element and takes its value, number of members, and space.
element = PopulationDensityElement('a', x=0.5)
assert isinstance(element, NonnegativeElement)
assert element.get_params() == {'label': 'a', 'x': 0.5, 'n_members': None, 'space': None}

# Check that the realization on a lattice of classes holds one value per class.
density = PopulationDensityElement('density', x=np.full(4, 0.25), space=LatticeSpace(4, boundary='fixed'))
decay = ReactionInteraction('decay', target='density', reactants={'x': 1}, k=1.0)
trajectory = System(elements=[density], interactions=[decay]).prepare().simulate(horizon=np.arange(2.0))
np.testing.assert_allclose(trajectory.get_lattice('density.x')[-1], np.full(4, 0.25 * np.exp(-1.0)), rtol=1e-4)

# Check that preparing rejects a negative value.
with expect_error(ValidationError):
    System(elements=[PopulationDensityElement('a', x=-1.0)]).prepare()
