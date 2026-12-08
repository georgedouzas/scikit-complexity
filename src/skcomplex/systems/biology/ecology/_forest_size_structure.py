"""Size-structured forest, a density of trees over position and height.

The density changes by shading, competition, and dispersal.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import cast

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, exp
from sage.modules.free_module_element import FreeModuleElement

from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import (
    convolve,
    coordinate,
    cumulative_integral,
    displacement,
    divergence,
    reduce_axes,
    where,
)
from ....core.components.spaces import LatticeSpace, PhaseSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.populations import PopulationDensityElement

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

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.spaces import LatticeSpace
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.ecology import SizeGrowthInteraction
        >>> space = LatticeSpace((50,), spacing=0.1, boundary='periodic', discretization='finite-volume')
        >>> values = {'u': np.exp(-((np.arange(50) - 25) / 5.0) ** 2)}
        >>> field = Element('tracer', values=values, space=space)
        >>> drift = SizeGrowthInteraction('drift', target='tracer', state='u', drift=lambda s: 1.0)
        >>> system = System(elements=[field], interactions=[drift]).prepare()
        >>> trajectory = system.simulate(horizon=1.0)
        >>> total = trajectory.get_values('tracer.u')[-1].sum()
        >>> round(float(total), 6) == round(float(values['u'].sum()), 6)
        True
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
        self.laws_ = [RateLaw(state, -divergence([SR(component) * state for component in components]))]
        if self.source is not None:
            self.laws_.append(RateLaw(state, self.source(context)))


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

    `simulate()` runs to time 200 in frames 5 apart by default.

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

    Examples:
        >>> from skcomplex.systems.biology.ecology import ForestSizeStructureSystem
        >>> system = ForestSizeStructureSystem(positions=8, heights=12).prepare()
        >>> system.simulate(horizon=0).get_values('forest.x').shape[1]
        96
    """

    _horizon = np.arange(41) * 5.0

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
            laws=lambda s: [RateLaw(s.target.x, demography(s))],
        )
        return System(
            self.label,
            elements=[forest],
            interactions=[grow, demographics],
        )
