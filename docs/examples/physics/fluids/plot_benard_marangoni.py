"""
# Bénard-Marangoni convection

A shallow liquid layer heated from below with an open surface breaks into a mosaic of hexagonal cells. The surface
tension falls with temperature, so the hot fluid that rises in the middle of a cell is pulled outwards along the
surface, which favours hexagons over the rolls of a layer with a fixed lid. The image shows the vertical velocity of
the layer at the end of the run: bright cells of rising fluid packed in a hexagonal mosaic, ringed by sinking fluid.
"""

# %%
# The example builds `BenardMarangoniSystem` on a periodic square of side `16π`, eight cell wavelengths, at the
# distance `r = 0.1` above onset and with the quadratic term `g = 1` of the thermocapillary surface. The field starts
# from noise of amplitude 0.01. The catalog defaults integrate it with exponential time differencing, and the default
# blueprint shows the field as an image.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression
from scipy.stats import skew

from shared.checks import check_system
from shared.general.gradients import GradientInteraction
from skcomplex.core.analysis import domains, spectrum
from skcomplex.core.components.elements import Element
from skcomplex.core.components.laws.utils import laplacian
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SplitSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

BENARD_MARANGONI_SOLVER = SplitSolver(method='etdrk4', dt=0.5)


class MarangoniLayerElement(Element):
    """Sites of a convecting layer with a free surface, with the order parameter `u`.

    Args:
        label:
            The label of the layer.

        u:
            The initial order parameter, one value per site or one for all.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


class ThermocapillaryInteraction(GradientInteraction):
    """Relaxation of the order parameter of a convecting layer whose free surface breaks the up-down symmetry.

    The order parameter `u` of the target follows `u_t = r u - (1 + laplacian)^2 u + g u^2 - u^3`, the gradient flow
    of the density `-(r - 1) u^2 / 2 - g u^3 / 3 + u^4 / 4 + u laplacian(u) + laplacian(u)^2 / 2`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the layer.

        r:
            The distance from the onset of convection.

        g:
            The strength of the quadratic term that the free surface adds.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        r: float = 0.1,
        g: float = 1.0,
    ) -> None:
        super().__init__(label, target=target, states='u', variational=True)
        self.r = r
        self.g = g

    def _get_potential(self, namespace: SimpleNamespace) -> Expression:
        """Return the density of the Swift-Hohenberg functional with the quadratic term of the free surface.

        Args:
            namespace:
                The namespace of the symbols the density can use.

        Returns:
            density:
                The density of the functional.
        """
        u = namespace.target.u
        potential = -(namespace.r - 1) * u**2 / 2 - namespace.g * u**3 / 3 + u**4 / 4
        density: Expression = potential + u * laplacian(u) + laplacian(u) ** 2 / 2
        return density


class BenardMarangoniSystem(BaseSystem):
    """The order-parameter equation of Bénard-Marangoni convection.

    The convection forms hexagonal cells.

    The field `u` is the vertical velocity at mid-depth of a heated layer whose open surface has a surface tension that
    falls with temperature. It follows `u_t = r u - (1 + laplacian)^2 u + g u^2 - u^3`, the Swift-Hohenberg equation of
    convection with the quadratic term that the thermocapillary surface adds by breaking the symmetry between rising and
    sinking fluid. With `g > 0` and small `r > 0`, the cells are hexagons of rising fluid with a wavenumber near 1, and
    with `g = 0`, the layer of a fixed surface, they are rolls. The system has the field `layer.u`.

    Args:
        shape:
            The number of sites along every axis of the periodic lattice.

        length:
            The side of the domain.

        r:
            The distance above onset.

        g:
            The strength of the quadratic term of the thermocapillary surface.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the small random initial field.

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
            The solver of the problem: `'auto'` for exponential steps of 0.5, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Satz 2022
        - Bestehorn 1993
        - Cross and Hohenberg 1993
    """

    _topics = ('field', 'convection', 'hexagons', 'surface tension', 'spectral', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        length: float = 16 * math.pi,
        r: float = 0.1,
        g: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BENARD_MARANGONI_SOLVER,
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
        self.length = length
        self.r = r
        self.g = g

    def _build_system(self) -> System:
        """Return the system of a convecting layer with a thermocapillary surface, from a small random field."""
        shape = tuple(self.shape)
        rng = check_random_state(self.random_state)
        u = 0.01 * rng.uniform(-1.0, 1.0, shape)
        space = LatticeSpace(shape, spacing=self.length / shape[0], discretization='spectral')
        return System(
            self.label,
            elements=[MarangoniLayerElement('layer', u=u.ravel(), space=space)],
            interactions=[ThermocapillaryInteraction('relaxation', target='layer', r=self.r, g=self.g)],
        )


SYSTEM = 'benard_marangoni'
LENGTH = 16 * np.pi

system = BenardMarangoniSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(61) * 5, observers=[observer])

# %%
# Hexagons against rolls
# ----------------------
# Both patterns select the wavenumber `k = 1` of the fastest growing mode, so the structure factors should peak at the
# same place. They differ in symmetry: hexagons hold three wave vectors 60 degrees apart, so their orientation order
# `|<exp(2 i theta)>|` should be near 0, while rolls hold one direction per patch and an order well above it. The
# quadratic term also makes the rising cells stronger than the sinking rims, so the values of the hexagons should be
# skewed, while the rolls of the same layer with `g = 0` are symmetric.

hexagons = trajectory.get_lattice('layer.u')[-1]
rolls_run = BenardMarangoniSystem(g=0.0, random_state=0).prepare().simulate(horizon=np.arange(61) * 5)
rolls = rolls_run.get_lattice('layer.u')[-1]
spacing = LENGTH / hexagons.shape[0]

fig, (spectrum_axes, histogram) = plt.subplots(1, 2, figsize=(10, 4))
for field, label in [(hexagons, 'hexagons, g = 1'), (rolls, 'rolls, g = 0')]:
    factor = spectrum(field, kind='structure-factor', kind_params={'spacing': spacing})
    order = domains(field, kind='wavelength', kind_params={'spacing': spacing}).orientation[0]
    spectrum_axes.plot(factor.wavenumbers, factor.power, 'o-', markersize=3, label=f'{label}, orientation {order:.2f}')
    histogram.hist(
        field.ravel(),
        bins=60,
        histtype='step',
        density=True,
        label=f'{label}, skewness {skew(field.ravel()):.2f}',
    )
spectrum_axes.axvline(1.0, linestyle='--', color='black', label='k = 1')
spectrum_axes.set_xlim(0, 3)
spectrum_axes.set_xlabel('wavenumber k')
spectrum_axes.set_ylabel('structure factor S(k)')
spectrum_axes.set_title('Both patterns select k = 1')
spectrum_axes.legend(fontsize=8)
histogram.set_xlabel('vertical velocity u')
histogram.set_ylabel('density')
histogram.set_title('Hexagons rise in strong, skewed cells')
histogram.legend(fontsize=8)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the thermocapillary term turns isotropic, skewed
# hexagons out of what are rolls without it.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(BenardMarangoniSystem(random_state=0))
patterns = {}
for g in (1.0, 0.0):
    layer = BenardMarangoniSystem(shape=(32, 32), length=8 * np.pi, g=g, random_state=0)
    field = layer.prepare().simulate(horizon=_horizon(200, 10)).get_lattice('layer.u')
    pattern = domains(field[-1], kind='wavelength', kind_params={'spacing': np.pi / 4})
    patterns[g] = (pattern, skew(field[-1].ravel()))
(hexagons, hexagons_skew), (rolls, rolls_skew) = patterns[1.0], patterns[0.0]
assert math.isclose(2 * np.pi / hexagons.wavelength[0], 1.0, rel_tol=1e-6)
assert math.isclose(2 * np.pi / rolls.wavelength[0], 1.0, rel_tol=1e-6)
assert hexagons.orientation[0] < 0.2
assert rolls.orientation[0] > 0.9
assert hexagons_skew > 0.5
assert abs(rolls_skew) < 0.05
