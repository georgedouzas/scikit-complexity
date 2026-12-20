"""
# Heat diffusion

A hot square in the middle of an insulated plate spreads into a round, ever wider and lower bump. The total heat stays
the same, and the width of the bump grows like the square root of time, the signature of diffusion.
"""

# %%
# The plate has 64 by 64 sites, zero-flux edges, and the diffusivity `D = 1`. The default blueprint shows the
# temperature as an image, with the hot square rounding off within the first few frames.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system, expect_error
from shared.physics.fields import DiffusivityInteraction
from shared.physics.heat import HeatElement
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class HeatDiffusionSystem(BaseSystem):
    """Heat diffusing on a plate from a hot square in its middle.

    The temperature follows `du/dt = D laplacian(u)`.

    The system has the temperature `plate.u`.

    Args:
        shape:
            The number of sites along every dimension.

        D:
            The diffusion coefficient.

        spacing:
            The distance between sites.

        boundary:
            `'periodic'`, `'zero-flux'` for an insulated plate, or `'fixed'` for edges held at zero.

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
        - Fourier 1822
        - Datseris and Parlitz 2022
    """

    _topics = ('field', 'diffusion', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (64, 64),
        D: float = 1.0,
        spacing: float = 1.0,
        boundary: str = 'zero-flux',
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
        self.D = D
        self.spacing = spacing
        self.boundary = boundary

    def _build_system(self) -> System:
        """Return the system of heat diffusing on a plate from a hot square in its middle."""
        shape = tuple(self.shape)
        u = np.zeros(shape)
        middle = tuple(slice(size // 2 - max(size // 8, 1), size // 2 + max(size // 8, 1)) for size in shape)
        u[middle] = 1.0
        condition = ('fixed', 0.0) if self.boundary == 'fixed' else self.boundary
        space = LatticeSpace(shape, spacing=self.spacing, boundary={'u': condition})
        plate = HeatElement('plate', u=u.ravel(), space=space)
        conduction = DiffusivityInteraction('conduction', target='plate', state='u', coefficient=self.D)
        return System(self.label, elements=[plate], interactions=[conduction])


SYSTEM = 'heat_diffusion'

system = HeatDiffusionSystem(shape=(64, 64), D=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(51), observers=[observer])

# %%
# Conservation and spreading
# --------------------------
# With insulated edges the total heat should stay constant. Away from the edges the variance of the temperature
# profile along each axis grows as `var(t) = var(0) + 2 D t`, so the measured variance should follow that line.

fields = trajectory.get_lattice('plate.u')
times = np.asarray(trajectory.times)
coordinates = np.arange(fields.shape[1])
total = fields.sum(axis=(1, 2))
profile = fields.sum(axis=2) / total[:, None]
mean = profile @ coordinates
variance = profile @ coordinates**2 - mean**2
fig, (heat, spread) = plt.subplots(1, 2, figsize=(10, 4))
heat.plot(times, total / total[0])
heat.set_ylim(0.99, 1.01)
heat.set_xlabel('time')
heat.set_ylabel('total heat / initial total heat')
heat.set_title('The total heat is conserved')
spread.plot(times, variance, label='simulated')
spread.plot(times, variance[0] + 2 * times, '--', color='black', label='var(0) + 2 D t')
spread.set_xlabel('time')
spread.set_ylabel('variance along x')
spread.set_title('Diffusive spreading')
spread.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. Insulated and periodic plates keep their heat, finite at every
# frame, and a plate with cold edges loses it, the compiled equation reads the diffusivity as a parameter, and a
# periodic rod widens a Gaussian as the heat kernel does.

check_system(HeatDiffusionSystem(shape=(64, 64), D=1.0))
for boundary, kept in [('zero-flux', True), ('periodic', True), ('fixed', False)]:
    run = HeatDiffusionSystem(shape=(16, 16), boundary=boundary).prepare().simulate(horizon=np.array([0.0, 10.0, 20.0]))
    totals = run.get_values('plate.u').sum(axis=1)
    assert bool(np.isclose(totals[-1], totals[0], rtol=1e-6, atol=1e-12)) is kept, boundary
built = HeatDiffusionSystem(D=0.5).prepare().system_
assert built.get_params()['conduction__coefficient'] == 0.5
assert 'coefficient_conduction' in str(built.prepare().simulate(horizon=0).problem.linear[0].coefficient)
bounded = (
    HeatDiffusionSystem(shape=(32, 32)).prepare().simulate(horizon=np.arange(0.0, 51.0, 5.0)).get_values('plate.u')
)
np.testing.assert_allclose(bounded.sum(axis=1), bounded[0].sum(), rtol=1e-6)
assert np.isfinite(bounded).all()

CELLS, SPACING, COEFFICIENT, WIDTH, UNTIL = 200, 0.1, 0.5, 1.0, 2.0


def _gaussian(positions, variance):
    """Return the normal density of a variance around the middle of the rod."""
    return np.exp(-((positions - CELLS * SPACING / 2) ** 2) / (2 * variance)) / np.sqrt(2 * np.pi * variance)


positions = np.arange(CELLS) * SPACING
rod_space = LatticeSpace((CELLS,), spacing=SPACING, boundary='periodic')
rod = Element('rod', values={'u': _gaussian(positions, WIDTH**2)}, space=rod_space)
conduction = DiffusivityInteraction('heat', target='rod', state='u', coefficient=lambda s: COEFFICIENT)
values = System(elements=[rod], interactions=[conduction]).prepare().simulate(horizon=np.arange(0.0, UNTIL + 0.25, 0.5))
values = values.get_values('rod.u')
np.testing.assert_allclose(values.sum(axis=1), values[0].sum(), rtol=1e-10)
np.testing.assert_allclose(values[-1], _gaussian(positions, WIDTH**2 + 2 * COEFFICIENT * UNTIL), atol=1e-4)
with expect_error(ValidationError, 'coefficient'):
    DiffusivityInteraction('heat', target='rod', coefficient='fast').prepare()
bound = []
for label in ('rod', 'bar'):
    field = Element(label, values={'u': _gaussian(positions, WIDTH**2)}, space=rod_space)
    conduction = DiffusivityInteraction('heat', target=label, state='u', coefficient=lambda s: COEFFICIENT)
    run = System(elements=[field], interactions=[conduction]).prepare().simulate(horizon=np.array([0.0, 0.5, 1.0]))
    bound.append(run.get_values(f'{label}.u'))
np.testing.assert_allclose(bound[1], bound[0])
