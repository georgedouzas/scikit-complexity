"""
# Shallow-water dam break

Still water stands twice as deep on the left of a dam as on the right. When the dam is removed, a rarefaction wave
runs upstream into the deep water, lowering it smoothly, while a bore, a moving step in the water surface, runs
downstream into the shallow water, with a plateau of intermediate depth between them. The space-time image shows the
depth along the channel, one row per saved step with the earliest at the top, with the fan of the rarefaction opening
to the left and the bore moving to the right.
"""

# %%
# The example builds `ShallowWaterSystem` with 400 finite-volume cells in a channel of length 10, depths 2 and 1,
# and `g = 9.81`. The catalog registers the strong-stability-preserving Runge-Kutta stepper for this system, which keeps
# the bore free of oscillations, so it is passed explicitly. The observer saves every frame of 0.005 with the default
# blueprint, whose primary view is the space-time image of the depth.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import divergence
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable

FINITE_VOLUME_SOLVER = RungeKuttaSolver(method='ssprk', dt=0.01)


class ShallowWaterElement(Element):
    """Cells of a channel of shallow water.

    Every cell has the depth `h` and the discharge `q` per unit width.

    The mass `h` and the momentum `q` are conserved by two conservation laws, with the fluxes `q` and
    `q^2 / h + g h^2 / 2` at the gravitational acceleration `g` of the momentum interaction of the system, which form
    one hyperbolic system.

    Args:
        label:
            The label of the channel.

        h:
            The initial depth, one value per cell or one for all.

        q:
            The initial discharge, one value per cell or one for all.

        space:
            The lattice of the cells, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        h: object = 1.0,
        q: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.h = h
        self.q = q


class ShallowWaterSystem(BaseSystem):
    """The shallow-water dam break.

    Still water at two depths was separated at the middle by a removed dam.

    A shock runs downstream and a rarefaction upstream, with the depth and the discharge conserved by finite volumes and
    open edges. The system has the depth `channel.h` and the discharge `channel.q`.

    Args:
        n_cells:
            The number of cells.

        length:
            The length of the channel.

        upstream:
            The depth upstream of the dam.

        downstream:
            The depth downstream of the dam.

        g:
            The gravitational acceleration.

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
            The solver of the problem: `'auto'` for strong stability preserving Runge-Kutta steps, the name of a solver,
            or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Stoker 1957
        - LeVeque 2002
    """

    _topics = ('field', 'waves', 'shocks', 'conservation law', 'finite volume', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 400,
        length: float = 10.0,
        upstream: float = 2.0,
        downstream: float = 1.0,
        g: float = 9.81,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = FINITE_VOLUME_SOLVER,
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
        self.length = length
        self.upstream = upstream
        self.downstream = downstream
        self.g = g

    def _build_system(self) -> System:
        """Return the system of still water at two depths released at the middle."""
        depth = np.where(np.arange(self.n_cells) < self.n_cells // 2, self.upstream, self.downstream).astype(float)
        space = LatticeSpace(
            self.n_cells,
            spacing=self.length / self.n_cells,
            boundary={'h': 'zero-flux', 'q': 'zero-flux'},
            discretization='finite-volume',
        )
        channel = ShallowWaterElement('channel', h=depth, q=np.zeros(self.n_cells), space=space)
        mass = Interaction(
            'mass',
            roles={'target': 'channel'},
            laws=lambda s: [DynamicLaw(target=s.get_value('channel.h'), rate=-divergence([s.get_value('channel.q')]))],
        )
        momentum = Interaction(
            'momentum',
            roles={'target': 'channel'},
            constants={'g': self.g},
            laws=lambda s: [
                DynamicLaw(
                    target=s.get_value('channel.q'),
                    rate=-divergence(
                        [
                            s.get_value('channel.q') ** 2 / s.get_value('channel.h')
                            + s.get_value('g') * s.get_value('channel.h') ** 2 / 2,
                        ],
                    ),
                ),
            ],
        )
        return System(
            self.label,
            components=[channel, mass, momentum],
        )


SYSTEM = 'shallow_water'

system = ShallowWaterSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(121) * 0.005)

# %%
# Stoker's exact solution
# -----------------------
# The plateau depth `h_m` makes the velocity behind the rarefaction, `2 (sqrt(g h_u) - sqrt(g h_m))`, equal to the
# velocity behind the bore, `(h_m - h_d) sqrt(g (h_m + h_d) / (2 h_m h_d))`. Inside the fan the depth is
# `(2 sqrt(g h_u) - x / t)^2 / (9 g)`, and the bore moves at `h_m u_m / (h_m - h_d)`. The simulated depth at the end
# of the run should follow this solution, with the bore smeared over a few cells.

g, upstream, downstream, length = 9.81, 2.0, 1.0, 10.0


def bore_mismatch(middle):
    """Return the difference of the velocities behind the rarefaction and behind the bore for a plateau depth."""
    behind = 2 * (np.sqrt(g * upstream) - np.sqrt(g * middle))
    return behind - (middle - downstream) * np.sqrt(g * (middle + downstream) / (2 * middle * downstream))


middle = brentq(bore_mismatch, downstream, upstream)
velocity = 2 * (np.sqrt(g * upstream) - np.sqrt(g * middle))
bore = middle * velocity / (middle - downstream)
time = trajectory.times[-1]
depth = trajectory.get_values('channel.h')[-1]
x = (np.arange(depth.size) + 0.5) * length / depth.size - length / 2
speed = x / time
exact = np.where(speed < -np.sqrt(g * upstream), upstream, (2 * np.sqrt(g * upstream) - speed) ** 2 / (9 * g))
exact = np.where(speed > velocity - np.sqrt(g * middle), middle, exact)
exact = np.where(speed > bore, downstream, exact)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(x, depth, label=f'simulation, t = {time:.2f}')
ax.plot(x, exact, '--', color='black', label=f'Stoker, plateau h_m = {middle:.3f}')
ax.set_xlabel('distance from the dam x')
ax.set_ylabel('depth h')
ax.set_title('Rarefaction, plateau, and bore of the dam break')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and gravity is a constant of the momentum, so water
# without it stays still.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(ShallowWaterSystem())
built = ShallowWaterSystem(n_cells=20, g=9.81).prepare().system_
assert built.get_params()['momentum__g'] == 9.81
still = built.set_params(momentum__g=0.0).prepare().simulate(horizon=_horizon(0.1, 0.05)).get_values('channel.h')
np.testing.assert_allclose(still[-1], still[0])
