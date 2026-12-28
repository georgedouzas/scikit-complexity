"""
# Carleman discrete-velocity gas

In Carleman's system of a gas the particles move only to the right or to the left at the speed `c`, and collisions
turn pairs of particles moving the same way into pairs moving opposite ways, at the rate
`kappa (f_minus^2 - f_plus^2)`. A pulse of right movers on a uniform background therefore splits: part of it runs
on to the right, collisions feed a pulse that runs to the left, and both fade as collisions even out the two
densities. The space-time image shows the density of right movers, one row per saved step with the earliest at the
top: the pulse runs to the right, spreads, and fades.
"""

# %%
# The example builds `DiscreteVelocityBoltzmannSystem` on a periodic line of length 10 with 200 finite-volume cells,
# speed `c = 1`, and a slow collision rate `kappa = 0.2`, so the pulse travels far before it fades. The catalog
# registers the strong-stability-preserving Runge-Kutta stepper for this system, so it is passed explicitly. The
# observer saves every frame of 0.015 with the default blueprint, whose primary view is the space-time image of the
# right movers.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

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


class CarlemanGasElement(Element):
    """Cells of the Carleman discrete-velocity gas.

    The densities `f_plus` and `f_minus` move at the speeds `c` and `-c`.

    Collisions turn two particles of one velocity into two of the other at the rate `kappa`, so
    `df_plus/dt + c df_plus/dx = kappa (f_minus^2 - f_plus^2)` and the opposite for `f_minus`, which conserves the
    mass and relaxes to the equilibrium `f_plus = f_minus`. The speed and the collision rate belong to the interactions
    of the system.

    Args:
        label:
            The label of the gas.

        f_plus:
            The initial density of right-moving particles, one value per cell or one for all.

        f_minus:
            The initial density of left-moving particles, one value per cell or one for all.

        space:
            The lattice of the cells, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        f_plus: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        f_minus: Annotated[object, RealSet.closed_open(0, oo)] = 1.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.f_plus = f_plus
        self.f_minus = f_minus


class DiscreteVelocityBoltzmannSystem(BaseSystem):
    """The Carleman discrete-velocity Boltzmann equation on a periodic line.

    The gas starts from a pulse of right movers.

    A pulse of right-moving particles on a uniform background splits into two moving pulses while collisions relax every
    site towards equal densities, and the total mass stays constant. The system has the densities `gas.f_plus` and
    `gas.f_minus`.

    Args:
        n_cells:
            The number of cells.

        c:
            The particle speed.

        kappa:
            The collision rate.

        length:
            The length of the line.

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
        - Carleman 1957
        - Gatignol 1975
        - Bellomo et al. 2017
    """

    _topics = ('field', 'kinetic theory', 'discrete velocities', 'finite volume', 'pde')

    def __init__(
        self,
        *,
        n_cells: int = 200,
        c: float = 1.0,
        kappa: float = 1.0,
        length: float = 10.0,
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
        self.c = c
        self.kappa = kappa
        self.length = length

    @staticmethod
    def _get_collisions(s: SimpleNamespace) -> Expression:
        """Return the net rate at which collisions turn left movers into right movers.

        The rate is `kappa (f_minus^2 - f_plus^2)`.
        """
        return s.get_value('kappa') * (s.get_value('gas.f_minus') ** 2 - s.get_value('gas.f_plus') ** 2)

    def _build_system(self) -> System:
        """Return the system of a gas on a periodic line that starts from a pulse of right movers."""
        spacing = self.length / self.n_cells
        centers = (np.arange(self.n_cells) + 0.5) * spacing
        pulse = np.exp(-((centers - self.length / 2) ** 2))
        space = LatticeSpace(self.n_cells, spacing=spacing, discretization='finite-volume')
        gas = CarlemanGasElement(
            'gas',
            f_plus=0.5 + pulse,
            f_minus=np.full(self.n_cells, 0.5),
            space=space,
        )
        movers = {'c': self.c, 'kappa': self.kappa}
        return System(
            self.label,
            components=[
                gas,
                Interaction(
                    'right_movers',
                    constants=movers,
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('gas.f_plus'),
                            rate=-divergence([s.get_value('c') * s.get_value('gas.f_plus')]),
                        ),
                        DynamicLaw(target=s.get_value('gas.f_plus'), rate=self._get_collisions(s)),
                    ],
                ),
                Interaction(
                    'left_movers',
                    constants=movers,
                    laws=lambda s: [
                        DynamicLaw(
                            target=s.get_value('gas.f_minus'),
                            rate=-divergence([-s.get_value('c') * s.get_value('gas.f_minus')]),
                        ),
                        DynamicLaw(target=s.get_value('gas.f_minus'), rate=-self._get_collisions(s)),
                    ],
                ),
            ],
        )


SYSTEM = 'discrete_velocity_boltzmann'

system = DiscreteVelocityBoltzmannSystem(kappa=0.2)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
simulation = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.015)

# %%
# Conserved mass and relaxing current
# -----------------------------------
# Collisions swap particles between the two directions, so the total mass `sum(f_plus + f_minus)` should stay at its
# initial value to round-off, while the total current `c sum(f_plus - f_minus)`, which collisions do not conserve,
# should decay towards zero as the gas relaxes to the equilibrium `f_plus = f_minus`, over a longer run.

trajectory = DiscreteVelocityBoltzmannSystem().prepare().simulate(horizon=np.arange(201) * 0.05)
right, left = trajectory.get_values('gas.f_plus'), trajectory.get_values('gas.f_minus')
mass = (right + left).sum(axis=1)
current = (right - left).sum(axis=1)
fig, (conserved, relaxing) = plt.subplots(1, 2, figsize=(10, 4))
conserved.semilogy(trajectory.times[1:], np.abs(mass[1:] - mass[0]) / mass[0] + 1e-17)
conserved.set_xlabel('time t')
conserved.set_ylabel('relative change of the mass')
conserved.set_title('Mass is conserved to round-off')
relaxing.semilogy(trajectory.times, np.abs(current) / np.abs(current[0]))
relaxing.set_xlabel('time t')
relaxing.set_ylabel('current relative to its start')
relaxing.set_title('Collisions relax the current')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the Carleman gas conserves its mass and relaxes to equal
# densities of both velocities, and the speed and the collision rate are constants of both movers.

check_system(DiscreteVelocityBoltzmannSystem(kappa=0.2))
gas = DiscreteVelocityBoltzmannSystem().prepare().simulate(horizon=np.arange(51) * 0.1)
right, left = gas.get_values('gas.f_plus'), gas.get_values('gas.f_minus')
np.testing.assert_allclose((right + left).sum(axis=1), (right + left)[0].sum(), rtol=1e-6)
assert np.abs(right - left).max(axis=1)[-1] < 0.05 * np.abs(right - left).max(axis=1)[0]
params = DiscreteVelocityBoltzmannSystem(n_cells=16, c=2.0, kappa=0.5).prepare().system_.get_params()
assert (params['right_movers__c'], params['left_movers__kappa']) == (2.0, 0.5)
