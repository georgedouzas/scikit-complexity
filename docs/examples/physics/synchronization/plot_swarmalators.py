"""
# Swarmalators

Swarmalators are oscillators that move: like phases attract each other, and nearby units couple their phases. Without
phase coupling they settle into a static phase wave, a still ring in which the phase winds once around the centre.
The view shows the 100 units at the end of the run, coloured by phase: the colour changes steadily around the ring,
with one jump where the phase wraps from pi to -pi.
"""

# %%
# The example builds `SwarmalatorsSystem` with 100 units, the attraction of like phases `J = 1`, and no phase
# coupling, `K = 0`. The units start at random in a square with random phases. The RK4 solver of the catalog
# integrates the run, and the default blueprint shows the positions coloured by phase.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import cos, oo, sin, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.oscillators import SitedOscillatorElement
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

SWARMALATORS_SOLVER = RungeKuttaSolver(dt=0.1)


class SwarmalatorElement(SitedOscillatorElement):
    """Phase oscillator whose place `x` is a position.

    The position moves by the rates of interactions, and the phase wraps around the circle.

    Args:
        label:
            The label of the swarmalator or the group.

        theta:
            The initial phase.

        x:
            The initial position, one row per member or shared.

        size:
            The number of swarmalators, or `None` for one.

        space:
            The continuous space of the swarmalators, or `None` for none.

        values:
            Further values by name, or `None`.
    """

    _visual = ('points', {'position': 'x', 'color_by': 'theta', 'radius': 0.03})


class SwarmalatorCouplingInteraction(Interaction):
    """Coupling of swarmalators through their separations `r` and their phase differences `dtheta`.

    Each swarmalator moves toward every other at the speed `(A + J cos(dtheta)) / N`, away from it at `B / (N |r|)`,
    and turns its phase toward the other's at the rate `K sin(dtheta) / (N |r|)`, as in O'Keeffe, Ceron, and Petersen.
    The sums run over the others within the cutoff, as fireflies that swarm or sperm cells that swim and beat together.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of swarmalators.

        cutoff:
            The distance beyond which pairs do not interact, large for the all-to-all system.

        A:
            The strength of the attraction.

        B:
            The strength of the repulsion.

        J:
            The influence of the phase similarity on the attraction.

        K:
            The phase coupling, synchronizing when positive.

        n_units:
            The number of swarmalators `N` that normalizes the coupling.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        cutoff: Annotated[float, RealSet.open(0, oo)] = 1000000.0,
        A: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        B: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        J: float = 1.0,
        K: float = 0.0,
        n_units: int = 1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.cutoff = cutoff
        self.A = A
        self.B = B
        self.J = J
        self.K = K
        self.n_units = n_units

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the moves and the phase turns of the swarmalators toward the others.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        unit, other = s.get_value(self.target), s.get_value(f'{self.target}.other')
        separation = other.x - unit.x
        r = sqrt(separation.dot_product(separation))
        difference = other.theta - unit.theta
        over = Neighborhood('radius', {'radius': self.cutoff})
        move = neighbors(
            ((s.get_value('A') + s.get_value('J') * cos(difference)) / r - s.get_value('B') / r**2)
            * separation
            / self.n_units,
            neighborhood=over,
        )
        turn = neighbors(s.get_value('K') * sin(difference) / (self.n_units * r), neighborhood=over)
        self.laws_ = [
            DynamicLaw(target=unit.x.diff(s.get_value('time')), rate=move),
            DynamicLaw(target=unit.theta.diff(s.get_value('time')), rate=turn),
        ]


class SwarmalatorsSystem(BaseSystem):
    """Swarmalators.

    The phases of identical oscillators set their attraction and their positions their coupling.

    Every swarmalator `i` moves by `(1 / N) sum_j [(x_j - x_i) / |x_j - x_i| (A + J cos(theta_j - theta_i)) - B (x_j -
    x_i) / |x_j - x_i|^2]` and turns by `(K / N) sum_j sin(theta_j - theta_i) / |x_j - x_i|`. With `J > 0` like phases
    attract. With `K = 0` and `J = 1` the swarm settles into a static phase wave, a disk whose phase winds once around
    its center, so one of the order parameters `S± = |mean(exp(i (phi ± theta)))|` of the spatial angle `phi` and the
    phase approaches 1. With `K > 0` the phases synchronize into a uniform disk, and with `K < 0` and small `J` they
    stay asynchronous. The system has the positions `units.x` and the phases `units.theta`.

    Args:
        n_units:
            The number of swarmalators `N`.

        J:
            The influence of the phase similarity on the attraction.

        K:
            The phase coupling.

        A:
            The strength of the attraction.

        B:
            The strength of the repulsion.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions in the square of side 2 and of the initial phases.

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
        - O'Keeffe, Ceron, and Petersen 2017
        - te Vrugt and Wittkowski 2024
    """

    _topics = ('swarmalators', 'synchronization', 'swarming', 'pair interaction', 'ode')

    def __init__(
        self,
        *,
        n_units: int = 100,
        J: float = 1.0,
        K: float = 0.0,
        A: float = 1.0,
        B: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SWARMALATORS_SOLVER,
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
        self.n_units = n_units
        self.J = J
        self.K = K
        self.A = A
        self.B = B

    def _build_system(self) -> System:
        """Return the system of swarmalators in the plane."""
        rng = check_random_state(self.random_state)
        units = SwarmalatorElement(
            'units',
            x=rng.uniform(-1.0, 1.0, (self.n_units, 2)),
            theta=rng.uniform(-np.pi, np.pi, self.n_units),
            n_members=self.n_units,
            space=ContinuousSpace(n_dim=2),
        )
        coupling = SwarmalatorCouplingInteraction(
            'coupling',
            target='units',
            A=self.A,
            B=self.B,
            J=self.J,
            K=self.K,
            n_units=self.n_units,
        )
        return System(self.label, components=[units, coupling])


SYSTEM = 'swarmalators'


def order_parameters(positions, phases):
    """Return the order parameters `S+` and `S-` of the spatial angle and the phase, and the phase coherence."""
    centred = positions - positions.mean(axis=0)
    angles = np.arctan2(centred[:, 1], centred[:, 0])
    plus, minus = (abs(np.exp(1j * (angles + sign * phases)).mean()) for sign in (1, -1))
    return plus, minus, abs(np.exp(1j * phases).mean())


system = SwarmalatorsSystem(J=1.0, K=0.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# Order parameters of the static states
# -------------------------------------
# The order parameters `S± = |mean(exp(i (phi ± theta)))|` of the spatial angle `phi` and the phase `theta` measure
# how the phase follows the position (O'Keeffe, Ceron, and Petersen 2017). In the run above, one of them should grow to
# 1, the static phase wave. Across the phase coupling `K`, the phase coherence should reach 1 for `K > 0`, the
# synchronized disk, while `S±` and the coherence should all stay small for negative `K`, the asynchronous disk.

positions = np.asarray(trajectory.get_values('units.x'))
phases = np.asarray(trajectory.get_values('units.theta'))
history = np.array([order_parameters(position, phase) for position, phase in zip(positions, phases, strict=True)])
couplings = [-1.0, -0.5, -0.1, 0.0, 0.5, 1.0]
final = []
for K in couplings:
    run = SwarmalatorsSystem(n_units=60, J=1.0, K=K).prepare().simulate(horizon=np.arange(61.0))
    final.append(
        order_parameters(
            np.asarray(run.get_values('units.x'))[-1],
            np.asarray(run.get_values('units.theta'))[-1],
        ),
    )
final = np.array(final)

fig, (growth, states) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(trajectory.times, history[:, 0], label='S+')
growth.plot(trajectory.times, history[:, 1], label='S-')
growth.set_xlabel('time')
growth.set_ylabel('order parameter')
growth.set_title('A static phase wave forms at K = 0')
growth.legend()
states.plot(couplings, final.max(axis=1, where=[True, True, False], initial=0.0), 'o-', label='max(S+, S-)')
states.plot(couplings, final[:, 2], 's--', label='phase coherence |mean(exp(i theta))|')
states.set_xlabel('phase coupling K')
states.set_ylabel('order parameter at the end')
states.set_title('Asynchronous, phase wave, and synchronized disks')
states.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the swarmalators form the static phase wave at
# `K = 0`, the synchronized disk at `K > 0`, and the asynchronous disk at `K < 0`.


def _swarm_order(J, K):
    """Return the order parameters `S+`, `S-`, and the phase coherence of swarmalators at the end of a run."""
    run = SwarmalatorsSystem(n_units=60, J=J, K=K, random_state=0).prepare().simulate(horizon=60)
    positions = np.asarray(run.get_values('units.x'))[-1]
    phases = np.asarray(run.get_values('units.theta'))[-1]
    centred = positions - positions.mean(axis=0)
    angles = np.arctan2(centred[:, 1], centred[:, 0])
    return [abs(np.exp(1j * (angles + sign * phases)).mean()) for sign in (1, -1)] + [abs(np.exp(1j * phases).mean())]


check_system(SwarmalatorsSystem(random_state=0))
wave, sync, chaos = _swarm_order(1.0, 0.0), _swarm_order(1.0, 1.0), _swarm_order(0.1, -1.0)
assert max(wave[:2]) > 0.9
assert sync[2] > 0.99
assert max(chaos) < 0.2
