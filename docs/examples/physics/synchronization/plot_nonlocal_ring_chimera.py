"""
# Chimera on a ring

Identical phase oscillators on a ring, each coupled to its neighbours within a range, split into two coexisting
states: one stretch of the ring locks into a smooth, coherent wave while the rest keeps drifting incoherently. This
coexistence of order and disorder among identical units is a chimera state.
"""

# %%
# One hundred oscillators are coupled to their 14 nearest neighbours on each side with the phase lag
# `alpha = 1.46`. The system's blueprint shows the phase of every oscillator against its place on the ring, colored
# around the cycle of phases: the coherent stretch is a smooth curve, the incoherent one a scatter of points.

import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.physics.kuramoto import KuramotoCouplingInteraction
from shared.physics.oscillators import PhaseRotationInteraction, SitedOscillatorElement, order_parameter
from skcomplex.core.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, check_random_state


class RingSitedOscillatorElement(SitedOscillatorElement):
    """Phase oscillator with a place, drawn on the phase ring at its place."""

    _visual = ('phase_ring', {'phase': 'theta', 'position': 'x'})


class NonlocalRingChimeraSystem(BaseSystem):
    """Identical phase oscillators on a ring.

    Each oscillator is coupled to its `R` nearest neighbours on both sides.

    Oscillator `i` follows `phi_i' = omega - (1 / 2R) sum_{j = i - R}^{i + R} sin(phi_i - phi_j + alpha)`, where the sum
    includes the oscillator itself. Near `alpha = pi / 2`, coherent and incoherent domains coexist on the ring as a
    chimera state, which is a long transient on small rings. The system has the phases `ring.theta` and the places of
    the oscillators `ring.x`.

    Args:
        n_oscillators:
            The number of oscillators on the ring.

        R:
            The range of the coupling.

        alpha:
            The phase lag.

        omega:
            The natural frequency.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial phases.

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
        - Kuramoto and Battogtokh 2002
        - Datseris and Parlitz 2022
    """

    _topics = ('synchronization', 'oscillators', 'phase', 'chimera', 'nonlocal coupling')

    def __init__(
        self,
        *,
        n_oscillators: int = 100,
        R: int = 14,
        alpha: float = 1.46,
        omega: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = tuple(order_parameter('order', 'ring')),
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
        self.n_oscillators = n_oscillators
        self.R = R
        self.alpha = alpha
        self.omega = omega

    def _build_system(self) -> System:
        """Return the system of identical phase oscillators on a ring, each coupled to its `R` nearest neighbours."""
        ring = RingSitedOscillatorElement(
            'ring',
            theta=check_random_state(self.random_state).uniform(0, 2 * math.pi, self.n_oscillators),
            x=np.arange(self.n_oscillators, dtype=float).reshape(-1, 1),
            n_members=self.n_oscillators,
            space=ContinuousSpace((float(self.n_oscillators),), boundary='periodic'),
        )
        interactions = [
            PhaseRotationInteraction('rotation', target='ring', omega=self.omega),
            KuramotoCouplingInteraction(
                'coupling',
                target='ring',
                K=1 / (2 * self.R),
                alpha=self.alpha,
                include_self=True,
                neighborhood=Neighborhood('radius', {'radius': self.R + 0.5}),
            ),
        ]
        return System(self.label, elements=[ring], interactions=interactions)


SYSTEM = 'nonlocal_ring_chimera'

system = NonlocalRingChimeraSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201.0))

# %%
# Frequencies along the ring
# --------------------------
# The mean frequency of every oscillator over the last 100 time units is the signature of a chimera: the coherent
# stretch should share one frequency, a plateau near -0.69, while the incoherent oscillators drift more slowly, at
# frequencies that bend away from the plateau in an arc, down to about -0.26.

phases = np.asarray(trajectory.get_values('ring.theta'))
frequencies = (phases[-1] - phases[-101]) / 100
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.arange(phases.shape[1]), frequencies, 'o-', markersize=3)
ax.set_xlabel('oscillator')
ax.set_ylabel('mean frequency')
ax.set_title('A locked plateau and a drifting arc coexist')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a synchronized ring turns rigidly at
# `omega - (2R + 1) sin(alpha) / (2R)`, counting every neighbour once.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


def _series(trajectory, *names):
    """Return the series of several variables as arrays."""
    return [np.asarray(trajectory.get_values(name), dtype=float) for name in names]


ACCURATE = ScipyODESolver(method='DOP853', rtol=1e-10, atol=1e-12)


def _run(system, until, dt, solver=ACCURATE, schedule=None):
    """Return the run of a system to a time every `dt` with a solver, driven by functions of time when given."""
    horizon = _horizon(until, dt)
    data = (
        None
        if schedule is None
        else {name: (horizon, np.array([f(t) for t in horizon])) for name, f in schedule.items()}
    )
    return system.set_params(solver=solver).prepare().simulate(horizon, data=data)


check_system(NonlocalRingChimeraSystem())
built = NonlocalRingChimeraSystem(n_oscillators=30, R=4, omega=1.0, random_state=0).prepare().system_
built.elements[0].theta = np.zeros(30)
phases = _series(_run(built, 2, 0.5), 'ring.theta')[0]
assert np.allclose(phases[-1], phases[-1][0])
assert math.isclose(phases[-1][0], 2.0 * (1.0 - 9 * math.sin(1.46) / 8), rel_tol=1e-6)
