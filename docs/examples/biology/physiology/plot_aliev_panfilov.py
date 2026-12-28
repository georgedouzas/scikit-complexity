"""
# Aliev-Panfilov

A broken wave of excitation in cardiac tissue curls around its free end into a rotating spiral. The spiral keeps
re-exciting the tissue it has left once it has recovered, a re-entrant arrhythmia that drives the heart far
faster than its pacemaker, a tachycardia.
"""

# %%
# The example builds `AlievPanfilovSystem` on a lattice of 100 by 100 sites, with the upper half excited and its left
# half refractory, and integrates it with Runge-Kutta steps of 0.05. The observer saves every frame with the default
# blueprint, whose primary view is the image of the potential.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet
from scipy.signal import find_peaks

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Array, Observable, Role

ALIEV_PANFILOV_SOLVER = RungeKuttaSolver(dt=0.05)


class AlievPanfilovElement(Element):
    """Cardiac tissue of Aliev and Panfilov, with its potential and recovery.

    Args:
        label:
            The label of the tissue.

        u:
            The initial potential.

        v:
            The initial recovery.

        space:
            The space whose sites hold one member each, or `None` for one member.
    """

    def __init__(
        self,
        label: str,
        *,
        u: float | Array = 0.0,
        v: float | Array = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.u = u
        self.v = v


class AlievPanfilovInteraction(Interaction):
    """Excitation and recovery of cardiac tissue of Aliev and Panfilov, an excitable medium.

    The potential follows `u' = -k u (u - a) (u - 1) - u v` and the recovery `v' = (epsilon0 + mu1 v / (u + mu2))
    (-v - k u (u - a - 1))`, and a diffusion of the potential couples the cells of the tissue. The recovery rate
    depends on the state, so the action potential lasts longer than in the FitzHugh-Nagumo medium and its duration
    adapts to the pacing rate.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the tissue, whose values are `u`, `v`, `k`, `a`, `epsilon0`, `mu1`, and `mu2`.

        k:
            The strength of the excitation.

        a:
            The excitation threshold.

        epsilon0:
            The recovery rate far from the excited state.

        mu1:
            The growth of the recovery rate with the recovery.

        mu2:
            The offset of the recovery rate.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float | Array, RealSet.open(0, oo)] = 8.0,
        a: Annotated[float | Array, RealSet.open(0, oo)] = 0.15,
        epsilon0: Annotated[float | Array, RealSet.open(0, oo)] = 0.002,
        mu1: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.2,
        mu2: Annotated[float | Array, RealSet.open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.a = a
        self.epsilon0 = epsilon0
        self.mu1 = mu1
        self.mu2 = mu2

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the excited potential and its state-dependent recovery.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context.get_value(self.target)
        recovery_rate = context.get_value('epsilon0') + context.get_value('mu1') * s.v / (
            s.u + context.get_value('mu2')
        )
        self.laws_ = [
            DynamicLaw(
                target=s.u,
                rate=-context.get_value('k') * s.u * (s.u - context.get_value('a')) * (s.u - 1) - s.u * s.v,
            ),
            DynamicLaw(
                target=s.v,
                rate=recovery_rate * (-s.v - context.get_value('k') * s.u * (s.u - context.get_value('a') - 1)),
            ),
        ]


class AlievPanfilovSystem(BaseSystem):
    """The Aliev-Panfilov system of cardiac tissue, started from a broken wave.

    The broken wave curls into a spiral.

    A spiral wave in heart muscle is a re-entrant arrhythmia, a tachycardia, and its breakup into many waves systems
    fibrillation. The upper half of the tissue starts excited and its left half refractory, so the free end of the wave
    rotates. The system has the potential `tissue.u` and the recovery `tissue.v`.

    Args:
        shape:
            The number of rows and columns of the lattice with zero-flux edges.

        D:
            The diffusion of the potential.

        k:
            The strength of the excitation.

        a:
            The excitation threshold.

        epsilon0:
            The recovery rate far from the excited state.

        mu1:
            The growth of the recovery rate with the recovery.

        mu2:
            The offset of the recovery rate.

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
        - Aliev and Panfilov 1996
        - Datseris and Parlitz 2022
    """

    _topics = ('field', 'excitable media', 'spirals', 'cardiac', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] = (100, 100),
        D: float = 1.0,
        k: float = 8.0,
        a: float = 0.15,
        epsilon0: float = 0.002,
        mu1: float = 0.2,
        mu2: float = 0.3,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ALIEV_PANFILOV_SOLVER,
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
        self.k = k
        self.a = a
        self.epsilon0 = epsilon0
        self.mu1 = mu1
        self.mu2 = mu2

    def _build_system(self) -> System:
        """Return the system of the Aliev-Panfilov system of cardiac tissue."""
        rows, columns = self.shape
        u, v = np.zeros(self.shape), np.zeros(self.shape)
        u[: rows // 2, :] = 1.0
        v[:, : columns // 2] = 2.0
        space = LatticeSpace((rows, columns), boundary='reflecting')
        tissue = AlievPanfilovElement(
            'tissue',
            u=u,
            v=v,
            space=space,
        )
        diffusion = Interaction(
            'diffusion',
            laws=lambda s: [
                DynamicLaw(target=s.get_value('tissue.u'), rate=self.D * laplacian(s.get_value('tissue.u'))),
            ],
        )
        kinetics = AlievPanfilovInteraction(
            'kinetics',
            target='tissue',
            k=self.k,
            a=self.a,
            epsilon0=self.epsilon0,
            mu1=self.mu1,
            mu2=self.mu2,
        )
        return System(
            self.label,
            components=[tissue, kinetics, diffusion],
        )


SYSTEM = 'aliev_panfilov'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    AlievPanfilovSystem(shape=(100, 100), solver=RungeKuttaSolver(dt=0.05))
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(151) * 2)
)

# %%
# A periodic rotation
# -------------------
# A rotating spiral excites every site once per turn, so the potential at a fixed probe should spike periodically with
# the rotation period of the spiral, and the last snapshot should show the spiral arm.

potential = trajectory.get_lattice('tissue.u')
probe = potential[:, 75, 75]
peaks, _ = find_peaks(probe, height=0.5)
fig, (snapshot, series) = plt.subplots(1, 2, figsize=(11, 4.5))
image = snapshot.imshow(potential[-1], cmap='inferno', origin='lower')
snapshot.plot(75, 75, 'o', color='cyan', label='probe')
snapshot.set_title(f'Potential at t = {trajectory.times[-1]:.0f}')
snapshot.set_xlabel('column')
snapshot.set_ylabel('row')
snapshot.legend()
fig.colorbar(image, ax=snapshot, label='potential u')
series.plot(trajectory.times, probe)
series.plot(trajectory.times[peaks], probe[peaks], 'o', color='black')
series.set_xlabel('time')
series.set_ylabel('potential at the probe')
series.set_title(f'Rotation period {np.diff(trajectory.times[peaks]).mean():.0f}')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, and the broken wave keeps the tissue active as a re-entrant
# spiral.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(AlievPanfilovSystem(shape=(100, 100), solver=RungeKuttaSolver(dt=0.05)))

run = (
    AlievPanfilovSystem(shape=(50, 50))
    .prepare()
    .system_.set_params(solver=RungeKuttaSolver(dt=0.05))
    .prepare()
    .simulate(horizon=_frames(400, 50))
)
assert np.all((run.get_values('tissue.u') > 0.5).mean(axis=1)[1:] > 0.05)
