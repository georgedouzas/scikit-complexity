"""
# Standing waves

A string with fixed ends, plucked into the shape of one of its modes, vibrates in place: the shape keeps its nodes,
where the string never moves, and only swells and flips with the mode frequency `ω = c m π / L`.
"""

# %%
# The string of length 2 starts in its third mode at rest, with the wave speed `c = 1`, so its period is
# `2 L / (m c) = 4 / 3` and the run covers three periods. The default blueprint shows the space-time image of the
# displacement first: the bands of the antinodes alternate in sign, and the two nodes stay still.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import laplacian
from skcomplex.core.components.spaces import BaseSpace, LatticeSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role


class WaveStringElement(Element):
    """Sites of a string, with the transverse displacement `u`.

    Args:
        label:
            The label of the string.

        u:
            The initial displacement, one value or one per site.

        space:
            The lattice of the sites, or `None` for one site.
    """

    def __init__(self, label: str, *, u: object = 0.0, space: BaseSpace | None = None) -> None:
        super().__init__(label, space=space)
        self.u = u


class WaveTensionInteraction(Interaction):
    """Tension of a string, which accelerates its displacement as the wave equation `u'' = c^2 laplacian(u)`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the string.

        c:
            The wave speed.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        c: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.c = c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the displacement of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        u = context.target.u
        self.laws_ = [RateLaw(u.diff(context.t, 2), context.c**2 * laplacian(u))]


class StandingWavesSystem(BaseSystem):
    """A string with fixed ends on `[-length / 2, length / 2]`.

    The string vibrates as a standing wave.

    The displacement follows the wave equation `u'' = c² laplacian(u)` on a lattice whose edges hold the string at
    zero. The string starts at rest in the mode `amplitude sin(harmonic pi (x + length / 2) / length)`, which oscillates
    in place with the period `2 length / (harmonic c)`, up to the discretization.
    The system has the displacement `string.u` and the velocity `string.u'`.

    Args:
        n_sites:
            The number of sites inside the string.

        length:
            The length of the string.

        c:
            The speed of the waves.

        harmonic:
            The number of half wavelengths along the string.

        amplitude:
            The initial amplitude.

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
        - Starkovich 2021
    """

    _topics = ('waves', 'field', 'pde', 'normal modes')

    def __init__(
        self,
        *,
        n_sites: int = 99,
        length: float = 2.0,
        c: float = 1.0,
        harmonic: int = 1,
        amplitude: float = 1.0,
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
        self.n_sites = n_sites
        self.length = length
        self.c = c
        self.harmonic = harmonic
        self.amplitude = amplitude

    def _build_system(self) -> System:
        """Return the system of a string with fixed ends that vibrates as a standing wave."""
        spacing = self.length / (self.n_sites + 1)
        positions = spacing * np.arange(1, self.n_sites + 1)
        shape = self.amplitude * np.sin(self.harmonic * math.pi * positions / self.length)
        space = LatticeSpace(self.n_sites, spacing=spacing, boundary='fixed', fill=0.0)
        return System(
            self.label,
            elements=[WaveStringElement('string', u=shape, space=space)],
            interactions=[WaveTensionInteraction('tension', target='string', c=self.c)],
        )


SYSTEM = 'standing_waves'

system = StandingWavesSystem(n_sites=99, length=2.0, c=1.0, harmonic=3, amplitude=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(horizon=np.arange(81) * 0.05, observers=[observer])

# %%
# Nodes and frequency
# -------------------
# The exact solution is `u(x, t) = sin(m π x / L) cos(ω t)` with `ω = c m π / L`. Snapshots of the string should all
# share the nodes at `x = L / 3` and `2 L / 3`, and the displacement at an antinode should follow `cos(ω t)`.

displacement = trajectory.get_lattice('string.u')
times = np.asarray(trajectory.times)
positions = 2.0 / 100 * np.arange(1, 100)
omega = 3 * np.pi / 2.0
fig, (shapes, antinode) = plt.subplots(1, 2, figsize=(10, 4))
for frame in range(0, 14, 2):
    shapes.plot(positions, displacement[frame], linewidth=1, label=f't = {times[frame]:.1f}')
for node in (2 / 3, 4 / 3):
    shapes.axvline(node, linestyle='--', color='grey')
shapes.set_xlabel('position along the string')
shapes.set_ylabel('displacement')
shapes.set_title('Snapshots over half a period share the nodes')
shapes.legend(fontsize=7)
middle = np.argmin(np.abs(positions - 1 / 3))
antinode.plot(times, displacement[:, middle], label='simulated antinode')
antinode.plot(
    times,
    np.sin(3 * np.pi * positions[middle] / 2.0) * np.cos(omega * times),
    '--',
    color='black',
    label='exact',
)
antinode.set_xlabel('time')
antinode.set_ylabel('displacement')
antinode.set_title('The antinode oscillates at ω = 3π / 2')
antinode.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and a standing wave on a string with fixed ends returns
# to its shape after `2 L / (n c)`, inverted at half the period.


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


check_system(StandingWavesSystem(n_sites=99, length=2.0, c=1.0, harmonic=3, amplitude=1.0))
n_sites, length, mode = 49, 2.0, 2
spacing = length / (n_sites + 1)
period = 2 * math.pi / (2 / spacing * math.sin(mode * math.pi / (2 * (n_sites + 1))))
shape = _series(
    _run(StandingWavesSystem(n_sites=n_sites, length=length, harmonic=mode), period, period / 20),
    'string.u',
)[0]
assert math.isclose(period, 2 * length / mode, rel_tol=1e-3)
assert np.allclose(shape[-1], shape[0], atol=1e-7)
assert np.allclose(shape[10], -shape[0], atol=1e-7)
