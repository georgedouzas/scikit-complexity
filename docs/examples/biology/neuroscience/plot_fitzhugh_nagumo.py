"""
# FitzHugh-Nagumo neuron and medium

Under a constant current the FitzHugh-Nagumo neuron fires periodically: the fast potential jumps up, the slow recovery
catches up and pulls it down, and the cycle repeats as relaxation oscillations. In an excitable medium of such cells a
broken wave cannot close: its free end curls round into a spiral that rotates steadily, sending out wave after wave,
the pattern of re-entrant waves in heart tissue.
"""

# %%
# The example first builds `FitzhughNagumoSystem` as one neuron with the current `I = 0.5`, inside the range of
# periodic firing.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet
from scipy.signal import find_peaks

from shared.checks import check_system, expect_error
from shared.general.dynamics import EquationInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import (
    laplacian,
)
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

LATTICE_RANK = 2


class FitzHughNagumoInteraction(Interaction):
    """FitzHugh-Nagumo kinetics of a fast variable `v` and a slow recovery `w`.

    The fast variable and the recovery are states of a target.

    The fast variable follows `v' = v - v³/3 - w + I` and the recovery `w' = epsilon (v + a - b w)`. On a field the
    kinetics act on every cell, and a diffusion of the fast variable makes the medium excitable.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element or field whose states follow the kinetics.

        fast:
            The name of the fast state, such as a membrane potential.

        slow:
            The name of the slow recovery state.

        a:
            The offset of the recovery.

        b:
            The damping of the recovery.

        epsilon:
            The time scale of the recovery.

        I:
            The applied current.

    Raises:
        ValidationError:
            A state name is not a name, or the fast and the slow state are the same.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        fast: str = 'v',
        slow: str = 'w',
        a: float = 0.7,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 0.08,
        I: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.fast = fast
        self.slow = slow
        self.a = a
        self.b = b
        self.epsilon = epsilon
        self.I = I

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                A state name is not a name, or the fast and the slow state are the same.
        """
        super()._check()
        names = (self.fast, self.slow)
        if not all(isinstance(name, str) and name.isidentifier() for name in names) or self.fast == self.slow:
            error_msg = f'{self.label!r} reads the states {names!r}. Give two different names of states.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the cubic fast kinetics and the slow linear recovery.

        Args:
            context:
                The namespace of the target.
        """
        super()._prepare(context)
        v, w, t = (
            getattr(context.get_value(self.target), self.fast),
            getattr(context.get_value(self.target), self.slow),
            context.get_value('time'),
        )
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=v.diff(t), rate=v - v**3 / 3 - w + context.get_value('I')),
            DynamicLaw(
                target=w.diff(t),
                rate=context.get_value('epsilon') * (v + context.get_value('a') - context.get_value('b') * w),
            ),
        ]


class FitzHughNagumoNeuronElement(Element):
    """FitzHugh-Nagumo neuron, with a fast potential `v` and a slow recovery `w`.

    The neuron has no laws of its own. FitzHugh-Nagumo kinetics change it.

    Args:
        label:
            The label of the neuron.

        v:
            The initial potential.

        w:
            The initial recovery.
    """

    def __init__(
        self,
        label: str,
        *,
        v: float = -1.2,
        w: float = -0.6,
    ) -> None:
        super().__init__(label)
        self.v = v
        self.w = w


class FitzhughNagumoSystem(BaseSystem):
    """The FitzHugh-Nagumo neuron, alone or as the sites of an excitable medium.

    It is the two-variable reduction of Hodgkin and Huxley's excitable membrane.

    Without current the neuron rests on a stable fixed point and answers a large enough kick with one spike. A current
    `I` between about 0.33 and 1.42 destabilizes the rest and the neuron fires periodically. Alone, the system has the
    potential `neuron.v` and the recovery `neuron.w`.

    Given a `shape`, every site of a lattice with zero-flux edges holds a neuron and the potential diffuses, as in
    cardiac tissue. The upper half starts excited and the left half refractory, so the free end of the broken wave
    rotates into a spiral. The system then has the potential `medium.v` and the recovery `medium.w`, and a lattice of
    100 by 100 sites runs fast with `solver=RungeKuttaSolver(dt=0.05)`.

    Args:
        shape:
            The number of rows and columns of the lattice of the medium, or `None` for one neuron.

        v:
            The initial potential, or the potential at rest outside the excited half of the medium.

        w:
            The initial recovery, or the recovery at rest outside the refractory half of the medium.

        a:
            The offset of the recovery.

        b:
            The damping of the recovery.

        epsilon:
            The time scale of the recovery.

        I:
            The applied current.

        D:
            The diffusion of the potential in the medium.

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
        - FitzHugh 1961
        - Nagumo, Arimoto, and Yoshizawa 1962
        - Trzaska 2023
        - Datseris and Parlitz 2022
        - Gros 2015
    """

    _topics = ('neuron', 'excitability', 'relaxation oscillations', 'field', 'excitable media', 'spirals', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] | None = None,
        v: float = -1.2,
        w: float = -0.6,
        a: float = 0.7,
        b: float = 0.8,
        epsilon: float = 0.08,
        I: float = 0.5,
        D: float = 1.0,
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
        self.v = v
        self.w = w
        self.a = a
        self.b = b
        self.epsilon = epsilon
        self.I = I
        self.D = D

    def _check(self) -> None:
        """Raise an error for a lattice that is not two positive sizes or a negative diffusion.

        Raises:
            ValidationError:
                The shape is not two positive integers, or the diffusion is negative.
        """
        super()._check()
        if self.shape is not None and (
            len(self.shape) != LATTICE_RANK or not all(isinstance(size, int) and size > 0 for size in self.shape)
        ):
            error_msg = (
                f'The shape of FitzhughNagumoSystem {self.label!r} is {self.shape!r}. Give two positive integers or '
                '`None` for one neuron.'
            )
            raise ValidationError(error_msg)
        if self.D < 0:
            error_msg = (
                f'The diffusion D of FitzhughNagumoSystem {self.label!r} is {self.D!r}. Give a nonnegative number.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_diffusion(namespace: SimpleNamespace) -> Expression:
        """Return the diffusion `D laplacian(v)` of the potential of the medium, with `D` of the interaction."""
        return namespace.get_value('D') * laplacian(namespace.get_value('medium.v'))

    def _build_system(self) -> System:
        """Return the system of the FitzHugh-Nagumo neuron or medium."""
        target = 'neuron' if self.shape is None else 'medium'
        kinetics = FitzHughNagumoInteraction(
            'kinetics',
            target=target,
            a=self.a,
            b=self.b,
            epsilon=self.epsilon,
            I=self.I,
        )
        if self.shape is None:
            return System(
                self.label,
                components=[FitzHughNagumoNeuronElement('neuron', v=self.v, w=self.w), kinetics],
            )
        rows, columns = self.shape
        space = LatticeSpace((rows, columns), boundary='reflecting')
        v, w = np.full((rows, columns), float(self.v)), np.full((rows, columns), float(self.w))
        v[: rows // 2, :] = 1.5
        w[:, : columns // 2] = 1.0
        diffusion = EquationInteraction(
            'v_diffusion',
            target='medium',
            equations={'v': self._get_diffusion},
            constants={'D': self.D},
        )
        return System(
            self.label,
            components=[Element('medium', states={'v': v, 'w': w}, space=space), kinetics, diffusion],
            space=space,
        )


SYSTEM = 'fitzhugh_nagumo'

neuron = FitzhughNagumoSystem(I=0.5).prepare().simulate(horizon=np.arange(501) * 0.2)

# %%
# Limit cycle and nullclines
# --------------------------
# The potential stops changing on the cubic `w = v - v³/3 + I` and the recovery on the line `w = (v + a) / b`. The
# fixed point where they cross lies on the middle branch of the cubic and is unstable, so the trajectory should
# settle on a cycle that hugs the outer branches of the cubic.

v, w = neuron.get_values('neuron.v'), neuron.get_values('neuron.w')
a, b, current = 0.7, 0.8, 0.5
grid = np.linspace(-2.5, 2.5, 200)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(grid, grid - grid**3 / 3 + current, '--', color='tab:blue', label="v' = 0")
ax.plot(grid, (grid + a) / b, '--', color='tab:orange', label="w' = 0")
ax.plot(v, w, color='black', label='trajectory')
ax.set_ylim(-1, 2.5)
ax.set_xlabel('potential v')
ax.set_ylabel('recovery w')
ax.set_title('Relaxation oscillations around an unstable fixed point')
ax.legend()
plt.show()

# %%
# The example then gives the system a lattice of 100 by 100 sites, without current and with a slower recovery, with
# the upper half excited and its left half refractory, and integrates it with Runge-Kutta steps of 0.05. The observer
# saves every frame with the default blueprint, whose primary view is the image of the potential.

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
medium = (
    FitzhughNagumoSystem(
        shape=(100, 100),
        w=-0.62,
        epsilon=0.02,
        I=0.0,
        solver=RungeKuttaSolver(dt=0.05),
    )
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(151) * 2.0)
)

# %%
# A periodic rotation
# -------------------
# A rotating spiral excites every site once per turn, so the potential at a fixed probe should spike periodically with
# the rotation period of the spiral, and the last snapshot should show the spiral arm.

potential = medium.get_lattice('medium.v')
probe = potential[:, 75, 75]
peaks, _ = find_peaks(probe, height=0.5)
fig, (snapshot, series) = plt.subplots(1, 2, figsize=(11, 4.5))
image = snapshot.imshow(potential[-1], cmap='inferno', origin='lower')
snapshot.plot(75, 75, 'o', color='cyan', label='probe')
snapshot.set_title(f'Potential at t = {medium.times[-1]:.0f}')
snapshot.set_xlabel('column')
snapshot.set_ylabel('row')
snapshot.legend()
fig.colorbar(image, ax=snapshot, label='potential v')
series.plot(medium.times, probe)
series.plot(medium.times[peaks], probe[peaks], 'o', color='black')
series.set_xlabel('time')
series.set_ylabel('potential at the probe')
series.set_title(f'Rotation period {np.diff(medium.times[peaks]).mean():.0f}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the neuron oscillates with current and rests without, the broken
# wave of the medium becomes a spiral, and the interaction alone fires under current.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


class _MembraneElement(Element):
    """Membrane with a potential `u` and a recovery `r`."""

    def __init__(self, label, *, u=-1.2, r=-0.6):
        super().__init__(label)
        self.u = u
        self.r = r


def _run_membrane(current):
    """Return the potential of a membrane under a current."""
    kinetics = FitzHughNagumoInteraction('kinetics', target='membrane', fast='u', slow='r', I=current)
    system = System(components=[_MembraneElement('membrane'), kinetics])
    run = system.prepare().simulate(horizon=_frames(200, 0.1))
    return run.get_values('membrane.u')[run.times > 100.0]


medium_system = FitzhughNagumoSystem(shape=(100, 100), w=-0.62, epsilon=0.02, I=0.0, solver=RungeKuttaSolver(dt=0.05))
check_system(FitzhughNagumoSystem(I=0.5))
check_system(medium_system)

amplitudes = []
for current in (0.0, 0.5):
    run = FitzhughNagumoSystem(I=current).prepare().simulate(horizon=_frames(200, 0.5))
    amplitudes.append(np.ptp(run.get_values('neuron.v')[run.times > 100]))
assert amplitudes[0] < 0.01
assert amplitudes[1] > 3

potential = medium_system.prepare().simulate(horizon=_frames(400, 5)).get_lattice('medium.v')
probe = potential[:, 25, 75]
assert potential[-1].max() > 1
assert np.sum((probe[1:] > 0) & (probe[:-1] <= 0)) >= 3

small = FitzhughNagumoSystem(shape=(8, 8), D=1.0).prepare()
assert 'v_diffusion.D' in small.constants_
spread = small.simulate(horizon=np.arange(6.0)).get_lattice('medium.v')[-1]
still = small.set_params(D=0.0).prepare().simulate(horizon=np.arange(6.0)).get_lattice('medium.v')[-1]
assert not np.allclose(spread, still)

firing, resting = _run_membrane(0.5), _run_membrane(0.0)
assert firing.max() - firing.min() > 3.0
assert resting.max() - resting.min() < 1e-3

with expect_error(ValidationError, 'two different names'):
    FitzHughNagumoInteraction('kinetics', target='membrane', fast='u', slow='u').prepare()
