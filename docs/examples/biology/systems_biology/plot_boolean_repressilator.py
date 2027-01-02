"""
# Boolean repressilator

Three genes that repress each other in a ring switch on and off in turn, so each one oscillates with a period of six
steps.
"""

# %%
# The example builds `BooleanRepressilatorSystem` and starts it with LacI on. The observer saves every step with the
# default blueprint, whose primary view is the time series of LacI, TetR, and cI.

import itertools
import math
from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.networks import BooleanNodeElement
from shared.biology.systems_biology_boolean import BooleanFunctionInteraction
from shared.checks import check_system
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable

REPRESSILATOR_GENES = ('LacI', 'TetR', 'cI')


class BooleanRepressilatorSystem(BaseSystem):
    """The Boolean repressilator of LacI, TetR, and cI.

    LacI represses TetR, TetR represses cI, and cI represses LacI.

    The transfer functions are `TetR* = NOT LacI`, `cI* = NOT TetR`, and `LacI* = NOT cI`. From a state with one or two
    genes on, the genes switch on and off in turn with period 6, and the states `000` and `111` alternate with period
    2. A repression delayed by `delay` steps passes through that many relay nodes, `<repressor>_1` and so on, which
    copy the repressor one step later and start at its initial value. The oscillation remains, with period
    `6 (delay + 1)`. The system has the values `LacI.x`, `TetR.x`, `cI.x`, and the relays `<repressor>_<k>.x`.

    Args:
        x:
            The initial values of LacI, TetR, and cI.

        delay:
            The number of steps by which every repression is delayed.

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

    Raises:
        ValidationError:
            The delay is negative.

    References:
        - Raman 2021
        - Elowitz and Leibler 2000
    """

    _topics = ('boolean network', 'repressilator', 'oscillator', 'discrete map', 'delay')

    def __init__(
        self,
        *,
        x: Sequence[int] = (1, 0, 0),
        delay: int = 0,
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
        self.x = x
        self.delay = delay

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.delay < 0:
            error_msg = (
                f'BooleanRepressilatorSystem {self.label!r}: the delay must be a nonnegative number of steps, not '
                f'{self.delay}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the Boolean repressilator."""
        genes = [
            BooleanNodeElement(name, x=int(value)) for name, value in zip(REPRESSILATOR_GENES, self.x, strict=True)
        ]
        relays = [
            BooleanNodeElement(f'{gene.label}_{step}', x=gene.x) for step in range(1, self.delay + 1) for gene in genes
        ]
        functions: list[BooleanFunctionInteraction] = []
        for repressor, target in zip(
            REPRESSILATOR_GENES,
            (*REPRESSILATOR_GENES[1:], REPRESSILATOR_GENES[0]),
            strict=True,
        ):
            chain = [repressor, *(f'{repressor}_{step}' for step in range(1, self.delay + 1))]
            functions.extend(
                BooleanFunctionInteraction(f'relay_{relay}', target=relay, inputs=(source,), table=(0, 1))
                for source, relay in itertools.pairwise(chain)
            )
            functions.append(
                BooleanFunctionInteraction(f'repression_{target}', target=target, inputs=(chain[-1],), table=(1, 0)),
            )
        return System(self.label, components=[*genes, *relays, *functions])


SYSTEM = 'boolean_repressilator'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = BooleanRepressilatorSystem(x=(1, 0, 0)).prepare().simulate(horizon=np.arange(25), observers=[observer])

# %%
# Delayed repression
# ------------------
# A repression delayed by `d` steps passes through `d` relay nodes, so the ring holds `3 (d + 1)` nodes with three
# inversions. The oscillation should survive the delay, and its period should grow to `6 (d + 1)` steps.

fig, axes = plt.subplots(3, 1, figsize=(8, 5), sharex=True)
for ax, delay in zip(axes, (0, 1, 2), strict=False):
    trajectory = BooleanRepressilatorSystem(x=(1, 0, 0), delay=delay).prepare().simulate(horizon=48)
    for offset, name in enumerate(('LacI', 'TetR', 'cI')):
        ax.step(trajectory.times, trajectory.get_values(f'{name}.x') + 1.5 * offset, where='post', label=name)
    ax.set_yticks([0.5, 2.0, 3.5], ['LacI', 'TetR', 'cI'])
    ax.set_title(f'delay {delay}: period {6 * (delay + 1)}', fontsize='medium')
axes[-1].set_xlabel('step')
fig.suptitle('The oscillation survives a delayed repression')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Boolean repressilator oscillates with a period that
# grows with its delay.


def _states(trajectory, names):
    """Return the Boolean states of a network as strings of bits, one per step."""
    values = np.array([trajectory.get_values(f'{name}.x') for name in names]).T.astype(int)
    return [''.join(str(bit) for bit in row) for row in values]


def _period(states):
    """Return the period of the cycle that a sequence of states ends on."""
    last = states[-1]
    return next(lag for lag in range(1, len(states)) if states[-1 - lag] == last)


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _seeded(system, random_state):
    """Return a system with a seed, keeping a seed it holds."""
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system


def _run_with_solver(system, until, dt, solver=None):
    """Return the trajectory of a seeded system, with its tuned solver unless one is given."""
    if solver is not None:
        system.set_params(solver=solver)
    return _seeded(system, 0).prepare().simulate(_horizon(until, dt))


check_system(BooleanRepressilatorSystem(x=(1, 0, 0)))

# The repressilator, with its relays, oscillates with period `6 (delay + 1)`.
for delay in [0, 1, 2]:
    system = BooleanRepressilatorSystem(x=(1, 0, 0), delay=delay).prepare().system_
    trajectory = _run_with_solver(system, until=60, dt=1)
    labels = [node.label for node in system.components if isinstance(node, Element)]
    assert _period(_states(trajectory, labels)) == 6 * (delay + 1)
