"""
# Burridge-Knopoff fault

The plate drags the blocks of the fault slowly, while friction holds them in place. Stress builds up until a block
slips and pulls its neighbours along: the fault advances in sudden jumps of one block or of many, earthquakes of many
sizes separated by long quiet loading.
"""

# %%
# The example builds `BurridgeKnopoffSystem` with 20 blocks, the coupling `k_c = 2.5`, and the plate speed 0.01,
# and runs for 2000 time units, about twenty loading cycles, with the system's registered fixed-step
# `RungeKuttaSolver(dt=0.05)`, since the adaptive integrators stall where blocks stick and slip. The blueprint puts the
# history of the block speeds first, where blocks caught slipping light up against the stuck ones.

import warnings
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import both, laplacian, where
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

BURRIDGE_KNOPOFF_SOLVER = RungeKuttaSolver(dt=0.05)


class SpringBlockElement(Element):
    """Blocks of the Burridge-Knopoff fault, their displacements and velocities.

    Args:
        label:
            The label of the blocks.

        x:
            The initial displacement, one value or one per block.

        v:
            The initial velocity, one value or one per block.

        space:
            The lattice of the blocks, or `None` for one block.
    """

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        v: object = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.x = x
        self.v = v


class StickSlipInteraction(Interaction):
    """Stick-slip friction of blocks pulled by springs and a moving plate.

    The force on a block is the pull `k_c` of the springs to its neighbours plus the pull `k_p` of the plate moving at
    `velocity`. A block at rest sticks until the force exceeds the static friction `F0`, and a sliding block feels the
    friction `F0 / (1 + v / v_c)`, so `x' = max(v, 0)` and `m v' = force - friction` while the block slides.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the blocks.

        m:
            The mass of a block.

        k_c:
            The stiffness of the springs between neighbouring blocks.

        k_p:
            The stiffness of the springs to the plate.

        velocity:
            The speed of the plate.

        F0:
            The static friction.

        v_c:
            The characteristic speed of the weakening of the friction.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        m: float = 1.0,
        k_c: float = 2.5,
        k_p: float = 1.0,
        velocity: float = 0.01,
        F0: float = 1.0,
        v_c: float = 0.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.m = m
        self.k_c = k_c
        self.k_p = k_p
        self.velocity = velocity
        self.F0 = F0
        self.v_c = v_c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the sliding of the blocks under their springs and the stick-slip friction.

        Args:
            context:
                The namespace of the blocks, the time `t`, and the constants.
        """
        super()._prepare(context)
        x, v, t = (
            context.get_value(f'{self.target}.x'),
            context.get_value(f'{self.target}.v'),
            context.get_value('time'),
        )
        sliding = where(v > 0, v, 0)
        force = context.get_value('k_c') * laplacian(x) + context.get_value('k_p') * (
            context.get_value('velocity') * t - x
        )
        friction = context.get_value('F0') / (1 + sliding / context.get_value('v_c'))
        stuck = both(v <= 0, force < context.get_value('F0'))
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=sliding),
            DynamicLaw(target=v.diff(t), rate=where(stuck, 0, (force - friction) / context.get_value('m'))),
        ]


class BurridgeKnopoffSystem(BaseSystem):
    """The Burridge-Knopoff fault.

    A chain of blocks pulled by a moving plate sticks and slips.

    Every block is coupled to its neighbours by springs of stiffness `k_c` and to a plate moving at `velocity` by a
    leaf spring of stiffness `k_p`. A block at rest stays stuck until its spring force exceeds the static friction `F0`,
    and a sliding block feels the friction `F0 / (1 + v / v_c)`, which weakens with its speed, so slips spread as
    earthquakes of many sizes. The ends of the chain are free, and the blocks start at small random offsets.

    The drift switches whenever a block sticks or starts to slide, and these switches of single blocks give no events,
    so the adaptive default solver stalls on them: LSODA gives way to RK45 after its stall guard fires, and 2000 time
    units take about 24 s. The system runs with `RungeKuttaSolver(dt=0.05)`, well inside the stability limit set by the
    highest frequency `sqrt(k_p + 4 k_c)`, which runs the same span in about 3.5 s with the same statistics of slips.
    The system has the positions `fault.x` and velocities `fault.v` of the blocks.

    Args:
        n_blocks:
            The number of blocks.

        k_c:
            The stiffness of the springs between neighbouring blocks.

        k_p:
            The stiffness of the leaf springs to the plate.

        velocity:
            The velocity of the plate.

        F0:
            The static friction force.

        v_c:
            The speed at which the friction halves.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial offsets.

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
        - Burridge and Knopoff 1967
        - Carlson and Langer 1989
        - Charbonneau 2017
    """

    _topics = ('field', 'stick-slip', 'earthquakes', 'friction')

    def __init__(
        self,
        *,
        n_blocks: int = 20,
        k_c: float = 2.5,
        k_p: float = 1.0,
        velocity: float = 0.01,
        F0: float = 1.0,
        v_c: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BURRIDGE_KNOPOFF_SOLVER,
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
        self.n_blocks = n_blocks
        self.k_c = k_c
        self.k_p = k_p
        self.velocity = velocity
        self.F0 = F0
        self.v_c = v_c

    def _build_system(self) -> System:
        """Return the system of a chain of blocks pulled by a moving plate."""
        offsets = check_random_state(self.random_state).uniform(-0.5, 0.5, self.n_blocks)
        fault = SpringBlockElement('fault', x=offsets, space=LatticeSpace(self.n_blocks, boundary='reflecting'))
        friction = StickSlipInteraction(
            'friction',
            target='fault',
            k_c=self.k_c,
            k_p=self.k_p,
            velocity=self.velocity,
            F0=self.F0,
            v_c=self.v_c,
        )
        return System(self.label, components=[fault, friction])


SYSTEM = 'burridge_knopoff'

system = BurridgeKnopoffSystem()
observer = RerunObserver(
    SYSTEM,
    save_path=f'{SYSTEM}.rrd',
    blueprint='default',
    primary='fault/space_time/v',
)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(201) * 10.0)

# %%
# Stick and slip
# --------------
# Between earthquakes a block creeps at about the plate speed, `0.01 * 10 = 0.1` over one frame, while a slip moves it
# much farther, so a displacement above 0.3 marks a slip. The total slip of all blocks over a frame then measures
# the size of the earthquakes in it: most frames should be quiet, and the others should spread from small sizes to
# large ones.

x = trajectory.get_values('fault.x')
steps = np.diff(x, axis=0)
slips = np.where(steps > 0.3, steps, 0.0)
sizes = slips.sum(axis=1)
fig, (blocks, events) = plt.subplots(1, 2, figsize=(10, 4))
blocks.plot(trajectory.times, x[:, [0, 5, 10, 15]], linewidth=1)
blocks.plot(trajectory.times, 0.01 * trajectory.times, color='black', linestyle='--')
blocks.set_xlabel('time')
blocks.set_ylabel('block position')
blocks.set_title('Blocks advance in jumps behind the plate (dashed)')
events.stem(trajectory.times[1:], sizes)
events.set_xlabel('time')
events.set_ylabel('total slip in the frame')
events.set_title(f'{np.count_nonzero(sizes)} of {len(sizes)} frames hold earthquakes')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must. The blocks never slide backwards, slip in bursts, and follow
# the plate, and the registered solver runs the fault through its slips without the stall of LSODA.


def _run_default(system, until, dt, solver=None):
    """Return the run of the components of a system under the default solver of their laws, or a given one."""
    components = system.prepare().system_.set_params(solver=solver or 'auto', random_state=0).prepare()
    return components.simulate(horizon=np.linspace(0.0, until, round(until / dt) + 1))


check_system(BurridgeKnopoffSystem())
run = _run_default(BurridgeKnopoffSystem(velocity=0.05, random_state=0), until=40.0, dt=0.5)
x, v = run.get_values('fault.x'), run.get_values('fault.v')
assert np.all(np.diff(x, axis=0) > -1e-9)
assert (v > 0.01).any()
assert (np.abs(v) < 1e-6).mean() > 0.5
assert x[-1].mean() > 0.05 * 40.0 - 2.0
registered = BurridgeKnopoffSystem(random_state=0).prepare().system_.solver
with warnings.catch_warnings():
    warnings.simplefilter('error')
    run = _run_default(BurridgeKnopoffSystem(random_state=0), until=400.0, dt=10.0, solver=registered)
steps = np.diff(run.get_values('fault.x'), axis=0)
assert steps.min() > -1e-9
assert (steps > 0.3).any()
