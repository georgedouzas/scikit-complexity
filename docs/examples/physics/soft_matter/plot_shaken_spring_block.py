"""
# Shaken spring-block chain

The space-time image of the block positions, one row per frame with the oldest at the top, shows the cycles of the
protocol: in every shaking phase the positions change quickly, and in every relaxation phase the blocks slow down and
stick one after the other, until the whole chain is frozen in a blocked configuration that lasts until the next shake.
"""

# %%
# The example builds `ShakenSpringBlockSystem` with 60 blocks of unit weight joined by unit springs, with static and
# dynamic friction coefficients 1 and 0.8, shaken for 2 time units with a random force of amplitude 2 and relaxed for
# 20 time units in every cycle, and simulates it for 13 cycles. The observer saves every frame with the default
# blueprint, whose primary view is the space-time image of the positions.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import both, laplacian, pulse_train, where
from skcomplex.components.spaces import BaseSpace, LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

SHAKEN_SPRING_BLOCK_SOLVER = SDESolver(dt=0.01)


class FrictionalBlockElement(Element):
    """Blocks of a chain on a rough floor, at the positions `x` with the velocities `v`.

    Args:
        label:
            The label of the blocks.

        x:
            The initial position, one per block or shared.

        v:
            The initial velocity, one per block or shared.

        space:
            The lattice of the chain, or `None` for one block.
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


class ShakenFrictionInteraction(Interaction):
    """Springs, Coulomb friction, and periodic shaking of a chain of blocks.

    The springs of stiffness `k` between neighbours and an anchor spring pull every block, Coulomb friction holds it
    while the force stays below `mu_s` and slows it by `mu_d` while it slides, and a random force of amplitude
    `amplitude` shakes it during the first `shake_time` of every `shake_time + relax_time`. It is a granular pile that
    is tapped, or a fault whose blocks stick and slip.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the blocks, whose positions are `x` and velocities `v`.

        k:
            The stiffness of the springs between neighbours.

        anchor:
            The stiffness of the spring to the rest position.

        mu_s:
            The static friction force.

        mu_d:
            The dynamic friction force.

        amplitude:
            The amplitude of the shaking force.

        shake_time:
            The duration of every shaking.

        relax_time:
            The time between shakings.

        v_stick:
            The speed below which a block can stick.

        m:
            The mass of every block.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        anchor: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        mu_s: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        mu_d: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
        amplitude: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        shake_time: Annotated[float, RealSet.open(0, oo)] = 2.0,
        relax_time: Annotated[float, RealSet.open(0, oo)] = 8.0,
        v_stick: Annotated[float, RealSet.open(0, oo)] = 0.02,
        m: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.anchor = anchor
        self.mu_s = mu_s
        self.mu_d = mu_d
        self.amplitude = amplitude
        self.shake_time = shake_time
        self.relax_time = relax_time
        self.v_stick = v_stick
        self.m = m

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the positions and the velocities of the blocks, and the shaking of the velocities.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x, v, m = s.get_value(f'{self.target}.x'), s.get_value(f'{self.target}.v'), s.get_value('m')
        force = s.get_value('k') * laplacian(x) - s.get_value('anchor') * x
        moving = abs(v) > s.get_value('v_stick')
        direction = where(moving, where(v > 0, 1, -1), where(force > 0, 1, -1))
        stuck = both(abs(v) <= s.get_value('v_stick'), abs(force) < s.get_value('mu_s'))
        shaking = pulse_train(t, s.get_value('shake_time') + s.get_value('relax_time'), s.get_value('shake_time'))
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=where(moving, v, 0)),
            DynamicLaw(target=v.diff(t), rate=where(stuck, 0, (force - s.get_value('mu_d') * direction) / m)),
            DynamicLaw(target=v, noise=s.get_value('amplitude') * shaking / m),
        ]


class ShakenSpringBlockSystem(BaseSystem):
    """A chain of blocks joined by springs on a frictional substrate.

    The chain is shaken and relaxed in turn.

    Every block of unit weight feels the springs to its neighbours, `k (x_{i+1} + x_{i-1} - 2 x_i)`, an optional spring
    of stiffness `anchor` to its rest position, and Coulomb friction. A sliding block feels the dynamic friction `-mu_d
    sign(v)`, and a block at rest stays at rest while the spring force on it is below the static friction `mu_s`. In
    every cycle a random force of intensity `amplitude^2` shakes the blocks for `shake_time`, and then the chain relaxes
    for `relax_time` to a blocked configuration, where the elongations `xi_i = x_{i+1} - x_i` satisfy `k |xi_{i+1} -
    xi_i| < mu_s`. Repeated cycles sample blocked configurations, whose energy per spring grows with the shaking, and
    whose elongations are correlated over a length that grows with that energy. Without springs between blocks and with
    an anchor, the blocks are independent, and their blocked positions satisfy `|x_i| < mu_s / anchor`. A block counts
    as at rest below the speed `v_stick`, which must exceed the change of speed `(mu_s + mu_d) h` of a solver step `h`.
    The ends of the chain are free, and the blocks start at rest. The system has the positions `chain.x` and velocities
    `chain.v` of the blocks.

    Args:
        n_blocks:
            The number of blocks.

        k:
            The stiffness of the springs between neighbouring blocks.

        anchor:
            The stiffness of the springs that hold every block to its rest position.

        mu_s:
            The static friction coefficient.

        mu_d:
            The dynamic friction coefficient.

        amplitude:
            The amplitude of the random shaking force.

        shake_time:
            The duration of the shaking in every cycle.

        relax_time:
            The duration of the relaxation in every cycle.

        v_stick:
            The speed below which a block counts as at rest.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Bertin 2021
        - Edwards and Oakeshott 1989
        - Bertin, Dauchot, and Droz 2004
    """

    _topics = ('field', 'sde', 'friction', 'granular matter', 'blocked states')

    def __init__(
        self,
        *,
        n_blocks: int = 50,
        k: float = 1.0,
        anchor: float = 0.0,
        mu_s: float = 1.0,
        mu_d: float = 0.8,
        amplitude: float = 2.0,
        shake_time: float = 2.0,
        relax_time: float = 8.0,
        v_stick: float = 0.02,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SHAKEN_SPRING_BLOCK_SOLVER,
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
        self.k = k
        self.anchor = anchor
        self.mu_s = mu_s
        self.mu_d = mu_d
        self.amplitude = amplitude
        self.shake_time = shake_time
        self.relax_time = relax_time
        self.v_stick = v_stick

    def _build_system(self) -> System:
        """Return the system of a chain of blocks joined by springs on a frictional substrate."""
        space = LatticeSpace(self.n_blocks, boundary='reflecting')
        friction = ShakenFrictionInteraction(
            'friction',
            target='chain',
            k=self.k,
            anchor=self.anchor,
            mu_s=self.mu_s,
            mu_d=self.mu_d,
            amplitude=self.amplitude,
            shake_time=self.shake_time,
            relax_time=self.relax_time,
            v_stick=self.v_stick,
        )
        return System(
            self.label,
            components=[FrictionalBlockElement('chain', x=np.zeros(self.n_blocks), space=space), friction],
        )


SYSTEM = 'shaken_spring_block'

system = ShakenSpringBlockSystem(n_blocks=60, amplitude=2.0, shake_time=2.0, relax_time=20.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(287.0))

# %%
# Blocked configurations and their correlations
# ---------------------------------------------
# At the end of every relaxation the chain is blocked, so every block is at rest and the spring force on it,
# `xi_{i+1} - xi_i` with the elongations `xi_i = x_{i+1} - x_i`, is below the static friction 1. Stronger shaking
# leaves blocked configurations of higher energy per spring `<xi^2> / 2`, and the elongations are correlated over a
# length that grows in proportion to that energy (Bertin 2021, section 3.4.3). The fraction of moving blocks of the run
# above should fall to zero before the end of every cycle, and the correlation lengths of chains of 100 blocks shaken
# with amplitudes `A` from 0.75 to 3 should lie close to a line through the origin against their energies.

moving = np.mean(np.abs(trajectory.get_values('chain.v')) > 0.02, axis=1)


def blocked_statistics(amplitude, relax_time):
    period = 2.0 + relax_time
    chain = ShakenSpringBlockSystem(n_blocks=100, amplitude=amplitude, relax_time=relax_time, random_state=1).prepare()
    run = chain.simulate(horizon=np.arange(0.0, 12 * period + period / 2, period))
    elongations = np.diff(run.get_values('chain.x')[1:], axis=1)
    correlations = np.array([np.mean(elongations[:, : 99 - lag] * elongations[:, lag:]) for lag in range(40)])
    correlations /= correlations[0]
    positive = correlations[: np.argmax(correlations < 0)] if np.any(correlations < 0) else correlations
    return np.mean(elongations**2 / 2), positive.sum()


amplitudes = [(0.75, 8.0), (1.0, 10.0), (1.5, 15.0), (2.0, 20.0), (3.0, 40.0)]
statistics = np.array([blocked_statistics(amplitude, relax_time) for amplitude, relax_time in amplitudes])

fig, (relaxation, correlation) = plt.subplots(1, 2, figsize=(10, 4))
relaxation.plot(trajectory.times, moving)
relaxation.set_xlabel('time')
relaxation.set_ylabel('fraction of moving blocks')
relaxation.set_title('Every cycle ends in a blocked state')
slope = np.sum(statistics[:, 0] * statistics[:, 1]) / np.sum(statistics[:, 0] ** 2)
energies = np.linspace(0.0, statistics[:, 0].max() * 1.1, 2)
correlation.plot(energies, slope * energies, color='black', linestyle='--', label='proportional fit')
correlation.plot(statistics[:, 0], statistics[:, 1], 'o', label='simulated')
correlation.legend()
for (amplitude, _), (energy, length) in zip(amplitudes, statistics, strict=True):
    correlation.annotate(f'A = {amplitude}', (energy, length), textcoords='offset points', xytext=(5, -12))
correlation.set_xlabel('energy per spring')
correlation.set_ylabel('correlation length of the elongations')
correlation.set_title('Correlation length grows with the energy')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, every cycle ends blocked, stronger shaking gives more energy and
# longer correlations, and independent anchored blocks stop inside the blocked interval.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(ShakenSpringBlockSystem(n_blocks=60, amplitude=2.0, shake_time=2.0, relax_time=20.0, random_state=0))


def _elongation_statistics(positions):
    """Return the energy per spring and the correlation length of the elongations of blocked chains."""
    elongations = np.diff(positions, axis=1)
    correlations = np.array(
        [np.mean(elongations[:, : elongations.shape[1] - shift] * elongations[:, shift:]) for shift in range(30)],
    )
    correlations /= correlations[0]
    positive = correlations[: np.argmax(correlations < 0)] if np.any(correlations < 0) else correlations
    return np.mean(elongations**2 / 2), positive.sum()


# Check that every cycle ends blocked and that stronger shaking gives more energy and longer correlations.
statistics = []
for amplitude, relax_time in ((1.0, 10.0), (3.0, 38.0)):
    period = 2.0 + relax_time
    system = ShakenSpringBlockSystem(
        n_blocks=50,
        amplitude=amplitude,
        relax_time=relax_time,
        solver=SDESolver(dt=0.01),
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=np.arange(0.0, 12 * period + period / 2, period))
    positions, velocities = trajectory.get_values('chain.x')[1:], trajectory.get_values('chain.v')[1:]
    assert np.all(np.abs(velocities) <= 0.02)
    assert np.all(np.abs(np.diff(positions, n=2, axis=1)) < 1.0)
    statistics.append(_elongation_statistics(positions))
(weak_energy, weak_length), (strong_energy, strong_length) = statistics
assert strong_energy > 2 * weak_energy
assert strong_length > 2 * weak_length

# Check that independent blocks held by springs stop inside the blocked interval |x| < mu_s / anchor.
system = ShakenSpringBlockSystem(n_blocks=100, k=0.0, anchor=2.0, amplitude=2.0, relax_time=20.0, random_state=0)
system.set_params(solver=SDESolver(dt=0.01))
trajectory = system.prepare().simulate(horizon=_horizon(110, 22))
positions = trajectory.get_values('chain.x')[1:]
assert np.all(np.abs(positions) < 0.5)
assert np.abs(positions).max() > 0.3
