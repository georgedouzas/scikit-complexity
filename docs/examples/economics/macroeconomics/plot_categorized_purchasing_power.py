"""
# Categorized purchasing power

Forrest splits the demand and the supply of money of a national economy into the sectors of basic, desired, and
luxurious living conditions. A policy aimed at one sector moves all of them, but a feedback component of market
reactions can decouple the sectors, so each index answers only to its own policy.
"""

# %%
# A unit step of policy hits the luxury sector at time 1, with the illustrative matrices of the system, for 15 time
# units. The default blueprint shows the gaps between demand and supply of the three sectors under feedback.

import math
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import step
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

SECTORS = 3
A_MATRIX = ((-1.0, 0.3, 0.2), (0.2, -0.8, 0.3), (0.1, 0.4, -0.6))
B_MATRIX = ((1.0, 0.2, 0.1), (0.1, 1.0, 0.2), (0.2, 0.1, 1.0))
C_MATRIX = ((1.0, 0.3, 0.0), (0.0, 1.0, 0.3), (0.2, 0.0, 1.0))
D_MATRIX = ((1.0, 0.2, 0.0), (0.0, 1.0, 0.2), (0.1, 0.0, 1.0))


class PurchasingPowerInteraction(Interaction):
    """Dynamics of a national economy of three spending sectors, with sector policies.

    It follows `z' = A z + B u` and `y = C z + D u`. The state `z_i` of the economy is the gap between the demand and
    the supply of money of sector `i`, the basic, the desired, and the luxurious living conditions, the output `y_i` is
    the index of the sector, and the policy `x_i` of a sector is a step of size `policy<i>` at the time
    `policy_time<i>`, entries of `constants`. Without feedback the economy takes the policies as its inputs, `u = x`.
    With feedback, the market reactions of Forrest's feedback component set `u` so that every sector responds to its
    own policy only, as the decoupled systems `w_i' = A w_i + B_i x_i` and `y_i = C_i w_i + D_i x_i`, whose states
    `w_ik` the economy holds. The feedback component holds a copy of `z` that equals `z` from the common zero start, so
    `u = D^-1 (y - C z)` with the decoupled outputs `y`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the economy.

        A:
            The matrix of the state.

        B:
            The matrix of the inputs in the state.

        C:
            The matrix of the state in the outputs.

        D:
            The nonsingular matrix of the inputs in the outputs.

        feedback:
            Whether the feedback component decouples the sectors.

        constants:
            The size `policy<i>` and the time `policy_time<i>` of the step policy of every sector `i` from 1, such as
            `{'policy3': 1.0, 'policy_time3': 1.0}`, or `None` for none. A missing entry is zero.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        A: Sequence[Sequence[float]] = A_MATRIX,
        B: Sequence[Sequence[float]] = B_MATRIX,
        C: Sequence[Sequence[float]] = C_MATRIX,
        D: Sequence[Sequence[float]] = D_MATRIX,
        feedback: bool = False,
        constants: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, constants=constants)
        self.target = target
        self.A = A
        self.B = B
        self.C = C
        self.D = D
        self.feedback = feedback

    def _get_values(self) -> dict[str, float]:
        """Return the states of the economy, `z_i` and with feedback `w_ik`, at zero."""
        states = [f'z{i}' for i in range(1, SECTORS + 1)]
        if self.feedback:
            states += [f'w{i}{k}' for i in range(1, SECTORS + 1) for k in range(1, SECTORS + 1)]
        return dict.fromkeys(states, 0.0)

    @staticmethod
    def _get_policies(s: SimpleNamespace) -> list[Expression]:
        """Return the policies of the sectors, steps of their sizes at their times."""
        return [
            step(s.t, vars(s).get(f'policy_time{i}', 0.0), vars(s).get(f'policy{i}', 0.0))
            for i in range(1, SECTORS + 1)
        ]

    def _get_outputs(self, s: SimpleNamespace) -> list[Expression]:
        """Return the indices `y` of the sectors.

        Args:
            s:
                The namespace of the economy, with the time `t`.

        Returns:
            outputs:
                One index per sector.
        """
        x, C, D = self._get_policies(s), np.asarray(self.C), np.asarray(self.D)
        if not self.feedback:
            z = [getattr(s, f'z{i}') for i in range(1, SECTORS + 1)]
            return [sum(C[i, k] * z[k] + D[i, k] * x[k] for k in range(SECTORS)) for i in range(SECTORS)]
        return [
            sum(C[i, k] * getattr(s, f'w{i + 1}{k + 1}') for k in range(SECTORS)) + D[i, i] * x[i]
            for i in range(SECTORS)
        ]

    def _get_inputs(self, s: SimpleNamespace) -> list[Expression]:
        """Return the inputs `u` of the economy.

        They are the policies, or `D^-1 (y - C z)` with feedback.

        Args:
            s:
                The namespace of the economy, with the time `t`.

        Returns:
            inputs:
                One input per sector.
        """
        if not self.feedback:
            return self._get_policies(s)
        C, inverse = np.asarray(self.C), np.linalg.inv(np.asarray(self.D, dtype=float))
        z, y = [getattr(s, f'z{i}') for i in range(1, SECTORS + 1)], self._get_outputs(s)
        gaps = [y[i] - sum(C[i, k] * z[k] for k in range(SECTORS)) for i in range(SECTORS)]
        return [sum(inverse[i, k] * gaps[k] for k in range(SECTORS)) for i in range(SECTORS)]

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the economy and, with feedback, of the decoupled systems as the laws.

        Args:
            context:
                The view of the interaction.
        """
        super()._prepare(context)
        s = SimpleNamespace(
            t=context.get_value('time'),
            **{name: context.get_value(name) for name in self.constants or {}},
            **{name: context.get_value(f'{self.target}.{name}') for name in self._get_values()},
        )
        A, B = np.asarray(self.A), np.asarray(self.B)
        z, u = [getattr(s, f'z{i}') for i in range(1, SECTORS + 1)], self._get_inputs(s)
        laws: list[DynamicLaw] = [
            DynamicLaw(target=z[i], rate=sum(A[i, k] * z[k] + B[i, k] * u[k] for k in range(SECTORS)))
            for i in range(SECTORS)
        ]
        if self.feedback:
            x = self._get_policies(s)
            for i in range(SECTORS):
                w = [getattr(s, f'w{i + 1}{k + 1}') for k in range(SECTORS)]
                laws += [
                    DynamicLaw(target=w[j], rate=sum(A[j, k] * w[k] for k in range(SECTORS)) + B[j, i] * x[i])
                    for j in range(SECTORS)
                ]
        self.laws_ = laws


class CategorizedPurchasingPowerSystem(BaseSystem):
    """Forrest's categorized purchasing power of money.

    Its three sectors can be steered one by one by feedback. The economy is split into the sectors of the basic, the
    desired, and the luxurious living conditions, with the gaps `z_i = D_i - S_i` between the demand and the supply of
    money of each, which the categorized monetary and fiscal policies `x_i` move through `z' = A z + B x`, and the
    indices of the sectors `y = C z + D x`, from the zero state (Forrest 2018, Eqs. 22.6 and 22.7). The policies of one
    sector act on all of them. By Theorem 11.3 and Example 11.2 the system can be decoupled by feedback into the systems
    `w' = A w + B_i x_i` and `y_i = C_i w + D_i x_i` of the sectors (Eqs. 22.9 to 22.12), whose market reactions keep
    each index on its own policy, so money poured into the luxury sector leaves the basic sector alone. The source gives
    no numbers, so the matrices are illustrative, with a stable `A` and a stable `A - B D^-1 C`, and the policies are
    steps.

    The system has the gaps `economy.z1` to `economy.z3` and, with feedback, the decoupled states `economy.w11` to
    `economy.w33`. The observables of the system are the indices `economy.y1` to `economy.y3` and the inputs of the
    economy `economy.u1` to `economy.u3`.

    Args:
        policy:
            The size of the step policy of every sector.

        policy_time:
            The time of the step policy of every sector.

        feedback:
            Whether the feedback component decouples the sectors.

        A:
            The matrix of the state.

        B:
            The matrix of the policies in the state.

        C:
            The matrix of the state in the indices.

        D:
            The nonsingular matrix of the policies in the indices.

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
        - Forrest 2018
    """

    _topics = ('purchasing power', 'monetary policy', 'fiscal policy', 'decoupling', 'feedback', 'linear system', 'ode')

    @staticmethod
    def _get_sector_value(
        s: SimpleNamespace,
        read: Callable[[SimpleNamespace], list[Expression]],
        index: int,
    ) -> Expression:
        """Return the index or the input of one sector, from the states of the economy and the policies it holds."""
        values = read(SimpleNamespace(**vars(s.dynamics), **vars(s.economy), t=s.t))
        return values[index]

    @staticmethod
    def _get_observables(system: System) -> list[Observable]:
        """Return the index and the input of every sector."""
        dynamics = system.components[1]
        if not isinstance(dynamics, PurchasingPowerInteraction):
            return []
        return [
            Observable(
                f'economy.{name}{i + 1}',
                partial(CategorizedPurchasingPowerSystem._get_sector_value, read=read, index=i),
            )
            for name, read in (('y', dynamics._get_outputs), ('u', dynamics._get_inputs))
            for i in range(SECTORS)
        ]

    def __init__(
        self,
        *,
        policy: Sequence[float] = (0.0, 0.0, 1.0),
        policy_time: Sequence[float] = (1.0, 1.0, 1.0),
        feedback: bool = True,
        A: Sequence[Sequence[float]] = A_MATRIX,
        B: Sequence[Sequence[float]] = B_MATRIX,
        C: Sequence[Sequence[float]] = C_MATRIX,
        D: Sequence[Sequence[float]] = D_MATRIX,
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
        self.policy = policy
        self.policy_time = policy_time
        self.feedback = feedback
        self.A = A
        self.B = B
        self.C = C
        self.D = D

    def _build_system(self) -> System:
        """Return the system of the components built from the model constants."""
        policies = {f'policy{i + 1}': float(size) for i, size in enumerate(self.policy)}
        times = {f'policy_time{i + 1}': float(time) for i, time in enumerate(self.policy_time)}
        dynamics = PurchasingPowerInteraction(
            'dynamics',
            target='economy',
            A=self.A,
            B=self.B,
            C=self.C,
            D=self.D,
            feedback=self.feedback,
            constants={**policies, **times},
        )
        economy = Element('economy', states=dynamics._get_values())

        system = System(self.label, components=[economy, dynamics])
        return system.set_params(observables=tuple(CategorizedPurchasingPowerSystem._get_observables(system)))


SYSTEM = 'categorized_purchasing_power'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
decoupled = CategorizedPurchasingPowerSystem().prepare().simulate(horizon=np.arange(151) * 0.1, observers=[observer])
coupled = CategorizedPurchasingPowerSystem(feedback=False).prepare().simulate(horizon=np.arange(151) * 0.1)

# %%
# Spillovers with and without feedback
# ------------------------------------
# Without feedback the policy of the luxury sector should spill over into the basic and the desired indices. With the
# feedback component of Eq. 22.12, the basic and desired indices should stay at zero while the luxury index rises to
# the steady state of its own decoupled system.

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for axis, trajectory, title in ((axes[0], coupled, 'Without feedback'), (axes[1], decoupled, 'With feedback')):
    for index, name in enumerate(('basic', 'desired', 'luxury'), start=1):
        axis.plot(trajectory.times, trajectory.get_values(f'economy.y{index}'), label=name)
    axis.set_xlabel('time')
    axis.set_title(title)
    axis.legend()
axes[0].set_ylabel('index y of the sector')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system runs as every system must. With feedback a policy stays in its sector and the luxury index reaches the
# steady state of its decoupled system, without feedback it spills over, and the dynamics hold the policies.

check_system(CategorizedPurchasingPowerSystem())


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt=None, observables=()):
    """Return the trajectory of a system run with a fixed random state."""
    return _configured(system, observables=observables, random_state=0).prepare().simulate(_horizon(until, dt))


def _agents(trajectory, group, frame):
    """Return the states of a group's agents at a frame."""
    return trajectory.get_agents(group, frame).values


def _indices(feedback):
    """Return the indices of the sectors after a step policy on the luxury sector."""
    trajectory = _run(CategorizedPurchasingPowerSystem(feedback=feedback), 30.0, 0.05)
    return [trajectory.get_values(f'economy.y{i}') for i in (1, 2, 3)]


basic, desired, luxury = _indices(feedback=True)
assert np.abs(basic).max() < 1e-8
assert np.abs(desired).max() < 1e-8
A, B, C, D = (np.asarray(matrix) for matrix in (A_MATRIX, B_MATRIX, C_MATRIX, D_MATRIX))
assert math.isclose(luxury[-1], C[2] @ np.linalg.solve(-A, B[:, 2]) + D[2, 2], rel_tol=2e-3)

basic, desired, _ = _indices(feedback=False)
assert np.abs(basic).max() > 0.1
assert np.abs(desired).max() > 0.1

prepared = CategorizedPurchasingPowerSystem().prepare()
assert prepared.system_.get_params()['dynamics__policy3'] == 1.0
prepared.system_.set_params(dynamics__policy1=1.0, dynamics__policy3=0.0)
moved = _run(prepared.system_, 5.0, 0.05, observables=prepared.observables_)
assert np.abs(moved.get_values('economy.y1')).max() > 0.1
assert np.abs(moved.get_values('economy.y3')).max() < 1e-8
