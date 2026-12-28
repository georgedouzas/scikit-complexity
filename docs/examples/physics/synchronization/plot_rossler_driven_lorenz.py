"""
# Rössler-driven Lorenz and generalized synchronization

A chaotic Rössler system drives a Lorenz-63 system that has nothing in common with it. Above a critical coupling the
Lorenz system forgets its own initial state and becomes a function of the state of its drive, generalized
synchronization.
"""

# %%
# The coupling is `k = 8`, above the critical `k ≈ 6.66`, and a second copy of the Lorenz system starts from another
# state under the same drive. The default blueprint shows the drive, the response, and its copy.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class RosslerOscillatorElement(Element):
    """Rössler oscillator with the three variables `x1`, `x2`, and `x3`.

    `RosslerFlowInteraction` moves the variables.

    Args:
        label:
            The label of the oscillator.

        x1:
            The initial first variable.

        x2:
            The initial second variable.

        x3:
            The initial third variable.
    """

    def __init__(self, label: str, *, x1: float = 1.0, x2: float = 0.0, x3: float = 0.0) -> None:
        super().__init__(label)
        self.x1 = x1
        self.x2 = x2
        self.x3 = x3


class RosslerFlowInteraction(Interaction):
    """Rössler flow `x1' = -omega x2 - x3`, `x2' = omega x1 + a x2`, `x3' = b + x3 (x1 - c)`.

    The flow is chaotic for `a = b = 0.2` and `c = 5.7`. The time scale `p` divides every rate, `p x' = f(x)`, so `p <
    1` speeds the oscillator up.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the oscillator whose variables `x1`, `x2`, and `x3` the flow moves.

        omega:
            The natural frequency.

        a:
            The first Rössler constant.

        b:
            The second Rössler constant.

        c:
            The third Rössler constant.

        p:
            The time scale, which divides every rate.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        omega: float = 1.0,
        a: float = 0.2,
        b: float = 0.2,
        c: float = 5.7,
        p: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.omega = omega
        self.a = a
        self.b = b
        self.c = c
        self.p = p

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the three variables of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x1, x2, x3 = (
            s.get_value(f'{self.target}.x1'),
            s.get_value(f'{self.target}.x2'),
            s.get_value(f'{self.target}.x3'),
        )
        self.laws_ = [
            DynamicLaw(target=x1.diff(t), rate=(-s.get_value('omega') * x2 - x3) / s.get_value('p')),
            DynamicLaw(target=x2.diff(t), rate=(s.get_value('omega') * x1 + s.get_value('a') * x2) / s.get_value('p')),
            DynamicLaw(target=x3.diff(t), rate=(s.get_value('b') + x3 * (x1 - s.get_value('c'))) / s.get_value('p')),
        ]


class LorenzFlowInteraction(Interaction):
    """Lorenz flow `x' = sigma (y - x)`, `y' = x (rho - z) - y`, `z' = x y - beta z`.

    For `sigma = 10`, `rho = 28`, and `beta = 8/3` the runs never settle and never repeat, the strange attractor of
    Lorenz.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element whose values `x`, `y`, and `z` the flow moves.

        sigma:
            The Prandtl number.

        rho:
            The Rayleigh number relative to its critical value.

        beta:
            The geometric factor.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8 / 3,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.sigma = sigma
        self.rho = rho
        self.beta = beta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the three values of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, t = context, context.get_value('time')
        x, y, z = s.get_value(f'{self.target}.x'), s.get_value(f'{self.target}.y'), s.get_value(f'{self.target}.z')
        self.laws_ = [
            DynamicLaw(target=x.diff(t), rate=s.get_value('sigma') * (y - x)),
            DynamicLaw(target=y.diff(t), rate=x * (s.get_value('rho') - z) - y),
            DynamicLaw(target=z.diff(t), rate=x * y - s.get_value('beta') * z),
        ]


class DriveInteraction(Interaction):
    """Drive of a state of the target by a state of the source, `x_t' += k x_s`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        source:
            The path of the element that drives.

        target:
            The path of the element that is driven.

        read:
            The name of the state of the source that drives.

        write:
            The name of the state of the target whose rate the drive adds to.

        k:
            The strength of the drive.
    """

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        read: str = 'x2',
        write: str = 'y',
        k: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.read = read
        self.write = write
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate `k x_s` of the state of the target.

        Args:
            context:
                The namespace of the source, the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        x = getattr(context.get_value(self.target), self.write)
        self.laws_ = [
            DynamicLaw(
                target=x.diff(context.get_value('time')),
                rate=context.get_value('k') * getattr(context.get_value(self.source), self.read),
            ),
        ]


class RosslerDrivenLorenzSystem(BaseSystem):
    """A chaotic Rössler system that drives a Lorenz-63 system.

    The drive acts through the second variable.

    The drive follows `p x1' = -x2 - x3`, `p x2' = x1 + 0.2 x2`, `p x3' = 0.2 + x3 (x1 - 5.7)`, with the time scale `p =
    1 / 6` that brings it close to the Lorenz system, and the response follows `y1' = 10 (y2 - y1)`, `y2' = 28 y1 - y2 -
    y1 y3 + k x2`, `y3' = y1 y2 - 2.666 y3`. The two systems have nothing in common, yet for a coupling above `k ≈ 6.66`
    the response forgets its initial state and becomes a function of the state of the drive, generalized
    synchronization. With `auxiliary`, a second copy of the response from another initial state receives the same drive,
    and the two copies converge to each other exactly when generalized synchronization holds, the auxiliary system
    method. The system has the drive `drive.x1`, `drive.x2`, `drive.x3`, the response `response.x`, `response.y`,
    `response.z`, and with `auxiliary` the copy `auxiliary.x`, `auxiliary.y`, `auxiliary.z`.

    Args:
        k:
            The strength of the coupling.

        auxiliary:
            Whether a second copy of the response, `auxiliary`, receives the drive too.

        p:
            The time scale of the drive.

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
        - Rulkov et al. 1995
        - Abarbanel, Rulkov, and Sushchik 1996
        - Datseris and Parlitz 2022
    """

    _topics = ('chaos', 'generalized synchronization', 'drive-response', 'ode')

    def __init__(
        self,
        *,
        k: float = 8.0,
        auxiliary: bool = True,
        p: float = 1 / 6,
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
        self.k = k
        self.auxiliary = auxiliary
        self.p = p

    def _build_system(self) -> System:
        """Return the system of a chaotic Rössler system that drives a Lorenz-63 system."""
        responses = [Element('response', values={'x': 1.0, 'y': 1.0, 'z': 1.0})]
        if self.auxiliary:
            responses.append(Element('auxiliary', values={'x': -5.0, 'y': 3.0, 'z': 20.0}))
        interactions: list[Interaction] = [RosslerFlowInteraction('drive_flow', target='drive', p=self.p)]
        for response in responses:
            interactions.append(LorenzFlowInteraction(f'{response.label}_flow', target=response.label, beta=2.666))
            interactions.append(
                DriveInteraction(f'coupling_{response.label}', source='drive', target=response.label, k=self.k),
            )
        return System(
            self.label,
            components=[RosslerOscillatorElement('drive', x1=1.0, x2=0.0, x3=0.0), *responses, *interactions],
        )


SYSTEM = 'rossler_driven_lorenz'

system = RosslerDrivenLorenzSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
simulation = system.prepare().simulate(horizon=np.arange(251) * 0.4, observers=[observer])

# %%
# Auxiliary system method
# -----------------------
# The distance between the two copies of the response, averaged over the second half of the run, should fall to zero
# above the critical coupling, dashed, and stay of the size of the attractor below it.

couplings = np.linspace(0.0, 12.0, 7)
errors = []
for k in couplings:
    trajectory = RosslerDrivenLorenzSystem(k=k).prepare().simulate(horizon=np.arange(2001) * 0.05)
    squares = [
        (np.ravel(trajectory.get_values(f'response.{name}')) - np.ravel(trajectory.get_values(f'auxiliary.{name}')))
        ** 2
        for name in 'xyz'
    ]
    errors.append(np.sqrt(sum(squares))[len(squares[0]) // 2 :].mean())
fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(couplings, np.maximum(errors, 1e-12), 'o-')
ax.axvline(6.66, linestyle='--', color='black')
ax.set_xlabel('coupling k')
ax.set_ylabel('mean distance of the two responses')
ax.set_title('Generalized synchronization')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the two Lorenz copies driven by the Rössler system
# converge for `k = 8` and not for `k = 2`.

check_system(RosslerDrivenLorenzSystem())
errors = []
for k in (2.0, 8.0):
    run = RosslerDrivenLorenzSystem(k=k).prepare().simulate(horizon=np.arange(10001) * 0.01)
    squares = [
        (np.ravel(run.get_values(f'response.{name}')) - np.ravel(run.get_values(f'auxiliary.{name}'))) ** 2
        for name in 'xyz'
    ]
    errors.append(np.sqrt(sum(squares))[-2000:].mean())
assert errors[0] > 5
assert errors[1] < 1e-3
