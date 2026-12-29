"""
# Winner-take-all

Units that grow on their input and inhibit each other compete until a single one remains: with strong inhibition the
unit with the largest input wins and settles at an activity equal to its input, and all the others fall silent.
"""

# %%
# The example builds `WinnersTakeAllSystem` with five units whose inputs differ by at most 20% and the inhibition
# `beta = 2`. The observer saves every frame with the default blueprint, whose primary view is the time series of the
# activities.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role


class RateUnitElement(Element):
    """Neural unit of a competitive network, whose activity grows with its input and saturates.

    A `SaturatingGrowthInteraction` grows it as `tau x' = x (I - x)`, with its input `I` and time constant `tau`.

    Args:
        label:
            The label of the unit.

        x:
            The initial activity.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
    ) -> None:
        super().__init__(label)
        self.x = x


class SaturatingGrowthInteraction(Interaction):
    """Self-limited growth of the activity of a neural unit, `tau x' = x (I - x)`.

    The input `I` and the time constant `tau` are constants of the interaction.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the unit.

        I:
            The input of the unit.

        tau:
            The time constant of the growth.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        I: float = 1.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.I = I
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the self-limited growth of the activity.

        Args:
            context:
                The namespace of the unit.
        """
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=x, rate=x * (context.get_value('I') - x) / context.get_value('tau')),
        ]


class MutualInhibitionInteraction(Interaction):
    """Inhibition of every unit by the summed activity of all the other units.

    The inhibition is `-beta x_i sum_{j != i} x_j / tau`.

    It is the coupling of separate units to each other, with the term `-beta x_i x_j / tau` of every other unit `j`.

    Args:
        label:
            The label of the interaction.

        units:
            The paths of the units.

        beta:
            The strength of the inhibition.

        tau:
            The time constant of the units.
    """

    def __init__(
        self,
        label: str,
        *,
        units: tuple[Role, ...],
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.units = units
        self.beta = beta
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the inhibition of every unit by the other units, term by term.

        Args:
            context:
                The namespace of the units.
        """
        super()._prepare(context)
        laws: list[DynamicLaw] = []
        beta, tau = context.get_value('beta'), context.get_value('tau')
        values = [context.get_value(f'{unit}.x') for unit in self.units]
        for index, value in enumerate(values):
            parts = [SR(1) * (-beta * value * other / tau) for place, other in enumerate(values) if place != index]
            laws.append(DynamicLaw(target=value, rate=sum(parts[1:], parts[0])))
        self.laws_ = laws


class WinnersTakeAllSystem(BaseSystem):
    """A winner-take-all network of units.

    The units have self-limited growth and mutual inhibition.

    Unit `i` follows `tau x_i' = x_i (I_i - x_i - beta sum_{j != i} x_j)`, the competitive network of Fukai and Tanaka.
    One inhibition interaction binds every unit as an element set and reads the total activity of the set, so the
    network holds one interaction whatever the number of units. When the inhibition `beta` exceeds 1, only the unit with
    the largest input stays active, at activity `I_max`. When it is below 1, several winners share the activity. The
    winners-take-all network of Gros (2015, section 10.4), with reservoir variables and clique encoding, is a different
    model. The system has the activities `unit_<i>.x`.

    Args:
        inputs:
            The input of every unit.

        beta:
            The strength of the mutual inhibition.

        tau:
            The time constant of the units.

        x:
            The initial activity of every unit.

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
        - Fukai and Tanaka 1997
    """

    _topics = ('neural network', 'competition', 'winner-take-all')

    def __init__(
        self,
        *,
        inputs: Sequence[float] = (1.0, 1.1, 0.9, 1.05, 0.95),
        beta: float = 2.0,
        tau: float = 1.0,
        x: float = 0.1,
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
        self.inputs = inputs
        self.beta = beta
        self.tau = tau
        self.x = x

    def _build_system(self) -> System:
        """Return the system of a winner-take-all network of units."""
        units = [RateUnitElement(f'unit_{index}', x=self.x) for index in range(len(self.inputs))]
        growth = [
            SaturatingGrowthInteraction(f'growth_{unit.label}', target=unit.label, I=value, tau=self.tau)
            for unit, value in zip(units, self.inputs, strict=True)
        ]
        inhibition = MutualInhibitionInteraction(
            'inhibition',
            units=tuple(unit.label for unit in units),
            beta=self.beta,
            tau=self.tau,
        )
        return System(self.label, components=[*units, *growth, inhibition])


SYSTEM = 'winners_take_all'

inputs = (1.0, 1.1, 0.9, 1.05, 0.95)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    WinnersTakeAllSystem(inputs=inputs, beta=2.0).prepare().simulate(horizon=np.arange(201) * 0.2, observers=[observer])
)

# %%
# One winner or several
# ---------------------
# Above `beta = 1` only the unit with the largest input, 1.1, should stay active, at activity 1.1. Below it, several
# units should share the activity.

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, beta in zip(axes, [2.0, 0.5], strict=True):
    trajectory = WinnersTakeAllSystem(inputs=inputs, beta=beta).prepare().simulate(horizon=np.arange(201) * 0.2)
    for unit, value in enumerate(inputs):
        ax.plot(trajectory.times, trajectory.get_values(f'unit_{unit}.x'), label=f'input {value}')
    ax.set_xlabel('time')
    ax.set_title(f'beta = {beta}')
axes[0].axhline(max(inputs), color='black', linestyle=':', label='largest input')
axes[0].set_ylabel('activity')
axes[0].legend()
fig.suptitle('Strong inhibition leaves one winner, weak inhibition several')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the network has one inhibition reading the total, strong
# inhibition leaves only the unit with the largest input, and weak inhibition several.

check_system(WinnersTakeAllSystem(inputs=inputs, beta=2.0))

for test_inputs in ((1.0, 1.1, 0.9), (1.0, 1.1, 0.9, 1.05, 0.95)):
    interactions = WinnersTakeAllSystem(inputs=test_inputs).prepare().system_.components
    assert [type(interaction) for interaction in interactions].count(MutualInhibitionInteraction) == 1
state = WinnersTakeAllSystem(beta=2.0).prepare().system_.simulate(horizon=np.arange(201.0)).states[-1]
assert np.argmax(state) == 1
assert abs(state[1] - 1.1) < 1e-3
assert np.sort(state)[-2] < 1e-3

test_inputs = (1.0, 1.1, 0.9)
strong = WinnersTakeAllSystem(inputs=test_inputs, beta=2.0).prepare().system_.simulate(horizon=np.arange(81.0))
weak = WinnersTakeAllSystem(inputs=test_inputs, beta=0.5).prepare().system_.simulate(horizon=np.arange(81.0))
strong, weak = strong.states[-1], weak.states[-1]
assert np.argmax(strong) == 1
assert abs(strong[1] - 1.1) < 1e-3 * 1.1
assert np.sort(strong)[-2] < 1e-3
assert np.all(weak > 0.1)
