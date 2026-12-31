"""
# Yeast cell cycle

Eleven proteins of budding yeast, each switched on or off by the proteins that activate and inhibit it, run through
the phases of the cell cycle in order once the cell-size signal Cln3 appears: G1, the start of DNA synthesis, mitosis,
and back to the stationary G1 state.
"""

# %%
# The example builds `YeastCellCycleSystem` in the G1 state with Cln3 on. The observer saves every step with the default
# blueprint, whose primary view is the time series of the protein values.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR

from shared.biology.networks import BooleanNodeElement
from shared.checks import check_system
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import where
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Observable

YEAST_NODES = ('Cln3', 'MBF', 'SBF', 'Cln1_2', 'Cdh1', 'Swi5', 'Cdc20', 'Clb5_6', 'Sic1', 'Clb1_2', 'Mcm1')


YEAST_INPUTS = {
    'Cln3': (),
    'MBF': (('Cln3', 1), ('Clb1_2', -1)),
    'SBF': (('Cln3', 1), ('Clb1_2', -1)),
    'Cln1_2': (('SBF', 1),),
    'Cdh1': (('Cln1_2', -1), ('Clb5_6', -1), ('Clb1_2', -1), ('Cdc20', 1)),
    'Swi5': (('Clb1_2', -1), ('Mcm1', 1), ('Cdc20', 1)),
    'Cdc20': (('Clb1_2', 1), ('Mcm1', 1)),
    'Clb5_6': (('MBF', 1), ('Cdc20', -1), ('Sic1', -1)),
    'Sic1': (('Cln1_2', -1), ('Clb5_6', -1), ('Clb1_2', -1), ('Cdc20', 1), ('Swi5', 1)),
    'Clb1_2': (('Clb5_6', 1), ('Mcm1', 1), ('Cdc20', -1), ('Cdh1', -1), ('Sic1', -1)),
    'Mcm1': (('Clb5_6', 1), ('Clb1_2', 1)),
}


YEAST_DECAYING = ('Cln3', 'Cln1_2', 'Swi5', 'Cdc20', 'Mcm1')


YEAST_START = ('Cln3', 'Cdh1', 'Sic1')


class ThresholdFunctionInteraction(Interaction):
    """Synchronous update of a node by the sign of the weighted sum of its active inputs.

    The update follows Li et al.

    The node turns on when the sum `w_0 x_0 + w_1 x_1 + ...` over its inputs is positive and off when it is negative.
    When the sum is zero, a node that decays turns off and any other node keeps its value.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the updated node.

        inputs:
            The paths of the input nodes.

        weights:
            The weight of every input, positive for activation and negative for inhibition.

        decays:
            Whether the node turns off without net input.
    """

    def __init__(
        self,
        label: str,
        *,
        target: str,
        inputs: tuple[str, ...],
        weights: Sequence[float] = (),
        decays: bool = False,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.inputs = inputs
        self.weights = weights
        self.decays = decays

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next value of a node from its weighted input.

        The value is 1 for a positive weighted input, 0 for a negative one, and the held or decayed value for none.

        Args:
            context:
                The namespace of the node and its inputs.
        """
        super()._prepare(context)
        weights = context.get_value('weights') if self.inputs else ()
        values = [context.get_value(f'{item}.x') for item in self.inputs]
        total = sum((weight * value for weight, value in zip(weights, values, strict=True)), start=SR(0))
        value = context.get_value(f'{self.target}.x')
        unchanged = 0 if self.decays else value
        self.laws_: list[DynamicLaw] = [
            DynamicLaw(target=value, update=where(total > 0, 1, where(total < 0, 0, unchanged))),
        ]


class YeastCellCycleSystem(BaseSystem):
    """The Boolean network of the budding yeast cell cycle of Li et al.

    It holds eleven proteins and their regulation.

    Every protein turns on or off with the sign of the summed activations and inhibitions by the active proteins, and
    the proteins Cln3, Cln1,2, Swi5, Cdc20, and Mcm1 decay without input. Started from the G1 state with Cln3 on, the
    cell size signal, the network runs through the phases of the cycle into the stationary G1 state. The system has the
    values `<protein>.x`.

    Args:
        active:
            The proteins that are on at the start, among `Cln3`, `MBF`, `SBF`, `Cln1_2`, `Cdh1`, `Swi5`, `Cdc20`,
            `Clb5_6`, `Sic1`, `Clb1_2`, and `Mcm1`.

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
        - Li et al. 2004
        - Gros 2015
    """

    _topics = ('boolean network', 'gene regulation', 'discrete map', 'cell cycle')

    def __init__(
        self,
        *,
        active: Sequence[str] = YEAST_START,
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
        self.active = active

    def _build_system(self) -> System:
        """Return the system of the Boolean network of the yeast cell cycle of Li et al."""
        nodes = [BooleanNodeElement(name, x=int(name in self.active)) for name in YEAST_NODES]
        functions = [
            ThresholdFunctionInteraction(
                f'regulation_{name}',
                target=name,
                inputs=tuple(source for source, _ in YEAST_INPUTS[name]),
                weights=[float(weight) for _, weight in YEAST_INPUTS[name]],
                decays=name in YEAST_DECAYING,
            )
            for name in YEAST_NODES
        ]
        return System(self.label, components=[*nodes, *functions])


SYSTEM = 'yeast_cell_cycle'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = YeastCellCycleSystem().prepare().simulate(horizon=np.arange(16), observers=[observer])

# %%
# The sequence of the cycle
# -------------------------
# Li et al. found that the network passes through the states of the biological cycle in order: the SBF and MBF
# transcription factors, the G1 cyclins Cln1,2, the S-phase cyclins Clb5,6, the mitotic cyclins Clb1,2 with Mcm1,
# then Cdc20 and Swi5, ending with Cdh1 and Sic1 on, the stationary G1 state.

proteins = ['Cln3', 'MBF', 'SBF', 'Cln1_2', 'Cdh1', 'Swi5', 'Cdc20', 'Clb5_6', 'Sic1', 'Clb1_2', 'Mcm1']
states = np.column_stack([trajectory.get_values(f'{protein}.x') for protein in proteins])
changes = np.nonzero(np.any(states[1:] != states[:-1], axis=1))[0]
settled = changes[-1] + 1
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.imshow(states.T, aspect='auto', cmap='Greens', interpolation='nearest')
ax.set_yticks(range(len(proteins)), proteins)
ax.set_xlabel('step')
ax.set_ylabel('protein')
ax.axvline(settled - 0.5, color='tab:red', label='stationary G1 state')
ax.legend(loc='upper right')
ax.set_title(f'The proteins switch in the order of the cycle and stay at G1 from step {settled}')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and it follows the recorded trajectory back to G1.

YEAST_RECORDED = (
    '10001000100',
    '01101000100',
    '01111000100',
    '01110000000',
    '01110001000',
    '01110001011',
    '00010011011',
    '00000110011',
    '00000110111',
    '00000110101',
    '00001110100',
    '00001100100',
    *('00001000100',) * 4,
)


check_system(YeastCellCycleSystem())

# The yeast network on one label argument of several labels per node runs as the five-argument version recorded before.
states = YeastCellCycleSystem().prepare().simulate(horizon=np.arange(16.0)).states
assert [''.join(str(int(value)) for value in row) for row in states] == list(YEAST_RECORDED)

# The yeast network passes through the M phase and ends in the stationary G1 state.
trajectory = YeastCellCycleSystem().prepare().system_.simulate(horizon=np.arange(16.0))
names = trajectory.problem.states.names
active = [[name for name, value in zip(names, row, strict=True) if value] for row in trajectory.states]
assert any('Clb1_2.x' in names for names in active)
assert active[-1] == active[-2] == ['Cdh1.x', 'Sic1.x']
