"""
# Elementary cellular automaton

From a single live cell, rule 30 grows a triangle whose left edge is regular and whose interior is a disordered mix of
triangles of every size: a one-dimensional rule of three neighbours that produces apparent randomness.
"""

# %%
# The line has 201 cells and starts with one live cell in the middle, and rule 30 runs for 100 generations, so the
# pattern never reaches the edges. The space-time view stacks the generations from top to bottom.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np

from shared.checks import check_system
from shared.computer_science.automata import BinaryCellElement, Wolfram
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

ELEMENTARY = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})


class ElementaryRuleInteraction(Interaction):
    """Elementary rule of a line of cells, given by its Wolfram number.

    Every cell reads itself and its two neighbours, which make one of eight patterns, and the bit of the Wolfram number
    at the place of that pattern gives its next value. Rule 30 looks random, and rule 90 draws Pascal's triangle
    modulo 2.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the rule updates.

        rule:
            The Wolfram number from 0 to 255.
    """

    def __init__(self, label: str, *, target: Role = 'cells', rule: int = 30) -> None:
        super().__init__(label)
        self.target = target
        self.rule = rule

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the local rule of the cells as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        alive = context.target.alive
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=alive,
                update=Wolfram(self.rule),
                update_params={'neighborhood': ELEMENTARY},
                label=self.label,
            ),
        ]


class ElementaryAutomatonSystem(BaseSystem):
    """An elementary cellular automaton by its Wolfram number.

    By default it starts from a single live cell. The system has the cells `cells.alive`.

    Args:
        rule:
            The Wolfram number from 0 to 255.

        n_cells:
            The number of cells of the ring.

        initial:
            The initial cells, or `None` for a single live cell in the middle.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
        - Wolfram 1983
        - Charbonneau 2017
    """

    _topics = ('lattice', 'elementary', 'chaos')

    def __init__(
        self,
        *,
        rule: int = 30,
        n_cells: int = 101,
        initial: Sequence[float] | None = None,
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
        self.rule = rule
        self.n_cells = n_cells
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of a ring of cells and its elementary rule."""
        values = np.zeros(self.n_cells) if self.initial is None else np.asarray(self.initial, dtype=float)
        if self.initial is None:
            values[self.n_cells // 2] = 1.0
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=values, space=LatticeSpace(self.n_cells))],
            interactions=[ElementaryRuleInteraction('rule', target='cells', rule=self.rule)],
        )


SYSTEM = 'elementary_automaton'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    ElementaryAutomatonSystem(rule=30, n_cells=201).prepare().simulate(horizon=np.arange(101), observers=[observer])
)

# %%
# Regular and random rules
# ------------------------
# Rule 90 adds its two neighbours modulo 2, so from one cell it draws Pascal's triangle modulo 2, and its number of
# live cells at generation `t` should be exactly `2^b(t)`, with `b(t)` the number of ones in the binary digits of `t`.
# Rule 30 should instead fill its triangle with a density of live cells near 1/2.

rule30 = trajectory.get_lattice('cells.alive')
rule90 = (
    ElementaryAutomatonSystem(rule=90, n_cells=201)
    .prepare()
    .simulate(horizon=np.arange(101))
    .get_lattice('cells.alive')
)
generations = np.arange(rule90.shape[0])
fig, (counts, density) = plt.subplots(1, 2, figsize=(11, 4))
counts.semilogy(generations, rule90.sum(axis=1), 'o', markersize=3, label='rule 90, simulated')
counts.semilogy(
    generations,
    [2 ** bin(t).count('1') for t in generations],
    color='black',
    linewidth=0.8,
    label='$2^{b(t)}$',
)
counts.set_xlabel('generation t')
counts.set_ylabel('live cells')
counts.set_title('Rule 90: Pascal triangle modulo 2')
counts.legend()
density.plot(generations[1:], rule30.sum(axis=1)[1:] / (2 * generations[1:] + 1), label='rule 30')
density.axhline(0.5, color='black', linestyle=':', label='1/2')
density.set_ylim(0, 1)
density.set_xlabel('generation t')
density.set_ylabel('live share of the light cone')
density.set_title('Rule 30 fills its triangle at random')
density.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and rule 90 from a single live cell draws Pascal's triangle
# modulo 2.

check_system(ElementaryAutomatonSystem(rule=30, n_cells=201))

rows = ElementaryAutomatonSystem(rule=90, n_cells=7).prepare().simulate(horizon=2).get_values('cells.alive')
assert rows[-1].astype(int).tolist() == [0, 1, 0, 0, 0, 1, 0]
