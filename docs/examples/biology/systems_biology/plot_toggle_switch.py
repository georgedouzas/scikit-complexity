"""
# Genetic toggle switch

Two genes that repress each other form a bistable switch: whichever protein starts ahead silences the other gene and
stays on, and the cell remembers that choice.
"""

# %%
# The example builds `ToggleSwitchSystem` and starts it with the first protein ahead. The observer saves every frame
# with the default blueprint, whose primary view is the time series of the mRNA and protein counts.

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from shared.biology.systems_biology_genes import RepressilatorSystem
from shared.checks import check_system
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class ToggleSwitchSystem(BaseSystem):
    """The genetic toggle switch of Gardner, Cantor, and Collins.

    Two genes repress each other.

    With steep and strong repression the switch is bistable: one gene is expressed and silences the other, and the
    initial protein counts decide which. The stochastic mode lets noise flip the switch. The system has the counts
    `gene_0.m`, `gene_0.p`, `gene_1.m`, and `gene_1.p`.

    Args:
        proteins:
            The initial protein counts of the two genes, with no mRNA.

        alpha:
            The transcription rate without repressor.

        alpha0:
            The leaky transcription rate.

        K:
            The repressor count at half repression.

        n:
            The Hill coefficient of repression.

        b:
            The translation rate per mRNA molecule.

        beta:
            The decay rate of the proteins.

        delta:
            The decay rate of mRNA.

        mode:
            The form of the laws of the reactions, `'rate'` for rate equations or `'jump'` for random events of single
            individuals.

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
        - Gardner, Cantor, and Collins 2000
        - arXiv:2111.04508
    """

    _topics = ('gene regulation', 'bistability', 'synthetic biology', 'jump process')

    def __init__(
        self,
        *,
        proteins: Sequence[float] = (60.0, 0.0),
        alpha: float = 20.0,
        alpha0: float = 0.0,
        K: float = 20.0,
        n: float = 2.0,
        b: float = 2.0,
        beta: float = 0.2,
        delta: float = 1.0,
        mode: str = 'rate',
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
        self.proteins = proteins
        self.alpha = alpha
        self.alpha0 = alpha0
        self.K = K
        self.n = n
        self.b = b
        self.beta = beta
        self.delta = delta
        self.mode = mode

    def _build_system(self) -> System:
        """Return the system of the genetic toggle switch of Gardner."""
        mode = self.mode
        expression = {'b': self.b, 'beta': self.beta, 'delta': self.delta}
        repression = {'alpha': self.alpha, 'alpha0': self.alpha0, 'K': self.K, 'n': self.n}
        return RepressilatorSystem._get_circuit(
            self.proteins,
            [(1, 0), (0, 1)],
            expression,
            repression,
            mode,
            label=self.label,
        )


SYSTEM = 'toggle_switch'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    ToggleSwitchSystem(proteins=(60.0, 0.0)).prepare().simulate(horizon=np.arange(201) * 0.5, observers=[observer])
)

# %%
# Two basins of attraction
# ------------------------
# Started from a grid of initial protein counts, every run should end with one gene on and the other off, and the
# diagonal where both start equal should separate the two outcomes.

grid = np.linspace(0, 120, 9)
fig, ax = plt.subplots(figsize=(6, 5))
for first in grid:
    for second in grid:
        trajectory = ToggleSwitchSystem(proteins=(first, second)).prepare().simulate(horizon=np.arange(201) * 0.5)
        winner = (
            'tab:blue'
            if trajectory.get_values('gene_0.p')[-1] > trajectory.get_values('gene_1.p')[-1]
            else 'tab:orange'
        )
        ax.plot(
            trajectory.get_values('gene_0.p'),
            trajectory.get_values('gene_1.p'),
            color=winner,
            linewidth=0.6,
            alpha=0.7,
        )
ax.plot([0, 120], [0, 120], ':', color='black', label='equal start')
ax.set_xlabel('protein 0')
ax.set_ylabel('protein 1')
ax.set_title('Blue: gene 0 wins; orange: gene 1 wins')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the switch remembers its initial state.

check_system(ToggleSwitchSystem(proteins=(60.0, 0.0)))

# The toggle switch settles to opposite states from opposite initial conditions.
finals = []
for proteins in ((60.0, 0.0), (0.0, 60.0)):
    state = ToggleSwitchSystem(proteins=proteins).prepare().simulate(horizon=np.arange(101.0))
    finals.append((state.get_values('gene_0.p')[-1], state.get_values('gene_1.p')[-1]))
(first_high, first_low), (second_low, second_high) = finals
assert first_high > 10 * first_low
assert second_high > 10 * second_low
