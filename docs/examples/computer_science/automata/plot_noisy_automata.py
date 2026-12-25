"""
# Noisy elementary automaton

Rule 18 orders a random line into domains of a periodic pattern, separated by defects that wander like random walkers
and annihilate in pairs, so the defects thin out without end. Flipping a small share of the outputs at random creates
new defects as fast as they annihilate, and their density levels off at a value set by the noise.
"""

# %%
# The line has 200 cells, half of them alive at random, and rule 18 runs for 200 generations with a share 0.01 of
# flipped outputs. The space-time view stacks the generations from top to bottom.

import itertools
from collections.abc import Callable, Mapping, Sequence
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
from skcomplex.types import Array, Observable, Role, check_random_state

ELEMENTARY = Neighborhood('lattice', {'offsets': ((-1,), (0,), (1,))})


class NoisyRuleInteraction(Interaction):
    """Elementary rule of a line of cells whose outputs are flipped at random.

    Every cell takes the output of the elementary rule of its Wolfram number, and a uniform draw below `noise` flips
    it. Without noise it is the elementary automaton, and at noise 1/2 every cell is a fair coin.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `alive` the rule updates.

        rule:
            The Wolfram number from 0 to 255.

        noise:
            The probability that the output of a cell is flipped in a step.
    """

    def __init__(self, label: str, *, target: Role = 'cells', rule: int = 18, noise: float = 0.01) -> None:
        super().__init__(label)
        self.target = target
        self.rule = rule
        self.noise = noise

    def _get_function(self) -> Callable[..., Array]:
        """Return the elementary rule whose output a uniform draw below the noise flips."""
        mapping = Wolfram(self.rule).get_table()
        outputs = np.array(
            [mapping[(left, center, right)] for left, center, right in itertools.product((0, 1), repeat=3)],
        )
        noise = self.noise

        def noisy(left: Array, center: Array, right: Array, *, random: Array, **kwargs: object) -> Array:
            output = outputs[(4 * left + 2 * center + right).astype(int)]
            return np.where(random < noise, 1 - output, output).astype(float)

        return noisy

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noisy local rule of the cells as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        alive = context.target.alive
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=alive,
                update=self._get_function(),
                update_params={'neighborhood': ELEMENTARY, 'stochastic': True},
                label=self.label,
            ),
        ]


class NoisyAutomataSystem(BaseSystem):
    """An elementary cellular automaton whose outputs are flipped at random.

    The outputs are flipped with a small probability. The system has the cells `cells.alive`.

    Args:
        rule:
            The Wolfram number from 0 to 255.

        noise:
            The probability that a cell's output is flipped in a step.

        n_cells:
            The number of cells of the ring.

        density:
            The probability that a cell starts alive.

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
        - Lindgren 2024
    """

    _topics = ('lattice', 'elementary', 'noise', 'stochastic')

    def __init__(
        self,
        *,
        rule: int = 18,
        noise: float = 0.01,
        n_cells: int = 101,
        density: float = 0.5,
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
        self.noise = noise
        self.n_cells = n_cells
        self.density = density

    def _build_system(self) -> System:
        """Return the system of a ring of random cells and their noisy rule."""
        values = (check_random_state(self.random_state).random(self.n_cells) < self.density).astype(float)
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=values, space=LatticeSpace(self.n_cells))],
            interactions=[NoisyRuleInteraction('rule', target='cells', rule=self.rule, noise=self.noise)],
        )


SYSTEM = 'noisy_automata'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NoisyAutomataSystem(rule=18, noise=0.01, n_cells=200, random_state=0)
    .set_params(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=200)
)

# %%
# Annihilating defects
# --------------------
# In the ordered phase of rule 18 live cells are never neighbours, so pairs of adjacent live cells mark the defects.
# Without noise their density should decay as `t^(-1/2)`, as for random walkers that annihilate on contact. With
# noise it should follow the same decay at first and then level off, higher for more noise.

fig, ax = plt.subplots(figsize=(6, 4.5))
for noise in (0.0, 0.001, 0.01):
    run = (
        NoisyAutomataSystem(rule=18, noise=noise, n_cells=2000, random_state=0)
        .set_params(random_state=0)
        .prepare()
        .simulate(horizon=1000)
    )
    alive = run.get_lattice('cells.alive')
    defects = (alive[:, :-1] * alive[:, 1:]).mean(axis=1)
    ax.loglog(run.times[1:], defects[1:], label=f'noise {noise}')
times = np.array([3, 1000])
ax.loglog(times, 0.03 * (times / 3) ** -0.5, 'k--', label=r'$t^{-1/2}$')
ax.set_xlabel('generation t')
ax.set_ylabel('density of adjacent live pairs')
ax.set_title('Defects annihilate; noise keeps creating them')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, it follows its elementary rule without noise, and at noise
# 1/2 it is a coin flip.


def _run(system, until, dt=1, random_state=0):
    """Return the trajectory of a system run with a frame duration, seeding it when it holds no seed."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


def _elementary(cells, rule, steps):
    """Return the rows of an elementary automaton on a ring, from its Wolfram number."""
    rows = [np.asarray(cells, dtype=int)]
    for _ in range(steps):
        row = rows[-1]
        rows.append((rule >> (4 * np.roll(row, 1) + 2 * row + np.roll(row, -1))) & 1)
    return np.array(rows, dtype=float)


check_system(NoisyAutomataSystem(rule=18, noise=0.01, n_cells=200, random_state=0))

noiseless = _run(NoisyAutomataSystem(rule=18, noise=0.0, random_state=0), 20).get_values('cells.alive')
np.testing.assert_array_equal(noiseless, _elementary(noiseless[0], 18, 20))
random = _run(NoisyAutomataSystem(rule=18, noise=0.5, n_cells=201, random_state=0), 50).get_values('cells.alive')[1:]
assert abs(random.mean() - 0.5) <= 0.02
assert 0 < random.mean(axis=1).std() < 0.1
