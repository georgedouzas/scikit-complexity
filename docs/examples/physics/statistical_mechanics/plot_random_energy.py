"""
# Random energy

The `2^N` energies of the random energy system are independent Gaussians of variance `N / 2`. Its Boltzmann sum is
exact: the entropy per spin follows `ln 2 - 1 / (4 T^2)` above the glass temperature `T_g = 1 / (2 sqrt(ln 2))`, and
below it the weight freezes on the lowest levels, so the entropy falls to zero.
"""

# %%
# The system sums over 4096 levels in one static frame, with the log partition function reduced in log space.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.components.laws import StaticLaw
from skcomplex.components.laws.utils import reduction
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.experiments import sweep
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, PerMember, Role, check_random_state


class BoltzmannAverageElement(Element):
    """Log partition function, mean energy, and entropy per spin of a group of levels.

    Args:
        label:
            The label of the element.

        log_partition:
            The initial guess of the log partition function, which the equations replace.

        energy:
            The initial guess of the mean energy, which the equations replace.

        entropy:
            The initial guess of the entropy per spin, which the equations replace.
    """

    def __init__(
        self,
        label: str,
        log_partition: float = 0.0,
        energy: float = 0.0,
        entropy: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.log_partition = log_partition
        self.energy = energy
        self.entropy = entropy


class EnergyLevelElement(Element):
    """Energy level of a configuration, whose fixed energy a `BoltzmannSumInteraction` holds.

    Args:
        label:
            The label of the level or the group.

        n_members:
            The number of levels, or `None` for one.
    """

    _visual = ('histograms', {'color_by': 'energy'})

    def __init__(self, label: str, *, n_members: int | None = None) -> None:
        super().__init__(label)
        self.n_members = n_members


class BoltzmannSumInteraction(Interaction):
    """Boltzmann sums over a group of levels.

    The sums give the log partition function, mean energy, and entropy per spin.

    The log partition function is `ln Z = log sum_j exp(-E_j / T)`, the mean energy is
    `U = sum_j E_j exp(-E_j / T - ln Z)`, and the entropy per spin is `(ln Z + U / T) / N`. The sums reduce in log
    space, so they do not overflow at any temperature.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element that holds the averages.

        levels:
            The path of the group of levels.

        temperature:
            The temperature.

        n_spins:
            The number of spins the entropy is divided by.

        energy:
            The quenched energy `E_j` of every level, or one number for all.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        levels: Role,
        temperature: Annotated[float, RealSet.open(0, oo)] = 1.0,
        n_spins: Annotated[float, RealSet.open(0, oo)] = 1.0,
        energy: Annotated[npt.ArrayLike, PerMember('levels')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.levels = levels
        self.temperature = temperature
        self.n_spins = n_spins
        self.energy = energy

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the equations of the log partition function, the mean energy, and the entropy per spin.

        Args:
            context:
                The namespace of the target, the levels, the time `t`, and the constants.
        """
        super()._prepare(context)
        s = context
        weight = -s.get_value('energy') / s.get_value('temperature')
        log_partition = reduction(weight, kind='logsumexp', over=s.get_value(self.levels))
        energy = reduction(s.get_value('energy') * exp(weight - log_partition), over=s.get_value(self.levels))
        entropy = (
            s.get_value(f'{self.target}.log_partition')
            + s.get_value(f'{self.target}.energy') / s.get_value('temperature')
        ) / s.get_value('n_spins')
        self.laws_ = [
            StaticLaw(
                constraint=s.get_value(f'{self.target}.log_partition') == log_partition,
                over=s.get_value(f'{self.target}.log_partition'),
            ),
            StaticLaw(
                constraint=s.get_value(f'{self.target}.energy') == energy,
                over=s.get_value(f'{self.target}.energy'),
            ),
            StaticLaw(
                constraint=s.get_value(f'{self.target}.entropy') == entropy,
                over=s.get_value(f'{self.target}.entropy'),
            ),
        ]


class RandomEnergySystem(BaseSystem):
    """The random energy system.

    It has `2^N` quenched Gaussian energies of variance `N / 2` at a temperature.

    The entropy per spin follows `ln 2 - 1 / (4 T^2)` above the glass temperature `T_g = 1 / (2 sqrt(ln 2))` and freezes
    below it, where the Boltzmann weight falls on the few lowest levels (Bertin 2021 §1.5.3). The energies are drawn
    from `random_state`, so a disorder average sweeps it with `sweep`. The system has the states
    `ensemble.log_partition`, `ensemble.energy`, and `ensemble.entropy`.

    Args:
        n_spins:
            The number of spins `N`.

        temperature:
            The temperature.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the energies.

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
        - Derrida 1981
        - Bertin 2021
    """

    _topics = ('disorder', 'glass transition', 'static')

    def __init__(
        self,
        *,
        n_spins: int = 10,
        temperature: float = 1.0,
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
        self.n_spins = n_spins
        self.temperature = temperature

    def _build_system(self) -> System:
        """Return the quenched levels and the Boltzmann sums over them."""
        size = 2**self.n_spins
        energies = check_random_state(self.random_state).normal(0.0, np.sqrt(self.n_spins / 2), size)
        levels = EnergyLevelElement('levels', n_members=size)
        sums = BoltzmannSumInteraction(
            'sums',
            target='ensemble',
            levels='levels',
            temperature=self.temperature,
            n_spins=float(self.n_spins),
            energy=energies,
        )
        return System(self.label, components=[levels, BoltzmannAverageElement('ensemble'), sums])


SYSTEM = 'random_energy'

system = RandomEnergySystem(n_spins=12, temperature=1.0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=1.0)

# %%
# Entropy against temperature
# ---------------------------
# The energies are quenched, so a disorder average sweeps the `random_state` of the factory as an axis of the design. A
# finite system keeps some entropy below `T_g`, and deviates from the line slightly above it.

temperatures = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5, 2.0])
seeds = list(range(5))
bounds = {'n_spins': [16], 'temperature': temperatures.tolist(), 'random_state': seeds}
scoring = {'entropy': lambda trajectory: float(trajectory.get_values('ensemble.entropy')[0])}
result = sweep(RandomEnergySystem(), bounds, scoring=scoring, horizon=1.0)
entropies = result['score_entropy']
grid = np.linspace(1 / (2 * np.sqrt(np.log(2))), 2.1, 100)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(temperatures, entropies.reshape(len(temperatures), len(seeds)).mean(axis=1), 'o', label='N = 16, 5 draws')
ax.plot(grid, np.log(2) - 1 / (4 * grid**2), color='black', label='ln 2 - 1 / (4 T^2)')
ax.axvline(grid[0], color='gray', linestyle='--', label='T_g')
ax.set_xlabel('temperature T')
ax.set_ylabel('entropy per spin')
ax.set_title('The entropy freezes at the glass temperature')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the entropy over 10 seeds follows the theory above the
# glass temperature and freezes below it.


def _ensemble(**constants):
    """Return the components of a random energy system for its model constants, as an experiment runs them."""
    return RandomEnergySystem(**constants).prepare().system_


check_system(RandomEnergySystem(n_spins=12, temperature=1.0))
temperatures = [2.0, 1.0, 0.8, 0.3]
bounds = {'n_spins': [20], 'temperature': temperatures, 'random_state': list(range(10))}
entropy = {'entropy': lambda trajectory: float(np.ravel(trajectory.get_values('ensemble.entropy')[0])[0])}
mean = (
    sweep(_ensemble, bounds, scoring=entropy, horizon=1.0)['score_entropy'].reshape(len(temperatures), 10).mean(axis=1)
)
theory = np.log(2) - 1 / (4 * np.array(temperatures[:3]) ** 2)
assert np.all(np.abs(mean[:3] - theory) < [0.02, 0.02, 0.05])
assert mean[3] < 0.1
