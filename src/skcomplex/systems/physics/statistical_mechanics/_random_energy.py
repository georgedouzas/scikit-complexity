"""The random energy system, an exact Boltzmann sum over quenched random energies."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import ConstraintLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role, check_random_state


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

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import BoltzmannAverageElement
        >>> BoltzmannAverageElement('ensemble').entropy
        0.0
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

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import EnergyLevelElement
        >>> EnergyLevelElement('levels', n_members=4).n_members
        4
    """

    _visual = ('histograms', {'color_by': 'energy'})

    def __init__(self, label: str, *, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)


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

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import BoltzmannSumInteraction
        >>> BoltzmannSumInteraction('sums', target='ensemble', levels='levels', temperature=0.5).temperature
        0.5
    """

    _law_classes = (ConstraintLaw,)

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
                The namespace of the target, the levels, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        weight = -s.energy / s.temperature
        log_partition = reduction(weight, kind='logsumexp', over=s.levels)
        energy = reduction(s.energy * exp(weight - log_partition), over=s.levels)
        entropy = (s.target.log_partition + s.target.energy / s.temperature) / s.n_spins
        self.laws_ = [
            ConstraintLaw(s.target.log_partition == log_partition, target=s.target.log_partition),
            ConstraintLaw(s.target.energy == energy, target=s.target.energy),
            ConstraintLaw(s.target.entropy == entropy, target=s.target.entropy),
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

    Examples:
        >>> from skcomplex.systems.physics.statistical_mechanics import RandomEnergySystem
        >>> trajectory = RandomEnergySystem(n_spins=12, temperature=2.0).prepare().simulate(horizon=1.0)
        >>> bool(abs(trajectory.get_values('ensemble.entropy')[0] - (np.log(2) - 1 / 16)) < 0.05)
        True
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
        return System(self.label, elements=[levels, BoltzmannAverageElement('ensemble')], interactions=[sums])
