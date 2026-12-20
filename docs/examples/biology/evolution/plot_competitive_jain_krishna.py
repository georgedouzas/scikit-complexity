"""
# Competitive Jain-Krishna

Species with signed catalytic effects on each other compete for a fixed total population, and the least populated is
replaced every step by a random newcomer. Selection keeps the species that help each other, so the links of the
ecosystem turn from half positive to mostly positive, the emergence of cooperation.
"""

# %%
# The example builds `CompetitiveJainKrishnaSystem` with fifty species, and the observer saves every other step with the
# default blueprint, whose primary view is the count of species.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state


class CompetingSpeciesView(AgentViewProtocol, Protocol):
    """View of a competing species, with its states as attributes.

    The rules of `CompetingSpeciesElement` read them with checked types.
    """

    x: float
    links: Array


class CompetingSpeciesElement(Element):
    """Species of the competitive Jain-Krishna model.

    It holds a relative population and the signed effects of all species on it.

    The links are the row of the interaction matrix of the species, `M_ij` for every species `j`, between -1 and 1, with
    the degradation `M_ii` between -1 and 0 on the diagonal.

    Args:
        label:
            The label of the species or of the group of species.

        x:
            The relative population.

        links:
            The effects of every species on this one, one row of the interaction matrix per member.

        n_members:
            The number of species, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float | Array, RealSet.closed_open(0, oo)] = 0.0,
        links: float | Array = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x
        self.links = links


class CompetitiveSelectionInteraction(Interaction):
    """Population dynamics of signed catalytic interactions.

    The least populated species is replaced at every step.

    Between replacements the relative populations follow Eq. (5.37) of Thurner et al. (2018), `dx_i/dt = f_i` with
    `f_i = sum_j M_ij x_j - x_i phi`, where `phi = sum_jk M_jk x_k` keeps the total at one, except that a species at
    zero stays there while `f_i < 0`. The rule integrates them for the time `duration` by Euler steps of `step`, then
    replaces the least populated species, ties broken at random, by a new one whose links to and from every other
    species are drawn from `[-1, 1]` with the probability `p`, whose degradation is drawn from `[-1, 0]`, and whose
    population starts at `1 / N`.

    Args:
        label:
            The label of the interaction.

        species:
            The path of the group of species.

        p:
            The probability of every link of a new species.

        duration:
            The time of the population dynamics between replacements.

        step:
            The Euler step of the population dynamics.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        species: Role,
        p: float = 0.05,
        duration: float = 20.0,
        step: float = 0.05,
    ) -> None:
        super().__init__(label)
        self.species = species
        self.p = p
        self.duration = duration
        self.step = step

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the selection, a rule of the whole system.

        Args:
            context:
                The namespace of the system.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._select)]

    def _select(self, system: SystemView) -> None:
        """Run the population dynamics, then replace the least populated species.

        Args:
            system:
                The system.
        """
        species = cast(list[CompetingSpeciesView], system.get_agents(self.species))
        matrix = np.array([np.asarray(item.links, dtype=float) for item in species])
        populations = self._relax(matrix, np.array([item.x for item in species]))
        size = len(species)
        weakest = np.flatnonzero(populations <= populations.min() + 1e-12)
        k = int(system.random_state.choice(weakest))
        drawn = system.random_state.uniform(-1, 1, (2, size)) * (
            system.random_state.random((2, size)) < system.get_parameter('p')
        )
        matrix[k, :], matrix[:, k] = drawn[0], drawn[1]
        matrix[k, k] = -system.random_state.random()
        populations[k] = 1 / size
        populations /= populations.sum()
        for index, item in enumerate(species):
            item.x = float(populations[index])
            item.links = matrix[index]

    def _relax(self, matrix: Array, populations: Array) -> Array:
        """Return the populations after the dynamics of Eq.

        (5.37) for the time `duration`.
        """
        x = populations.copy()
        for _ in range(round(self.duration / self.step)):
            drive = matrix @ x
            f = drive - x * drive.sum()
            f[(x <= 0) & (f < 0)] = 0.0
            x = np.clip(x + self.step * f, 0.0, None)
            total = x.sum()
            x = x / total if total > 0 else np.full_like(x, 1 / x.size)
        return x


class CompetitiveJainKrishnaSystem(BaseSystem):
    """The Jain-Krishna model with signed interactions.

    Its surviving species come to cooperate.

    Every link of the interaction matrix is present with the probability `p` and drawn from `[-1, 1]`, and every species
    degrades at a rate drawn from `[-1, 0]`. The populations follow the linear catalytic dynamics with a floor at zero,
    and at every step the least populated species is replaced by a new random one. Selection keeps the species that
    catalyse each other, so once an autocatalytic set forms the links among the surviving species turn mostly positive,
    the emergence of cooperation, and diversity grows until a keystone species is lost. The system has the populations
    `x` and the rows `links` of the interaction matrix of the group `species`.

    Args:
        n_species:
            The number of species.

        p:
            The probability of every link.

        duration:
            The time of the population dynamics between replacements.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the initial matrix.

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
        - Jain and Krishna 2002
        - Thurner et al. 2018
    """

    _topics = ('autocatalytic set', 'competition', 'cooperation', 'punctuated equilibrium', 'agents')

    def __init__(
        self,
        *,
        n_species: int = 50,
        p: float = 0.05,
        duration: float = 20.0,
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
        self.n_species = n_species
        self.p = p
        self.duration = duration

    def _build_system(self) -> System:
        """Return the system of the Jain-Krishna model with signed interactions."""
        rng = check_random_state(self.random_state)
        matrix = rng.uniform(-1, 1, (self.n_species, self.n_species)) * (
            rng.random((self.n_species, self.n_species)) < self.p
        )
        np.fill_diagonal(matrix, -rng.random(self.n_species))
        species = CompetingSpeciesElement(
            'species',
            x=np.full(self.n_species, 1 / self.n_species),
            links=matrix,
            n_members=self.n_species,
        )
        selection = CompetitiveSelectionInteraction('selection', species='species', p=self.p, duration=self.duration)
        return System(self.label, elements=[species], interactions=[selection])


SYSTEM = 'competitive_jain_krishna'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=2)
trajectory = CompetitiveJainKrishnaSystem(random_state=0).prepare().simulate(horizon=400, observers=[observer])

# %%
# Emergence of cooperation
# ------------------------
# The share of positive links between distinct species should rise well above its initial value of about one half.


def positive_share(links):
    matrix = np.array(links, dtype=float)
    np.fill_diagonal(matrix, 0.0)
    return (matrix[matrix != 0] > 0).mean()


frames = range(0, 401, 5)
shares = [positive_share(trajectory.get_agents('species', frame).values['links']) for frame in frames]
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(list(frames), shares)
ax.axhline(0.5, color='gray', linestyle='--')
ax.set_xlabel('replacement step')
ax.set_ylabel('share of positive links')
ax.set_title('Selection favours cooperating species')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and with competition the share of positive links grows from
# about a half.

check_system(CompetitiveJainKrishnaSystem(random_state=0))
run = CompetitiveJainKrishnaSystem(random_state=0).prepare().simulate(horizon=300)
assert positive_share(run.get_agents('species', 0).values['links']) < 0.55
assert np.mean([positive_share(run.get_agents('species', frame).values['links']) for frame in (200, 250, 300)]) > 0.65
