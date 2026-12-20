"""
# Polymer assembly pool

A pool grows from one monomer by joining pairs of its polymers. Random joining fills it with many short polymers, while
reusing the newest polymer, a simple model of selection, builds ever longer chains of high assembly index.
"""

# %%
# The example builds `PolymerAssemblyPoolSystem` with undirected joining, and the observer saves every step with the
# default blueprint, whose primary view is the count of polymers.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role

MODES = ('undirected', 'directed')


class PolymerView(AgentViewProtocol, Protocol):
    """View of a polymer, with its states as attributes.

    The rules of `PolymerElement` read them with checked types.
    """

    length: float
    born: float


class PolymerElement(Element):
    """Linear polymer of an assembly pool, with its length and the step it was made.

    Args:
        label:
            The label of the polymer or of the group of polymers.

        length:
            The number of monomers.

        born:
            The step at which the polymer was made.

        n_members:
            The number of polymers, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        length: Annotated[float | Array, NN] = 1.0,
        born: Annotated[float | Array, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.length = length
        self.born = born


class PolymerJoiningInteraction(Interaction):
    """Joining of two polymers of an assembly pool into a new one.

    The polymers are joined at random or by reuse of the newest polymer.

    At every step, undirected exploration joins two polymers drawn at random from the pool, and directed exploration
    joins the polymer made most recently with one drawn at random. The joined polymer, of the summed length, is added
    to the pool, and the two polymers it joins stay in it.

    Args:
        label:
            The label of the interaction.

        polymers:
            The path of the variable group of polymers.

        mode:
            `'undirected'` or `'directed'`.

    Raises:
        ValidationError:
            The mode is unknown.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(self, label: str, *, polymers: Role, mode: str = 'undirected') -> None:
        super().__init__(label)
        self.polymers = polymers
        self.mode = mode

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                The mode is unknown.
        """
        super()._check()
        if self.mode not in MODES:
            error_msg = f'The mode must be one of {", ".join(MODES)}, not {self.mode!r}.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the joining, a rule of the whole system.

        Args:
            context:
                The namespace of the system.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context, self._join)]

    def _join(self, system: SystemView) -> None:
        """Join two polymers and add the product to the pool.

        Args:
            system:
                The system.
        """
        pool = cast(list[PolymerView], system.get_agents(self.polymers))
        partner = pool[int(system.random_state.integers(len(pool)))]
        if self.mode == 'directed':
            first = max(pool, key=lambda polymer: polymer.born)
        else:
            first = pool[int(system.random_state.integers(len(pool)))]
        born = max(polymer.born for polymer in pool) + 1
        system.create(self.polymers, length=first.length + partner.length, born=born)


class PolymerAssemblyPoolSystem(BaseSystem):
    """An assembly pool of linear polymers grown from one monomer.

    The pool grows by joining pairs of its polymers.

    Undirected exploration joins two random polymers of the pool, and directed exploration, a model of selection, joins
    the newest polymer with a random one. Undirected joining fills the pool with many short polymers, while directed
    joining builds ever longer chains, of a higher assembly index, about the base 2 logarithm of the length. The system
    has the lengths `pool.length` of the variable group `pool`.

    Args:
        mode:
            `'undirected'` or `'directed'`.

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
        - Sharma et al. 2023
    """

    _topics = ('assembly theory', 'selection', 'polymers', 'agents')

    def __init__(
        self,
        *,
        mode: str = 'undirected',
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
        self.mode = mode

    def _build_system(self) -> System:
        """Return an assembly pool of linear polymers grown from one monomer."""
        pool = PolymerElement('pool', n_members=1)
        return System(
            self.label,
            elements=[pool],
            interactions=[PolymerJoiningInteraction('joining', polymers='pool', mode=self.mode)],
        )


SYSTEM = 'polymer_assembly_pool'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = PolymerAssemblyPoolSystem(random_state=0).prepare().simulate(horizon=200, observers=[observer])

# %%
# Assembly index of the longest polymer
# -------------------------------------
# The assembly index of a polymer is about `log2` of its length. Averaged over runs, directed joining should reach far
# higher indices than undirected joining.

fig, ax = plt.subplots(figsize=(8, 4.5))
for mode in ('undirected', 'directed'):
    runs = []
    for seed in range(10):
        run = PolymerAssemblyPoolSystem(mode=mode, random_state=seed).prepare().simulate(horizon=100)
        runs.append([np.log2(run.get_agents('pool', frame).values['length'].max()) for frame in range(101)])
    ax.plot(np.mean(runs, axis=0), label=mode)
ax.set_xlabel('step')
ax.set_ylabel('mean largest assembly index')
ax.set_title('Selection builds more complex polymers')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and reusing the newest polymer builds far longer chains than
# joining random polymers.

check_system(PolymerAssemblyPoolSystem(random_state=0))
lengths = {}
for mode in ('undirected', 'directed'):
    run = PolymerAssemblyPoolSystem(mode=mode, random_state=0).prepare().simulate(horizon=100)
    pool = run.get_agents('pool', 100).values['length']
    assert pool.size == 101
    lengths[mode] = np.log2(pool.max())
assert lengths['directed'] > 2 * lengths['undirected']
