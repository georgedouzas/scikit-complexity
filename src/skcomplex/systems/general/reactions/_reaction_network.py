"""Define the system of species and the reactions between them."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ..elements import NonnegativeElement
from ._reaction import ReactionInteraction
from .types import ReactionTable


class ReactionNetworkSystem(BaseSystem):
    """A system of amounts and the reactions between them, written as a table.

    Every species is a `NonnegativeElement` named after it, whose state `x` holds its amount. Every reaction is a
    `ReactionInteraction` with a coefficient for each reactant and product and a rate constant `k`. Its propensity is
    `k` times the product of the reactant amounts, each raised to its coefficient. So `S + I -> 2 I` at the rate
    constant `beta` has the reactants `{'S': 1, 'I': 1}`, the products `{'I': 2}`, and the propensity `beta S I`. A
    species that is both a reactant and a product with one coefficient, such as a catalyst, enters the propensity and
    does not change.

    In the mode `'rate'` the reactions are rate equations, in the mode `'jump'` the random events of a Markov chain in
    continuous time, run by the algorithm of Gillespie, and in the mode `'langevin'` the chemical Langevin equations. A
    subclass takes the parameters of its model under its own names and gives its species, reactions, and mode from the
    hooks `_get_species`, `_get_reactions`, and `_get_mode`, or its reactions as interactions from `_get_interactions`.

    Unlike `System`, which takes any components, it builds `NonnegativeElement` and `ReactionInteraction`
    components from a table of reactions. Choose it when a model is a list of reactions with rate constants.

    It appears in many fields. Epidemics of susceptible, infected, and recovered people, enzyme kinetics of Michaelis
    and Menten, and predator and prey cycles of Lotka and Volterra are reaction networks.

    Attributes:
        system_:
            The `System` of the species and the reactions built from the parameters at the last `prepare`.

    Examples:
        The reversible isomerization `A <-> B`, whose amounts relax to `k_back / (k_forth + k_back)` of the total:

        >>> import numpy as np
        >>> from skcomplex.systems.general.reactions import ReactionNetworkSystem
        >>> isomerization = ReactionNetworkSystem(
        ...     species={'A': 10.0, 'B': 0.0},
        ...     reactions={'forth': ({'A': 1}, {'B': 1}, 0.3), 'back': ({'B': 1}, {'A': 1}, 0.1)},
        ... )
        >>> [element.label for element in isomerization.prepare().system_.elements]
        ['A', 'B']
        >>> trajectory = isomerization.prepare().simulate(horizon=np.arange(51.0))
        >>> round(float(trajectory.get_values('A.x')[-1]), 3)
        2.5

        The same reactions as jumps, whose tags are those of a stochastic system:

        >>> tags = isomerization.set_params(mode='jump').get_tags().system_tags
        >>> sorted(tags.laws), tags.randomness
        (['jump'], 'stochastic')
    """

    def __init__(
        self,
        *,
        species: Mapping[str, float] | None = None,
        reactions: ReactionTable | None = None,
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
        """Store the species, the reactions, the mode, the label, and the settings.

        Args:
            species:
                The initial amount of every species, by name, or `None` for no species.

            reactions:
                The reactants, the products, and the rate constant of every reaction, by label, the reactants and the
                products as coefficients by species name, empty for a source or a sink, or `None` for no reactions.

            mode:
                The form of the laws of the reactions, `'rate'`, `'jump'`, or `'langevin'`.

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
                The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name
                of a backend, such as `'numba'`, or a backend.

            backend_params:
                The arguments of the backend a name gives, or `None` for its defaults.
        """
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
        self.species = species
        self.reactions = reactions
        self.mode = mode

    def _get_species(self) -> Mapping[str, float]:
        """Return the initial amount of every species by name.

        A subclass with parameters of its own returns it.
        """
        return self.species or {}

    def _get_reactions(self) -> ReactionTable:
        """Return the reactants, the products, and the rate constant of every reaction.

        A subclass returns them.
        """
        return self.reactions or {}

    def _get_mode(self) -> str:
        """Return the form of the laws of the reactions.

        A subclass that sets it by another parameter returns it.
        """
        return self.mode

    def _get_interactions(self) -> Sequence[ReactionInteraction]:
        """Return a reaction for every row of the reactions.

        The reactions act between the states `x` of the species they name. A subclass whose reactions are
        subclasses of `ReactionInteraction` with roles of their own names returns them.

        Returns:
            interactions:
                The reactions, in the order of their rows.
        """
        mode = self._get_mode()
        return [
            ReactionInteraction(
                name,
                reactants={(species, 'x'): coefficient for species, coefficient in reactants.items()} or None,
                products={(species, 'x'): coefficient for species, coefficient in products.items()} or None,
                k=k,
                mode=mode,
            )
            for name, (reactants, products, k) in self._get_reactions().items()
        ]

    def _get_solver(self) -> BaseSolver | str:
        """Return the tuned solver, or `'auto'` for the one the problem chooses.

        A subclass whose reactions need a solver of their own returns it. A `solver` given to the system replaces it.
        """
        return 'auto'

    def _build_system(self) -> System:
        """Return an element for every species and the reactions between them."""
        return System(
            self.label,
            elements=[NonnegativeElement(name, x=amount) for name, amount in self._get_species().items()],
            interactions=list(self._get_interactions()),
            solver=self._get_solver(),
        )
