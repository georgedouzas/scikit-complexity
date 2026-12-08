"""Elementary reactions as rate equations, jumps, and Langevin equations.

The jumps are jump processes and the Langevin equations are chemical Langevin equations.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SDESolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable
from ...general.reactions import ReactionInteraction, ReactionNetworkSystem
from ...general.reactions.types import ReactionTable

X = ('reactor', 'x')
KINETICS = ('rate', 'jump')
SOLVER = SDESolver(dt=1e-3)


class SchloglElement(Element):
    """Reactor of Schlögl's reaction, the number of molecules of `X`.

    The buffered species are `A` and `B`.

    The reactions of `ChemicalLangevinEquationSystem` change `x` and hold the rate constants and the constant numbers
    of molecules of `A` and `B`.

    Args:
        label:
            The label of the reactor.

        x:
            The initial number of molecules of `X`.

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import SchloglElement
        >>> SchloglElement('reactor').x
        50.0
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 50.0,
    ) -> None:
        super().__init__(label)
        self.x = x


class MichaelisMentenSystem(ReactionNetworkSystem):
    """The enzyme reaction `E + S <-> C -> E + P` of Michaelis and Menten.

    It runs as rate equations or as jumps.

    The total enzyme `E + C` and the total substrate `S + C + P` are conserved. With the kinetics `'jump'` the amounts
    are numbers of molecules and the reactions are the random events of Gillespie's algorithm. The amounts are `E.x`,
    `S.x`, `C.x`, and `P.x`.

    `simulate()` runs to time 50 in frames 0.5 apart by default.

    Args:
        enzyme:
            The initial amount of free enzyme.

        substrate:
            The initial amount of substrate.

        k_binding:
            The rate constant of the binding of enzyme and substrate.

        k_unbinding:
            The rate constant of the unbinding of the complex.

        k_catalysis:
            The rate constant of the conversion of the complex into enzyme and product.

        kinetics:
            How the reactions run, `'rate'` for rate equations or `'jump'` for random events.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Michaelis and Menten 1913
        - Gillespie 1977
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import MichaelisMentenSystem
        >>> [element.label for element in MichaelisMentenSystem().prepare().system_.elements]
        ['E', 'S', 'C', 'P']
        >>> sorted(MichaelisMentenSystem(kinetics='jump').get_tags().system_tags.laws)
        ['jump']
    """

    _horizon = np.arange(101) * 0.5

    _topics = ('enzyme kinetics', 'ode', 'jump process', 'gillespie')

    @staticmethod
    def _get_enzyme_reactions(k_binding: float, k_unbinding: float, k_catalysis: float) -> ReactionTable:
        """Return the binding, unbinding, and catalysis of the enzyme reaction.

        The reaction is `E + S <-> C -> E + P`.
        """
        return {
            'binding': ({'E': 1, 'S': 1}, {'C': 1}, k_binding),
            'unbinding': ({'C': 1}, {'E': 1, 'S': 1}, k_unbinding),
            'catalysis': ({'C': 1}, {'E': 1, 'P': 1}, k_catalysis),
        }

    def __init__(
        self,
        *,
        enzyme: float = 100.0,
        substrate: float = 300.0,
        k_binding: float = 0.01,
        k_unbinding: float = 0.1,
        k_catalysis: float = 0.1,
        kinetics: str = 'rate',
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
            label=label,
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
        self.enzyme = enzyme
        self.substrate = substrate
        self.k_binding = k_binding
        self.k_unbinding = k_unbinding
        self.k_catalysis = k_catalysis
        self.kinetics = kinetics

    def _get_species(self) -> dict[str, float]:
        """Return the initial amounts of the enzyme, substrate, complex, and product."""
        return {'E': self.enzyme, 'S': self.substrate, 'C': 0.0, 'P': 0.0}

    def _get_reactions(self) -> ReactionTable:
        """Return the binding, unbinding, and catalysis of the enzyme reaction."""
        return MichaelisMentenSystem._get_enzyme_reactions(self.k_binding, self.k_unbinding, self.k_catalysis)

    def _check(self) -> None:
        """Raise an error for kinetics the system cannot take.

        Raises:
            ValidationError:
                The kinetics is neither `'rate'` nor `'jump'`, named in the message.
        """
        super()._check()
        if self.kinetics not in KINETICS:
            error_msg = (
                f'The kinetics of the system {self.label!r} must be one of {", ".join(KINETICS)}, '
                f'not {self.kinetics!r}.'
            )
            raise ValidationError(error_msg)

    def _get_mode(self) -> str:
        """Return the form of the reactions, the kinetics."""
        return self.kinetics


class ChemicalLangevinEquationSystem(BaseSystem):
    """The chemical Langevin equation of Schlögl's bistable reaction.

    Its noise switches between two states.

    The channels `A + 2X -> 3X`, `3X -> A + 2X`, `B -> X`, and `X -> B` have the propensities `c1 A x (x - 1) / 2`,
    `c2 x (x - 1) (x - 2) / 6`, `c3 B`, and `c4 x`. Every channel adds its propensity times its change of `x` to the
    drift and drives `x` with its own Wiener process of amplitude the square root of its propensity. The default rate
    constants are those of Gillespie 2000 scaled to a volume five times smaller, so the stable states lie near 17 and
    113 molecules and the noise switches between them within 200 time units. The number of molecules is `reactor.x`.
    Each channel holds its rate constant as `k`, and the autocatalysis and the production hold `A` and `B`.

    `simulate()` runs to time 200 in frames 0.05 apart by default.

    Args:
        x:
            The initial number of molecules of `X`.

        c1:
            The rate constant of the autocatalytic production.

        c2:
            The rate constant of the reverse of the autocatalytic production.

        c3:
            The rate constant of the production from `B`.

        c4:
            The rate constant of the conversion into `B`.

        A:
            The constant number of molecules of `A`.

        B:
            The constant number of molecules of `B`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Schlögl 1972
        - Gillespie 2000
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import ChemicalLangevinEquationSystem
        >>> ChemicalLangevinEquationSystem(c4=3.0).prepare().system_.get_params()['conversion__k']
        3.0
    """

    _horizon = np.arange(4001) * 0.05

    _topics = ('sde', 'chemical Langevin equation', 'bistability', 'noise')

    def __init__(
        self,
        *,
        x: float = 50.0,
        c1: float = 1.5e-6,
        c2: float = 2.5e-3,
        c3: float = 2e-4,
        c4: float = 3.5,
        A: float = 1e5,
        B: float = 2e5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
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
        self.x = x
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.c4 = c4
        self.A = A
        self.B = B

    @staticmethod
    def _get_autocatalysis(s: SimpleNamespace) -> Expression:
        """Return the propensity `c1 A x (x - 1) / 2` of `A + 2X -> 3X`."""
        reactor = s.reactants[0]
        return s.k / 2 * s.A * reactor.x * (reactor.x - 1)

    @staticmethod
    def _get_reversal(s: SimpleNamespace) -> Expression:
        """Return the propensity `c2 x (x - 1) (x - 2) / 6` of `3X -> A + 2X`."""
        reactor = s.reactants[0]
        return s.k / 6 * reactor.x * (reactor.x - 1) * (reactor.x - 2)

    @staticmethod
    def _get_production(s: SimpleNamespace) -> Expression:
        """Return the propensity `c3 B` of `B -> X`."""
        return s.k * s.B

    def _build_system(self) -> System:
        """Return the reactor and the four channels of Schlögl's reaction.

        The channels are chemical Langevin equations.
        """
        return System(
            self.label,
            elements=[SchloglElement('reactor', x=self.x)],
            interactions=[
                ReactionInteraction(
                    'autocatalysis',
                    reactants={X: 2},
                    products={X: 3},
                    k=self.c1,
                    propensity=self._get_autocatalysis,
                    params={'A': self.A},
                    mode='langevin',
                ),
                ReactionInteraction(
                    'reversal',
                    reactants={X: 3},
                    products={X: 2},
                    k=self.c2,
                    propensity=self._get_reversal,
                    mode='langevin',
                ),
                ReactionInteraction(
                    'production',
                    products={X: 1},
                    k=self.c3,
                    propensity=self._get_production,
                    params={'B': self.B},
                    mode='langevin',
                ),
                ReactionInteraction('conversion', reactants={X: 1}, k=self.c4, mode='langevin'),
            ],
        )


class ChemicalLangevinNetworkSystem(ReactionNetworkSystem):
    """The chemical Langevin equation of the enzyme reaction `E + S <-> C -> E + P`.

    Every reaction adds its rate times its change of every species to the drift, and one Wiener process with the
    amplitude the square root of its rate drives every species it changes. Since one increment changes all of them, the
    total enzyme `E + C` and the total substrate `S + C + P` stay constant under the noise, as in the jump process. The
    amounts are `E.x`, `S.x`, `C.x`, and `P.x`.

    `simulate()` runs to time 50 in frames 0.5 apart by default.

    Args:
        enzyme:
            The initial amount of free enzyme.

        substrate:
            The initial amount of substrate.

        k_binding:
            The rate constant of the binding of enzyme and substrate.

        k_unbinding:
            The rate constant of the unbinding of the complex.

        k_catalysis:
            The rate constant of the conversion of the complex into enzyme and product.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Michaelis and Menten 1913
        - Gillespie 2000

    Examples:
        >>> from skcomplex.systems.chemistry.kinetics import ChemicalLangevinNetworkSystem
        >>> [reaction.mode for reaction in ChemicalLangevinNetworkSystem().prepare().system_.interactions]
        ['langevin', 'langevin', 'langevin']
    """

    _horizon = np.arange(101) * 0.5

    _topics = ('enzyme kinetics', 'sde', 'chemical Langevin equation', 'noise')

    def __init__(
        self,
        *,
        enzyme: float = 100.0,
        substrate: float = 300.0,
        k_binding: float = 0.01,
        k_unbinding: float = 0.1,
        k_catalysis: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label=label,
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
        self.enzyme = enzyme
        self.substrate = substrate
        self.k_binding = k_binding
        self.k_unbinding = k_unbinding
        self.k_catalysis = k_catalysis

    def _get_species(self) -> dict[str, float]:
        """Return the initial amounts of the enzyme, substrate, complex, and product."""
        return {'E': self.enzyme, 'S': self.substrate, 'C': 0.0, 'P': 0.0}

    def _get_reactions(self) -> ReactionTable:
        """Return the binding, unbinding, and catalysis of the enzyme reaction."""
        return MichaelisMentenSystem._get_enzyme_reactions(self.k_binding, self.k_unbinding, self.k_catalysis)

    def _get_mode(self) -> str:
        """Return the mode of the reactions, the chemical Langevin equation."""
        return 'langevin'
