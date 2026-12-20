"""Kinetics shared by the chemistry scripts.

They are the cubic autocatalysis that a reactor and the sites of a field run, the mass exchange of a reactor with
its feed, the enzyme reaction of Michaelis and Menten, and the noise and the diffusivities of reaction-diffusion
systems.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.general.dynamics import RelaxationInteraction
from shared.general.reactions import ReactionInteraction, ReactionNetworkSystem, ReactionTable, Stoichiometry
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.errors import ValidationError
from skcomplex.core.types import Array, Observable, Role, check_random_state


class CubicAutocatalysisInteraction(ReactionInteraction):
    """Cubic autocatalysis `A + 2B -> 3B` at the mass-action rate `k a b^2`.

    It runs between two states of the target.

    The autocatalyst `B` converts the substrate `A` into itself. The reaction is the autocatalytic step of the
    Gray-Scott system, with the substrate `u` and the autocatalyst `v`, and of the Brusselator and the Schnakenberg
    system, `2U + V -> 3U`, with the substrate `v` and the autocatalyst `u`. A target that is a field reacts at every
    site.

    Args:
        label:
            The label of the reaction.

        target:
            The path of the reactor, or of the field whose every site reacts.

        substrate:
            The name of the state of the substrate.

        autocatalyst:
            The name of the state of the autocatalyst.

        k:
            The rate constant.

        mode:
            The form of the laws, `'rate'`, `'jump'`, or `'langevin'`.

    Raises:
        ValidationError:
            The mode is unknown, or a state name is not an identifier.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        substrate: str = 'u',
        autocatalyst: str = 'v',
        k: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label, target=target, k=k, mode=mode)
        self.substrate = substrate
        self.autocatalyst = autocatalyst

    def _get_reactants(self) -> Stoichiometry:
        """Return one substrate and two autocatalysts, the reactants of `A + 2B -> 3B`."""
        return {self.substrate: 1, self.autocatalyst: 2}

    def _get_products(self) -> Stoichiometry:
        """Return three autocatalysts, the products of `A + 2B -> 3B`."""
        return {self.autocatalyst: 3}


class MassExchangeInteraction(RelaxationInteraction):
    """Mass exchange of a concentration towards a feed over a residence or transfer time.

    Chemical engineering names it the exchange of a reactor with its feed, or a mass transfer to a surface. The rate is
    `(goal(ns) - x) / time(ns)` of a state `x` of a target, with optional noise. With a constant goal and time and an
    additive noise of amplitude `sigma`, the state follows the Ornstein-Uhlenbeck process `dx = (goal - x) / time dt +
    sigma dW`, whose stationary variance is `sigma**2 time / 2`. A goal, a time, or a noise function takes the namespace
    of the interaction, with the target as `target` and the time as `t`, and a number stands for a constant. A goal
    that is a number applies to every component of a vector state.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the element or group whose state relaxes.

        state:
            The name of the state of the target that relaxes.

        goal:
            A function of the namespace that returns the goal, or a number.

        time:
            A function of the namespace that returns the relaxation time, or a positive number.

        noise:
            A function of the namespace that returns the amplitude of the noise, a number, or `None` for no noise.

        params:
            The model parameters the functions read, by name, such as `{'F': 0.04}`, or `None`. A function reads them
            as `s.<name>`, and a system lists them as `<label>__<name>`.

    Raises:
        ValidationError:
            The state is not a name, or a function is neither callable nor a number.
    """


KINETICS = ('rate', 'jump')


class MichaelisMentenSystem(ReactionNetworkSystem):
    """The enzyme reaction `E + S <-> C -> E + P` of Michaelis and Menten.

    It runs as rate equations or as jumps.

    The total enzyme `E + C` and the total substrate `S + C + P` are conserved. With the kinetics `'jump'` the amounts
    are numbers of molecules and the reactions are the random events of Gillespie's algorithm. The amounts are `E.x`,
    `S.x`, `C.x`, and `P.x`.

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
    """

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


def get_small_noise(shape: tuple[int, ...], scale: float, random_state: int | np.random.Generator | None) -> Array:
    """Return small uniform noise of a shape, which seeds the fields of a reaction-diffusion system.

    Args:
        shape:
            The shape of the noise.

        scale:
            The largest absolute value of the noise.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.
    """
    return scale * check_random_state(random_state).uniform(-1.0, 1.0, size=shape)


def get_u_diffusivity(s: SimpleNamespace) -> Expression:
    """Return the diffusivity `Du` of the field `u`, a parameter of the system.

    Args:
        s:
            The namespace of the diffusion.
    """
    return s.Du


def get_v_diffusivity(s: SimpleNamespace) -> Expression:
    """Return the diffusivity `Dv` of the field `v`, a parameter of the system.

    Args:
        s:
            The namespace of the diffusion.
    """
    return s.Dv
