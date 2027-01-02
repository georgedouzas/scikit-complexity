"""Define the dynamical system of fields on a lattice with kinetics and diffusion."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import numpy as np

from shared.general.dynamics._dynamical import DynamicalSystem
from shared.general.dynamics.types import Equations, Noises
from skcomplex.components.elements import BaseElement
from skcomplex.components.laws.utils import laplacian
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.errors import ValidationError
from skcomplex.systems import Element
from skcomplex.types import Observable


class ReactionDiffusionSystem(DynamicalSystem):
    """A dynamical system of fields on a lattice, with local kinetics and diffusion.

    The states are the values of an element with one member on every site of a `LatticeSpace`, and the constants belong
    to the one `EquationInteraction` of the equations, labelled `equations`, read as `s.get_value('<name>')`. The
    equations are the local kinetics of every site, and every field `u` with a diffusivity `D` gains the rate
    `D laplacian(u)`, which a split solver finds as the linear part of the rate and treats apart. A diffusivity is a
    number or a function of the namespace. An initial value is one number for every site or an array of the shape of the
    lattice. The system runs in continuous time.

    A subclass returns the diffusivities from `_get_diffusivities`, the lattice from `_get_space`, and the boundary of
    every field from `_get_boundaries`, besides the hooks of `DynamicalSystem`. A system whose kinetics are reactions
    returns them from `_get_equation_interactions`, each with the rates it reads.

    Unlike `NetworkDynamicalSystem`, which couples nodes of a graph, it couples the sites of a lattice by a Laplacian,
    written with an element on a lattice and a diffusion per field. Choose it when substances react locally and spread
    in space.

    It appears in many fields. The Gray-Scott model makes spots and stripes in chemistry, the Fisher and Kolmogorov
    front spreads a species in ecology, and the FitzHugh-Nagumo model sends waves through heart tissue.

    Attributes:
        system_:
            The `System` of the field, its kinetics, and its diffusion built at the last `prepare`.
    """

    def __init__(
        self,
        *,
        states: Mapping[str, object] | None = None,
        equations: Equations | None = None,
        diffusivities: Mapping[str, Callable[[SimpleNamespace], object] | float] | None = None,
        shape: Sequence[int] | int = 64,
        spacing: float = 1.0,
        boundary: str = 'periodic',
        discretization: str = 'finite-difference',
        constants: Mapping[str, object] | None = None,
        noises: Noises | None = None,
        convention: str = 'ito',
        element: str = 'medium',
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
        """Store the fields, kinetics, diffusivities, lattice, and the rest of the data.

        Args:
            states:
                The initial value of every field by name, a number for every site or an array of the shape.

            equations:
                The local kinetics of every field by name, as a function of the namespace, or `None`.

            diffusivities:
                The diffusivity of every field that diffuses, by name, a number or a function of the namespace, or
                `None` for none.

            shape:
                The number of sites along every axis of the lattice, or one number for a line.

            spacing:
                The distance between neighbouring sites.

            boundary:
                The boundary of the lattice, `'periodic'`, `'fixed'`, or `'reflecting'`.

            discretization:
                The discretization of the fields, `'finite-difference'` or `'spectral'`.

            constants:
                The value of every model constant by name, or `None`. The interaction of the equations holds them, as
                `equations__<name>`, and its functions and diffusivities read them as `s.get_value('<name>')`.

            noises:
                The noise amplitude of every field that has one, by name, or `None` for none.

            convention:
                The stochastic calculus of the noises, `'ito'` or `'stratonovich'`.

            element:
                The label of the field.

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
            states=states,
            equations=equations,
            constants=constants,
            noises=noises,
            convention=convention,
            element=element,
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
        self.diffusivities = diffusivities
        self.shape = shape
        self.spacing = spacing
        self.boundary = boundary
        self.discretization = discretization

    def _get_time(self) -> str:
        """Return the continuous time of the rates."""
        return 'continuous'

    def _get_diffusivities(self) -> Mapping[str, Callable[[SimpleNamespace], object] | float]:
        """Return the diffusivity of every field that diffuses.

        A subclass with diffusivities of its own returns them.
        """
        return self.diffusivities or {}

    def _get_boundaries(self) -> Mapping[str, object] | None:
        """Return the boundary of every field, or `None` for the boundary of the lattice.

        A subclass with boundaries per field returns them, such as `{'u': 'zero-flux'}`.
        """
        return None

    def _get_space(self) -> LatticeSpace:
        """Return the lattice of the sites, with its discretization and boundaries.

        A subclass with a lattice of its own returns it.
        """
        return LatticeSpace(
            self.shape,
            spacing=self.spacing,
            boundary=self._get_boundaries() or self.boundary,
            discretization=self.discretization,
        )

    def _check_equations(self) -> None:
        """Raise an error for an equation, noise, or diffusivity of no state.

        Raises:
            ValidationError:
                An equation, a noise, or a diffusivity names a state the system does not declare.
        """
        super()._check_equations()
        states = self._get_state_names()
        unknown = [name for name in self._get_diffusivities() if name not in states]
        if unknown:
            error_msg = (
                f'{type(self).__name__} has a diffusivity for the state {unknown[0]!r}, which it does not declare. '
                f'The declared states are {states}.'
            )
            raise ValidationError(error_msg)

    def _get_element(self) -> BaseElement:
        """Return the element with one member on every site, which holds the values.

        An initial value is one number for every site or an array of the shape of the lattice.
        """
        return Element(self._get_element_label(), states=dict(self._get_states()), space=self._get_space())

    def _get_rates(self) -> Equations:
        """Return the kinetics of every field, with `D laplacian(u)` where it diffuses."""
        rates = dict(super()._get_rates())
        for state, diffusivity in self._get_diffusivities().items():
            rates[state] = self._get_diffused(rates.get(state), f'{self._get_element_label()}.{state}', diffusivity)
        return rates

    @staticmethod
    def _get_diffused(
        rate: Callable[[SimpleNamespace], object] | None,
        path: str,
        diffusivity: Callable[[SimpleNamespace], object] | float,
    ) -> Callable[[SimpleNamespace], object]:
        """Return the rate of a field, read at a path, with its diffusion `D laplacian(u)` added."""

        def diffused(s: SimpleNamespace) -> object:
            coefficient = diffusivity(s) if callable(diffusivity) else diffusivity
            diffusion = coefficient * laplacian(s.get_value(path))
            return diffusion if rate is None else rate(s) + diffusion

        return diffused
