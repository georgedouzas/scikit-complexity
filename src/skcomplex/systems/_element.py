"""Define the element, the system of the states and constants of a thing or group."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sklearn.base import clone

from ..components.base import BaseComponent
from ..components.elements import BaseElement
from ..components.elements._element import MEMBERS, GenericElement
from ..components.interactions._interaction import GenericInteraction
from ..components.laws.terms import BaseTerm
from ..components.spaces import BaseNeighborhood, BaseSpace
from ..engine.backends import BaseBackend
from ..engine.solvers import BaseSolver
from ..types import Declaration, Observable
from ._base import AUTO, BaseSystem
from ._system import System

OWN_LAWS = '__laws'


class Element(GenericElement, BaseSystem):
    """An element, a system of the states and constants of one thing or a group.

    It holds its states and constants by name, such as the height of a ball in `Element('ball', states={'x': 10.0})`,
    and the laws of the system decide how the states change. With `n_members` in its values it holds a group of members
    with values of their own, such as 1000 molecules of a gas, and with `space` one member per site or per cell, such as
    the cells of a grid or the edges of a network. A subclass may take its values as arguments of `__init__` instead,
    such as a population class with a growth rate. It is a system, so it prepares and simulates on its own, and inside
    another system it is one of its components. It holds a prey population, a firm of an economy, and the charge of a
    capacitor.

    Read more in the user guide, under Elements.

    Args:
        label:
            The name of the element, unique among the components of its system, such as `'rabbits'`.

        states:
            The states by name with their start values, such as `{'x': 10.0}`. A derivative or a past value that a law
            reads starts from the value named with primes or a past index, such as `{'x': 10.0, "x'": 3.0}` for a ball
            thrown upwards or `{'y': 1.0, 'y[-1]': 0.5}` for an economy. A group of members takes one value per member.

        constants:
            The constants by name, such as `{'m': 1.0}`, which keep one value through a run.

        laws:
            The function of the system view that returns laws the element holds, or `None` for none.

        components:
            The elements the element is made of, or `None` for none.

        space:
            The space of the element, with one member per site, such as a lattice of cells, or the cells of a space,
            such as `network.get_cells('edges')`, or `None` for the space of its system.

        values:
            Values by name whose kind the laws decide, or `None`.

        n_members:
            The number of members, each with its own values, or `None` for one.

        on:
            The part of a network space that holds one member each, or `None` for every site.

        random_state:
            The seed or the generator of the random numbers of a run of the element alone, or `None`.

        observables:
            The observables of a run of the element alone.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, or `None`.

        learning:
            What `prepare` learns from the history of its data, or `None`.

        learning_params:
            The settings of the learning option, or `None`.

        solver:
            The solver of a run of the element alone, `'auto'` for the default one.

        solver_params:
            The arguments of the solver a name gives, or `None`.

        backend:
            The backend of a run of the element alone, `'auto'` for the default one.

        backend_params:
            The arguments of the backend a name gives, or `None`.

    Attributes:
        default_visual_:
            How the element is drawn by default, the `_visual` of its class.

    See Also:
        Interaction: The system of laws that change the values of elements.
        System: The system that holds elements, interactions, and nested systems.

    Examples:
        >>> from skcomplex.systems import Element
        >>> ball = Element('ball', states={'x': 10.0}, constants={'m': 1.0})
        >>> ball.get_params()['x'], float(ball.prepare().simulate(horizon=1.0).get_values('ball.x')[-1])
        (10.0, 10.0)
    """

    def __init__(
        self,
        label: str = 'system',
        *,
        states: Mapping[str, object] | None = None,
        constants: Mapping[str, object] | None = None,
        laws: Callable[[SimpleNamespace], Sequence[BaseTerm]] | Sequence[BaseTerm] | None = None,
        components: Sequence[BaseComponent] | None = None,
        space: BaseSpace | BaseNeighborhood | None = None,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        on: str | None = None,
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = AUTO,
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = AUTO,
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            states=states,
            constants=constants,
            laws=laws,
            components=components,
            space=space,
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
        self.values = values
        self.n_members = n_members
        self.on = on

    def _check(self) -> None:
        """Raise an error for a bad argument or a component that is not an element.

        Raises:
            ValidationError:
                An argument is invalid, or a component is of another kind, named in the message.
        """
        super()._check()
        self._check_components(BaseElement, 'elements')

    def _get_declared(self) -> Mapping[str, tuple[object, Declaration]]:
        """Return the states and constants the element declares, with their domains."""
        declared: dict[str, tuple[object, Declaration]] = {}
        for kind, mapping in (('state', self.states), ('constant', self.constants)):
            for name, value in (mapping or {}).items():
                if isinstance(name, str) and name.isidentifier() and name != MEMBERS:
                    domain = self._get_domain_of(inspect.Parameter.empty, value)
                    declared[name] = (value, {'kind': kind, 'domain': domain})
        return declared

    def _get_compiled_components(self) -> list[BaseComponent]:
        """Return the compiled element, and the interaction that runs its laws if any."""
        compiled = [self._get_compiled(), *self._get_child_components()]
        if self.laws is None:
            return compiled
        laws = self.laws
        names = {*self._get_given_values(), *self.get_declarations(), MEMBERS}
        owned = GenericInteraction(f'{self.label}{OWN_LAWS}')
        owned._ends_with_members = False
        owned.laws = self._get_owned_laws(laws, self.label, names) if callable(laws) else laws
        return [*compiled, owned]

    def _build_system(self) -> BaseSystem:
        """Return the `System` that holds the element alone."""
        return System(components=[clone(self)])

    def _prepare_system(self) -> None:
        """Check the element, compile the system of it alone, then prepare it."""
        self._check()
        self._compile_system()
        self._prepare_in(None)
