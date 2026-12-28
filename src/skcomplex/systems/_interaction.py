"""Define the interaction, the system of laws that change the values of elements."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sklearn.base import clone

from ..components.base import BaseComponent
from ..components.interactions import BaseInteraction
from ..components.interactions._interaction import GenericInteraction
from ..components.laws.terms import BaseTerm
from ..components.spaces import BaseNeighborhood, BaseSpace, CellSpace, Neighborhood
from ..engine.backends import BaseBackend
from ..engine.solvers import BaseSolver
from ..types import Observable
from ._base import AUTO, BaseSystem
from ._element import OWN_LAWS, Element
from ._system import System

CELL_POSITIONS = {'hyperedges': 'hyperedge'}
EDGE_POSITION = 'edge'


class Interaction(GenericInteraction, BaseSystem):
    """An interaction, the system of the laws that change the values of elements.

    It states laws that read and change values by path, such as gravity on a ball in
    `Interaction('gravity', constants={'g': 9.81}, laws=fall)`, where `fall` returns
    `[DynamicLaw(target=system.get_value('ball.x', order=2), rate=-system.get_value('gravity.g'))]`. The components its
    laws name outside itself are its participants, listed after `prepare` in `participants_`. With a space of cells,
    such as `network.get_cells('edges')`, the laws run once per cell and read the members of a cell with
    `get_value(path, at=position)`. A subclass takes the labels of the components it acts on as arguments typed `Role`
    and its constants as arguments of its `__init__`, and sets `laws_` in its `_prepare`. It is a system, so it prepares
    and simulates on its own. It states predation between two populations, a reaction between two chemicals, and an
    infection along the contacts of a network.

    Read more in the user guide, under Interactions.

    Args:
        label:
            The name of the interaction, unique among the components of its system, such as `'predation'`.

        states:
            The states of the interaction by name with their start values, such as the strength of a synapse, or
            `None` for none.

        constants:
            The constants its laws read as its own, by name, such as `{'r': 0.5}`, or `None`. A constant is a number,
            or a list or an array of numbers, and a system lists it as `<label>__<name>`, so
            `set_params(growth__r=1.0)`, grid searches, and sweeps reach it.

        laws:
            The function of the system view that returns the laws, such as
            `lambda system: [DynamicLaw(target=system.get_value('fish.n', order=1), rate=system.get_value('r'))]`, or
            `None`.

        components:
            The interactions the interaction is made of, or `None` for none.

        space:
            The cells the laws run over: a space of cells, such as `network.get_cells('edges', layer='contacts')`, or
            a `Neighborhood('radius', {'radius': r})` for the pairs of members closer than `r`, or `None` for the
            members of the groups the paths name.

        roles:
            The element each role binds, by the name of the role, or `None`.

        per_member:
            The role whose members an entry of `constants` holds one value for, by the name of the entry, or `None`.

        among:
            The group whose members sit at the ends of the edges, or `None`.

        along:
            What the laws run along, `'edges'`, `'hyperedges'`, `'partition'`, `'neighborhoods'`, or `'pairs'`, or
            `None` for the elements of the roles.

        along_params:
            The settings of `along`, or `None` for the defaults.

        within:
            A `Neighborhood('radius', {'radius': r})` for laws that run once for every pair of members closer than `r`,
            or `None` for no pairs.

        random_state:
            The seed or the generator of the random numbers of a run of the interaction alone, or `None`.

        observables:
            The observables of a run of the interaction alone.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, or `None`.

        learning:
            What `prepare` learns from the history of its data, or `None`.

        learning_params:
            The settings of the learning option, or `None`.

        solver:
            The solver of a run of the interaction alone, `'auto'` for the default one.

        solver_params:
            The arguments of the solver a name gives, or `None`.

        backend:
            The backend of a run of the interaction alone, `'auto'` for the default one.

        backend_params:
            The arguments of the backend a name gives, or `None`.

    See Also:
        Element: The system of the states and constants of one thing or of a group.
        System: The system that holds elements, interactions, and nested systems.

    Examples:
        >>> from skcomplex.systems import Interaction
        >>> growth = Interaction('growth', constants={'r': 0.5})
        >>> growth.get_params()['r']
        0.5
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
        roles: Mapping[str, object] | None = None,
        per_member: Mapping[str, str] | None = None,
        among: str | None = None,
        along: str | None = None,
        along_params: Mapping[str, object] | None = None,
        within: Neighborhood | None = None,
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
        self.roles = roles
        self.per_member = per_member
        self.among = among
        self.along = along
        self.along_params = along_params
        self.within = within

    def _prepare(self, context: SimpleNamespace | None = None) -> None:
        """Set the laws on the namespace of an engine, and nothing when it runs alone."""
        if context is not None:
            GenericInteraction._prepare(self, context)

    def _check(self) -> None:
        """Raise an error for a bad argument or a component that is not an interaction.

        Raises:
            ValidationError:
                An argument is invalid, or a component is of another kind, named in the message.
        """
        super()._check()
        self._check_components(BaseInteraction, 'interactions')

    def _get_compiled_components(self) -> list[BaseComponent]:
        """Return the compiled interaction, or the element of its states and its laws.

        An interaction with states keeps them and its constants in an element of its own label, one value per cell on
        a space of cells, so the trajectory names them `<interaction>.<state>`. Its laws run in an interaction of
        their own, whose short paths and paths through its label read that element, at the cell they run on.
        """
        children = self._get_child_components()
        if not self.states:
            return [*super()._get_compiled_components(), *children]
        space = self.space if isinstance(self.space, CellSpace) else None
        values = Element(self.label, states=self.states, constants=self.constants, space=space)
        laws = copy.copy(self._get_compiled())
        laws.label, laws.states, laws.constants = f'{self.label}{OWN_LAWS}', None, None
        at = None if space is None else CELL_POSITIONS.get(space._get_kind(), EDGE_POSITION)
        names = {*(self.states or {}), *(self.constants or {})}
        if callable(self.laws):
            laws.laws = self._get_owned_laws(self.laws, self.label, names, at)
        return [*values._get_compiled_components(), laws, *children]

    def _build_system(self) -> BaseSystem:
        """Return the `System` that holds the interaction alone."""
        return System(components=[clone(self)])

    def _prepare_system(self) -> None:
        """Check the interaction, compile the system of it alone, then prepare it."""
        self._check()
        self._compile_system()
        self._prepare_in(None)
        self.participants_ = self._get_named_components()
