"""Replicate a system of single elements into groups, run as one simulation."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
from sklearn.base import clone

from ..components.elements import BaseElement
from ..components.elements._element import MEMBERS, GenericElement
from ..components.interactions import BaseInteraction
from ..engine._utils import declared_variables
from ..engine.problems import BaseProblem, DeclaredElement, GroupElement
from ..engine.runtime import TrajectoryResult
from ..engine.runtime.types import Horizon
from ..enums import VariableKind
from ..errors import ValidationError
from ..systems import System
from ._runs import _check_source, _find_layout, _gather_indexed
from ._utils import build_system, get_problem
from .types import SystemSource


def _get_data_names(element: GenericElement) -> set[str]:
    """Return the names of the variables an element declares from data."""
    return set(element.get_declarations()) - set(declared_variables(type(element)))


def _is_declared_companion(element: GenericElement, state: str | None) -> bool:
    """Return whether the state a companion follows is declared from data."""
    return state is not None and state in _get_data_names(element)


def _value_names(element: GenericElement) -> list[str]:
    """Return the names of the states and constants an element holds.

    They include the derivatives of higher order states.
    """
    return [
        name
        for name, (variable, _) in declared_variables(element).items()
        if variable.kind != VariableKind.ROLE
        and (
            hasattr(element, name)
            or name in _get_data_names(element)
            or _is_declared_companion(element, variable.derivative_of or variable.lag_of)
        )
    ]


def _member_settings(element: GenericElement) -> dict[str, object]:
    """Return what a member takes from an element.

    It takes its values, and the arguments that declare its variables.
    """
    if isinstance(element, DeclaredElement):
        settings = element.get_params(deep=False)
        return {name: value for name, value in settings.items() if name != 'label'}
    values = {**element.get_params(deep=False), **{name: value for name, (value, _) in element._get_declared().items()}}
    return {name: values[name] for name in _value_names(element)}


def _declares(element: GenericElement) -> bool:
    """Return whether the class of an element declares its states and constants."""
    kinds = [fields['kind'] for fields in type(element)._get_class_declarations().values()]
    return isinstance(element, DeclaredElement) or any(kind in ('state', 'constant') for kind in kinds)


def _get_value_names(element: GenericElement) -> set[str]:
    """Return the names of the values of a single element.

    They are its value arguments and the entries of `values`.
    """
    if _declares(element):
        return set(_value_names(element))
    return set(element._get_hints()) | set(element._get_given_values())


def _get_members(element: GenericElement, size: int, values: Mapping[str, object]) -> BaseElement:
    """Return `size` members of a single element.

    The given values hold one value per member. A plain element becomes an element of many members of its class, with
    the per-member values as its arguments or entries of `values`, so the allowed values and periods of its class still
    hold. A class that does not take `n_members`, such as a population of one value, keeps the number of members in the
    `n_members` that every element holds. An element that declares its states becomes a group of members of its class.
    """
    if _declares(element):
        settings = {**_member_settings(element), **values}
        return GroupElement(element.label, element=type(element), n_members=size, values=settings)
    arguments = {name: value for name, value in values.items() if name in element._get_hints()}
    entries = {name: value for name, value in values.items() if name not in arguments}
    members = clone(element).set_params(**arguments)
    members.n_members = size
    constants = {name: value for name, value in entries.items() if name in (element.constants or {})}
    states = {name: value for name, value in entries.items() if name not in constants}
    if element.states is None and element.constants is None:
        members.values = {**(element.values or {}), **entries}
    if states and (element.states is not None or element.constants is not None):
        members.states = {**(element.states or {}), **states}
    if constants:
        members.constants = {**(element.constants or {}), **constants, MEMBERS: size}
    elif element.constants is not None and MEMBERS in element.constants:
        members.constants = {**element.constants, MEMBERS: size}
    return members


def _get_member_constants(interaction: BaseInteraction) -> set[str]:
    """Return the names of the constants per member of an interaction.

    They are the constants shaped by one role, such as `r` of `PerMember('target')`, which hold the one value of a
    single element and one value per member of a group.
    """
    return {
        name
        for name, fields in interaction.get_declarations().items()
        if fields['kind'] == 'constant' and len(fields.get('shape') or ()) == 1
    }


def _check_member_shapes(problem: BaseProblem, values: Mapping[str, npt.ArrayLike], size: int) -> None:
    """Raise an error for per-member values of the wrong shape.

    The values of a path need one row per member of the shape of the path.

    Args:
        problem:
            The compiled problem of the original system.

        values:
            The per-member values by dotted path without indices.

        size:
            The number of members.

    Raises:
        ValidationError:
            The values of a state or a constant do not have the shape `(size, *shape)` of its path.
    """
    for path, value in values.items():
        layout = _find_layout(problem, path)
        if layout is None:
            continue
        shape, needed = np.shape(value), (size, *layout.get_entry(path).shape)
        if shape != needed:
            error_msg = (
                f'The values of {path} have shape {shape}, but {size} members of shape {needed[1:]} need shape '
                f'{needed}. Name the components of a vector state by indexed paths, such as {path}[0].'
            )
            raise ValidationError(error_msg)


def _replicate_prepared(system: System, size: int, values: Mapping[str, npt.ArrayLike] | None = None) -> System:
    """Return a system whose single elements become elements of many members.

    Every element of the `System` takes `size` members, which start from the values of the element, except the dotted
    paths given in `values`, which take one value per member. A path may also name a constant per member of an
    interaction, such as `logistic.r` of a map, which then holds one value per member of the group its role binds.

    Args:
        system:
            The system of single elements and their interactions, without nested systems.

        size:
            The number of members of every element.

        values:
            A mapping from dotted path of a value of an element, of its starting derivative such as `"ball.x'"`, or of
            a constant per member of an interaction, to its per-member values, one row per member.

    Returns:
        system:
            The replicated system, with clones of the interactions of the original.

    Raises:
        ValidationError:
            The system has nested systems or elements of many members, a path is not a value of an element, or its
            values do not have one row per member.
    """
    plain = all(
        isinstance(element, GenericElement)
        and element.n_members is None
        and {**(element.states or {}), **(element.constants or {})}.get(MEMBERS) is None
        and element.space is None
        and element.on is None
        for element in system._get_elements()
    )
    if system._get_systems() or not plain:
        error_msg = (
            f'Only systems of single elements and their interactions replicate, but {system.label!r} has nested '
            'systems or elements of many members. Build the ensemble as an element with '
            "`constants={'n_members': n}` instead."
        )
        raise ValidationError(error_msg)
    names = {element.label: _get_value_names(element) for element in system._get_elements()}
    names.update({interaction.label: _get_member_constants(interaction) for interaction in system._get_interactions()})
    by_label: dict[str, dict[str, object]] = {label: {} for label in names}
    for path, value in (values or {}).items():
        label, _, name = path.partition('.')
        if label not in names or name.rstrip("'") not in names[label]:
            available = ', '.join(f'{item}.{field}' for item, fields in names.items() for field in sorted(fields))
            error_msg = (
                f'{path} is not a value of an element or a constant per member of an interaction of the system. '
                f'Available paths are: {available}.'
            )
            raise ValidationError(error_msg)
        array = np.asarray(value)
        if array.ndim == 0 or array.shape[0] != size:
            error_msg = f'The values of {path} have shape {array.shape}, but they need one row per member, {size} rows.'
            raise ValidationError(error_msg)
        by_label[label][name] = array
    elements = [_get_members(element, size, by_label[element.label]) for element in system._get_elements()]
    return System(
        system.label,
        components=[
            *elements,
            *[
                clone(interaction).set_params(**by_label[interaction.label])
                for interaction in system._get_interactions()
            ],
        ],
        space=system.space,
        solver=system.solver,
        solver_params=system.solver_params,
        backend=system.backend,
        backend_params=system.backend_params,
    )


def _run_replicated(
    source: SystemSource,
    values: Mapping[str, npt.ArrayLike],
    horizon: Horizon | None,
    random_state: int | np.random.Generator | None,
) -> tuple[TrajectoryResult, System]:
    """Return one run of a replicated system, and the prepared original.

    The system is replicated once per value of every path.

    Args:
        source:
            The system, or the factory of systems.

        values:
            The per-member values by dotted path, where an indexed path such as `bob.x[1]` gives one component of the
            values of its base path.

        horizon:
            The end time or the frame times of the run.

        random_state:
            The seed or the generator of the run.

    Returns:
        trajectory:
            The trajectory of the replicated system.

        original:
            The prepared `System` of the original, which reads one member of the trajectory.

    Raises:
        ValidationError:
            No horizon is given, an indexed path names no component, or the values of a path do not have one row per
            member of its shape.
    """
    system = build_system(_check_source(source), {})
    size = len(np.asarray(next(iter(values.values()))))
    if horizon is None:
        error_msg = f'{type(system).__name__} runs to the horizon of the call. Pass `horizon`, such as `horizon=10`.'
        raise ValidationError(error_msg)
    original = system.prepare().system_
    if not isinstance(original, System):
        error_msg = f'{type(system).__name__} prepares no System, so it does not replicate.'
        raise ValidationError(error_msg)
    problem = get_problem(original)
    columns = _gather_indexed(problem, values, size=size)
    _check_member_shapes(problem, columns, size)
    replicated = _replicate_prepared(original, size, columns)
    trajectory = replicated.set_params(random_state=random_state).prepare().simulate(horizon)
    return trajectory, original
