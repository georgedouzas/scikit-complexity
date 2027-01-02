"""Define the relaxation of a state, driven once per step and relaxed until stable."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from sage.all__sagemath_symbolics import SR, Expression, var

from ....errors import ValidationError
from .._base import BaseTerm
from .._law import BaseLaw
from ._operators import _OperatorFunction

RELAXATIONS: dict[str, _Relaxation] = {}


@dataclass(frozen=True)
class _Relaxation:
    """Relaxation that a call of `relax` names.

    Args:
        rules:
            The laws applied in turn until the state is stable.

        stable:
            The function of the arrays of the targets of the rules that returns whether the state is stable.

        drive:
            The laws applied once per step before the relaxation.

        activity:
            The function of the arrays of the targets that marks the active members of an iteration, or `None` to count
            the members that change.

        max_iter:
            The largest number of iterations in one step.
    """

    rules: tuple[BaseTerm, ...]
    stable: Callable[..., bool]
    drive: tuple[BaseTerm, ...] = ()
    activity: Callable[..., object] | None = None
    max_iter: int = 100_000


class _RelaxFunction(_OperatorFunction):
    """Relaxation of a state, printed with the state alone."""

    def _print_(self, state: Expression, relaxation: Expression) -> str:
        """Return the relaxation call with the state it relaxes."""
        del relaxation
        return f'relax({state})'


RELAX = _RelaxFunction('relax', nargs=2)


def _get_terms(laws: object) -> tuple[BaseTerm, ...]:
    """Return the terms of a law or a sequence of laws, each law lowered and checked."""
    given = (laws,) if isinstance(laws, BaseLaw | BaseTerm) else tuple(laws) if isinstance(laws, Sequence) else (laws,)
    terms: list[BaseTerm] = []
    for law in given:
        if isinstance(law, BaseLaw):
            law._check()
            terms += law._get_terms()
        elif isinstance(law, BaseTerm):
            terms.append(law)
        else:
            error_msg = 'The rules and the drive of a relaxation must be laws, such as a `DynamicLaw` with an `update`.'
            raise ValidationError(error_msg)
    return tuple(terms)


def relax(
    state: object,
    rules: BaseLaw | BaseTerm | Sequence[BaseLaw | BaseTerm],
    stable: Callable[..., bool],
    *,
    drive: BaseLaw | BaseTerm | Sequence[BaseLaw | BaseTerm] = (),
    activity: Callable[..., object] | None = None,
    max_iter: int = 100_000,
) -> Expression:
    """Return a state after a push and the rules that settle it until it is stable.

    In one step of an `UpdateTerm`, the `drive` laws run once, then the `rules` run in turn again and again until
    `stable` holds, so a slow push and the fast cascade it starts fit in one step, such as
    `relax(height, topple, stable, drive=grain)` for a sandpile that gets one grain per step. Every cascade that changes
    the state is recorded as an event under the label of the update law, with its size, the number of member updates,
    its duration, the number of rounds, its area, the number of distinct members updated, and its profile, the member
    updates of every round, which sums to the size. A member update is a member that changes in a round, or one that
    `activity` marks as active. The profiles are the shapes of the avalanches that `events(records, kind='excursions')`
    returns, and `events(records, kind='activity')` joins them into the activity of every round in fast time. It gives
    the avalanches of a sandpile, the spread of a forest fire after lightning, and the slips along a fault in an
    earthquake.

    Read more in the user guide, under Laws.

    Args:
        state:
            The symbol of the state on a lattice that the update law sets.

        rules:
            The law, or the laws applied in turn, that relax the state, such as local rules or array updates.

        stable:
            A function of the arrays of the targets of the rules, in lattice shape, that returns whether the state is
            stable.

        drive:
            The law, or the laws, applied once per step before the relaxation, such as local rules or array updates.

        activity:
            A function of the arrays of the targets that returns a boolean array of the active members of a round, or
            `None` to count the members that change.

        max_iter:
            The largest number of rounds in one step.

    Returns:
        relaxation:
            The unevaluated relaxation, the value of an `UpdateTerm` of the state.

    Raises:
        ValidationError:
            No rule settles the state, or a rule or a drive is not a law.

    See Also:
        UpdateTerm: Sets the state to the relaxation once per step.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.components.laws import DynamicLaw
        >>> from skcomplex.components.laws.utils import relax
        >>> burn = DynamicLaw(target=var('fire'), update=lambda fire, **kwargs: fire, update_params={'arrays': True})
        >>> relax(var('fire'), burn, lambda fire: True)
        relax(fire)
    """
    rules = _get_terms(rules)
    drive = _get_terms(drive)
    if not rules:
        error_msg = 'A relaxation has no rules to settle the state with. Give it a `DynamicLaw` with an `update`.'
        raise ValidationError(error_msg)
    relaxation = _Relaxation(rules, stable, drive, activity, int(max_iter))
    name = f'_relaxation_{id(relaxation)}'
    RELAXATIONS[name] = relaxation
    return RELAX(SR(state), var(name))


def relaxation_of(value: object) -> _Relaxation | None:
    """Return the settings of the relaxation an update value calls, or `None`.

    It reads back what `relax` stored, the rules, the stability test, the drive, the activity, and the largest number of
    rounds, so the compiler can run the cascade of a step, and gives `None` for a value that is no relaxation, such as
    `fire + 1`. It finds the cascades of a sandpile, a forest fire, and an earthquake.

    Read more in the user guide, under Extend the library.

    Args:
        value:
            The value of an update law.

    Returns:
        relaxation:
            The settings of the relaxation, or `None`.

    See Also:
        relax: Builds the relaxations it reads.

    Examples:
        >>> from sage.all__sagemath_symbolics import var
        >>> from skcomplex.components.laws.utils._relaxations import relaxation_of
        >>> relaxation_of(var('fire') + 1) is None
        True
    """
    if not isinstance(value, Expression) or value.operator() != RELAX:
        return None
    return RELAXATIONS[str(value.operands()[1])]
