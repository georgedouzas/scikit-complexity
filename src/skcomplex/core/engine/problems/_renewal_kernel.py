"""Renewal law compiled into the draws, resets, and waiting times of members."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ...errors import SolverError, ValidationError
from ...types import Array, Indices
from .._enums import ReadKind
from ..types import Drawn
from ._base import BaseKernel, BaseRecord
from ._draw_kernel import DrawKernel
from ._draw_recorder import _Draw
from ._expression_printer import ExpressionPrinter
from ._reference import Reference
from ._run_state import RunState

READ_SOURCES = frozenset({ReadKind.SINGLE, ReadKind.MEMBER})


type MemberFunction = tuple[Callable[..., object], tuple[Reference | str, ...]]
"""Function of the states and parameters of renewing members and of the values drawn for them, with its readers."""

type Sampler = tuple[_Draw, MemberFunction]
"""Draw of a renewal law with the function of its arguments."""


@dataclass(frozen=True)
class _RenewalRecord(BaseRecord):
    """The renewals of one renewal law that fired in one pass.

    It holds the label of the law, the time and the member of each renewal, such as the walkers that jumped, and the
    states before and after. It records the jumps of walkers in a glass, the spikes of neurons, and the repairs of
    machines.

    Read more in the user guide, under Analyse.

    Args:
        label:
            The name of the renewal law.

        times:
            The time of every renewal.

        members:
            The member of every renewal.

        before:
            The states of every renewing member before its reset, one row per renewal and one column per state.

        after:
            The states of every renewing member after its reset.

        states:
            The dotted state name, with the component of a vector state, of every column.

    See Also:
        BaseRecord: The base of every record.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import JumpLaw
        >>> from skcomplex.core.components.laws.utils import draw
        >>> from skcomplex.core.systems import System
        >>> def laws(s):
        ...     step = {s.target.x: s.target.x + draw('step', 'norm')}
        ...     return [JumpLaw(waiting=draw('wait', 'pareto', b=0.5), reset=step, label='jumps')]
        >>> jumps = Interaction('jumps', roles={'target': 'walkers'}, laws=laws)
        >>> walkers = Element('walkers', values={'x': 0.0}, n_members=3)
        >>> system = System(elements=[walkers], interactions=[jumps], random_state=0)
        >>> trajectory = system.prepare().simulate(horizon=10)
        >>> type(trajectory.events[0]).__name__, trajectory.events[0].label
        ('_RenewalRecord', 'jumps')
    """

    label: str
    times: Array
    members: npt.NDArray[np.intp]
    before: Array
    after: Array
    states: tuple[str, ...]

    @property
    def time(self) -> float:
        """Time of the last renewal of the pass."""
        return float(np.max(self.times))


class RenewalKernel(BaseKernel):
    """A kernel of a renewal law: every member renews itself after a random wait.

    Every member of a group waits a random time, drawn from a distribution that may read its values, then renews, such
    as a sample observed again or a neuron that fires and resets, and draws its next waiting time. The kernel gives the
    next renewal time of every member, and the solver renews the members that are due, each at its own time. It renews
    the observations of a sample, the firings of neurons, and the repairs of machines.

    Read more in the user guide, under Solvers.

    Args:
        label:
            The name of the renewal law.

        members:
            The number of members that renew on their own clocks.

        counts:
            The flat index of the hidden state that counts the renewals of every member.

        states:
            The flat indices of the states of every member that records keep, one row per member.

        names:
            The dotted state name and the component of every column of `states`.

        targets:
            The flat indices the reset writes, one row per reset component and one column per member.

        reset:
            The function of the renewing members that returns the value of every reset component, or `None`.

        waiting:
            The function of the renewing members that returns their next waiting times.

        before:
            The draws of the reset, taken before it.

        after:
            The draws of the waiting time alone, taken after the reset.

        sampler:
            A function `f(random_state, size=, t=, **values)` that returns the waiting times, or `None` for a
            symbolic one. It receives the random stream, the number of renewing members, their times, and their
            values by name.

        reads:
            The states and parameters of the renewing members that a sampler receives, by name.

    Attributes:
        values_:
            The next renewal time of every member of the last run.

    See Also:
        EventKernel: Changes the state when a condition crosses zero.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import JumpLaw
        >>> from skcomplex.core.components.laws.utils import draw
        >>> from skcomplex.core.systems import System
        >>> def laws(s):
        ...     step = {s.target.x: s.target.x + draw('step', 'norm')}
        ...     return [JumpLaw(waiting=draw('wait', 'pareto', b=0.5), reset=step, label='jumps')]
        >>> jumps = Interaction('jumps', roles={'target': 'walkers'}, laws=laws)
        >>> walkers = Element('walkers', values={'x': 0.0}, n_members=3)
        >>> system = System(elements=[walkers], interactions=[jumps], random_state=0)
        >>> kernel = system.prepare().simulate(horizon=0).problem.renewals[0]
        >>> kernel.label, kernel.members
        ('jumps', 3)
    """

    values_: Array

    def __init__(
        self,
        label: str,
        members: int,
        counts: Indices,
        states: Indices,
        names: tuple[str, ...],
        *,
        targets: Indices,
        reset: MemberFunction | None,
        waiting: MemberFunction,
        before: tuple[Sampler, ...],
        after: tuple[Sampler, ...],
        sampler: Callable[..., npt.ArrayLike] | None = None,
        reads: Mapping[str, Reference] | None = None,
    ) -> None:
        self.label = label
        self.members = members
        self.counts = counts
        self.states = states
        self.names = names
        self.targets = targets
        self.reset = reset
        self.waiting = waiting
        self.before = before
        self.after = after
        self.sampler = sampler
        self.reads = reads

    @staticmethod
    def _evaluate(
        function: MemberFunction,
        times: Array,
        x: Array,
        p: Array,
        fired: Indices,
        *,
        drawn: Drawn,
    ) -> list[Array]:
        """Return the value of every expression of a member function."""
        compiled, readers = function
        arguments = []
        for reader in readers:
            if isinstance(reader, str):
                arguments.append(drawn[reader])
                continue
            column = reader.get_column_of(x, p)
            arguments.append(column[fired] if reader.source is ReadKind.MEMBER else column)
        values = ExpressionPrinter._get_values_of(compiled(times, *arguments))
        return [np.broadcast_to(np.asarray(value, dtype=float), fired.shape).copy() for value in values]

    def _sample(
        self,
        samplers: tuple[Sampler, ...],
        times: Array,
        x: Array,
        p: Array,
        fired: Indices,
        *,
        drawn: Drawn,
        rng: np.random.Generator,
    ) -> None:
        """Draw a value of every sampler for every renewing member."""
        for draw, arguments in samplers:
            values = self._evaluate(arguments, times, x, p, fired, drawn=drawn) if draw.arguments else []
            drawn[draw.name] = DrawKernel._sample_draw(draw, values, fired.size, rng)

    def _get_sampled(self, times: Array, x: Array, p: Array, fired: Indices, *, rng: np.random.Generator) -> Array:
        """Return the waiting times a function draws for the renewing members."""
        if self.sampler is None:
            error_msg = f'The renewal law {self.label} has no function of its waiting time.'
            raise ValidationError(error_msg)
        values = {
            name: reader.get_column_of(x, p)[fired] if reader.source is ReadKind.MEMBER else reader.get_column_of(x, p)
            for name, reader in (self.reads or {}).items()
        }
        found = self.sampler(rng, size=fired.size, t=times, **values)
        return np.broadcast_to(np.asarray(found, dtype=float), fired.shape).copy()

    def _wait(
        self,
        times: Array,
        x: Array,
        p: Array,
        fired: Indices,
        *,
        drawn: Drawn,
        rng: np.random.Generator,
    ) -> Array:
        """Return the next renewal times of members from their states."""
        self._sample(self.after, times, x, p, fired, drawn=drawn, rng=rng)
        waiting = (
            self._evaluate(self.waiting, times, x, p, fired, drawn=drawn)[0]
            if self.sampler is None
            else self._get_sampled(times, x, p, fired, rng=rng)
        )
        if not np.all(waiting >= 0):
            error_msg = (
                f'The renewal law {self.label} drew the waiting time {waiting[~(waiting >= 0)][0]}, but waiting '
                'times must be nonnegative. Draw them from a distribution with nonnegative support.'
            )
            raise SolverError(error_msg)
        return times + waiting

    def _apply(self, inputs: RunState | None) -> None:
        """Set the next renewal time of every member, drawn from the state.

        It is drawn as if every member renewed at its time.
        """
        state = self._get_state_of(inputs)
        x, p, rng = state.x, state.p, self._get_generator_of(state)
        fired = np.arange(self.members, dtype=np.intp)
        times = np.full(self.members, state.t)
        drawn: Drawn = {}
        self._sample(self.before, times, x, p, fired, drawn=drawn, rng=rng)
        self.values_ = self._wait(times, x, p, fired, drawn=drawn, rng=rng)

    def _fire(
        self,
        times: Array,
        fired: Indices,
        x: Array,
        p: Array,
        rng: np.random.Generator,
    ) -> tuple[Array, Array, _RenewalRecord]:
        """Renew members at their times."""
        drawn: Drawn = {}
        self._sample(self.before, times, x, p, fired, drawn=drawn, rng=rng)
        state = x.copy()
        if self.reset is not None:
            for place, value in zip(
                self.targets,
                self._evaluate(self.reset, times, x, p, fired, drawn=drawn),
                strict=True,
            ):
                state[place[fired]] = value
        state[self.counts[fired]] += 1
        following = self._wait(times, state, p, fired, drawn=drawn, rng=rng)
        record = _RenewalRecord(
            self.label,
            times.copy(),
            fired.copy(),
            x[self.states[fired]],
            state[self.states[fired]],
            self.names,
        )
        return state, following, record
