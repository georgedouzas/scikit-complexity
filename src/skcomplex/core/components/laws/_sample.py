"""Define the law of a Monte Carlo sweep that samples states by moves."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass

from ..._tags import LawTags, Tags
from ...enums import MoveKind, SamplerKind, ScheduleKind
from ...errors import ValidationError
from ._base import BaseLaw

SWEEPS = (ScheduleKind.CHECKERBOARD, ScheduleKind.RANDOM_SEQUENTIAL, ScheduleKind.COLORED, ScheduleKind.AUTO)


@dataclass(frozen=True)
class _SiteObjective:
    """The cost of one site of a lattice.

    It is every term of the total cost that reads the value of the site.
    The expression reads the neighbours of `over` with `neighbors`, and the change of a move is the cost at the
    proposed value less the cost at the current value.
    """

    expression: object
    over: object


@dataclass(frozen=True)
class _Move:
    """The change a Monte Carlo sweep proposes for the value of a site.

    The kind is a `MoveKind`, `values` are what a random-value move draws from, `width` is the largest change of a
    rotation or the standard deviation of a Gaussian move, and `function(values, random)` proposes the values of a
    function move.
    """

    target: object
    kind: str = 'flip'
    values: tuple[float, ...] = ()
    width: float = 0.0
    function: Callable[..., object] | None = None


@dataclass(frozen=True)
class _Sampler:
    """The rule that keeps or rejects the moves of a Monte Carlo sweep.

    It decides at an intensity, in the order of a schedule.
    The kind is a `SamplerKind` and the schedule one of `SWEEPS` of the `ScheduleKind` vocabulary.
    """

    kind: str = 'metropolis'
    intensity: object = 1.0
    schedule: str = 'checkerboard'


@dataclass(frozen=True)
class _SampleLaw(BaseLaw):
    """A law of a Monte Carlo sweep that samples states by proposed moves.

    In each unit of time the law makes one sweep. It proposes moves and accepts them by the change of `objective`, so
    the states follow the distribution of a Markov chain Monte Carlo method.

    Unlike `UpdateLaw`, which sets the next value by a rule, it proposes values and accepts or rejects them. Choose it
    when the states follow a Boltzmann distribution of an energy.

    It appears in many fields. Spins of a magnet in the Ising model, cells in the cellular Potts model, and residents in
    a model of segregation are sampled this way.

    Args:
        objective:
            The local objective of a site and its neighbourhood.

        move:
            The move proposed at a site.

        sampler:
            The acceptance of moves, with its intensity and schedule, or `None` for Metropolis acceptance at the
            parameter `intensity` of the element.

        label:
            The name of the law, or the empty string for a law without one.
    """

    objective: _SiteObjective
    move: _Move
    sampler: _Sampler | None = None
    _: KW_ONLY
    label: str = ''

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the law in messages, the class users write it with."""
        return 'ObjectiveLaw'

    def _get_targets(self) -> tuple[object, ...]:
        """Return the lattice state the moves change."""
        return (self.move.target,)

    @classmethod
    def _get_tags(cls) -> Tags:
        """Return the tags of the law: the update kind, the sampling form, and discrete time on sites."""
        return Tags(
            'law',
            law_tags=LawTags(
                'update',
                'sampling',
                time=frozenset({'discrete'}),
                space=frozenset({'lattice', 'phase space', 'network', 'hypergraph', 'cell complex'}),
                draws=True,
            ),
        )

    def _check(self) -> None:
        """Raise an error for a bad move, sampler, or schedule.

        Raises:
            ValidationError:
                The kind of move is unknown, a function move has no callable function, or the kind of sampler or the
                schedule is unknown.
        """
        super()._check()
        self._check_move()
        self._check_sampler()

    def _check_move(self) -> None:
        """Raise an error for an unknown move, or a function move without a function."""
        if self.move.kind not in MoveKind:
            error_msg = f'Unknown move {self.move.kind!r}. Use one of {", ".join(MoveKind)}.'
            raise ValidationError(error_msg)
        if self.move.kind == 'function' and not callable(self.move.function):
            error_msg = f'A function move proposes values by a callable function, but got {self.move.function!r}.'
            raise ValidationError(error_msg)

    def _check_sampler(self) -> None:
        """Raise an error for an unknown kind of sampler or schedule."""
        if self.sampler is None:
            return
        if self.sampler.kind not in SamplerKind:
            error_msg = f'Unknown sampler {self.sampler.kind!r}. Use one of {", ".join(SamplerKind)}.'
            raise ValidationError(error_msg)
        if self.sampler.schedule not in SWEEPS:
            error_msg = f'Unknown Monte Carlo schedule {self.sampler.schedule!r}. Use one of {", ".join(SWEEPS)}.'
            raise ValidationError(error_msg)
