"""Record the named draws and jump firings of a run, or replay recorded ones."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression
from scipy import stats

from ...base import BaseConfig
from ...components.laws.utils._draws import PARAMETERS, draws_in
from ...errors import ValidationError
from ...types import Array, IntArray


@dataclass(frozen=True)
class _Draw:
    """A random draw in an expression, with its distribution and its name.

    The engine builds it from the fields of a call of `draw`, such as `draw('flip', 'bernoulli', p=0.5)`. The
    distribution is the name of a distribution of `scipy.stats` or `'categorical'`, and the keywords name the
    arguments in their order. Every backend draws the distributions of `DrawKind` itself, and samples any other one
    with its `rvs` method. The arguments and the symbolic call are those of the expression it was found in, empty for
    the draw of a function. With a temperature, a Bernoulli or categorical draw is replaced by a smooth draw that the
    JAX backend can take derivatives through, and `hard` gives the exact value with the derivatives of the smooth draw.
    """

    distribution: str
    name: str
    keywords: tuple[str, ...] = ()
    arguments: tuple[Expression, ...] = ()
    call: Expression | None = None
    temperature: float | None = None
    hard: bool = False

    @classmethod
    def _get_all_in(cls, expression: object) -> list[Self]:
        """Return every random draw of an expression, each call listed once, outer draws first."""
        return [cls(**vars(fields)) for fields in draws_in(expression)]

    @property
    def sampled(self) -> bool:
        """Whether the `rvs` method of its distribution of `scipy.stats` samples the draw."""
        return self.distribution not in PARAMETERS

    @property
    def parameters(self) -> dict[str, Expression]:
        """Arguments of a sampled draw by keyword, empty for a distribution of `DrawKind`."""
        return dict(zip(self.keywords, self.arguments, strict=True)) if self.sampled else {}


@dataclass(frozen=True)
class _DrawRecord:
    """A record of the values a run drew under one name, with their distribution.

    Args:
        distribution:
            The name of the distribution of `scipy.stats` of the draws, or `'categorical'`.

        steps:
            The step of the run every value was drawn in.

        values:
            The drawn values, in the order the run drew them.

        arguments:
            The value of every argument of the distribution per drawn value, by keyword, such as `loc` and
            `scale` of a normal or uniform draw, `p` of a Bernoulli draw, `weights` of a categorical draw with one row
            per value, and the keywords of any other draw from `scipy.stats`.
    """

    distribution: str
    steps: Array
    values: Array
    arguments: Mapping[str, Array]


@dataclass(frozen=True)
class _DrawLog:
    """A record of the named draws and jumps of one run, with their log-probability.

    A run records it with `simulate(record_draws=True)` and replays it with `simulate(replay=trajectory)`.

    Args:
        draws:
            The values of every named draw of the run, by the path of its owner and its name, such as
            `walker.kick`.

        firing_times:
            The time of every firing of a jump law, in order.

        firing_laws:
            The index of the jump law of every firing, in the order of the propensities of the problem.

        log_probability:
            The total log-probability of the draws and the firings under the parameters of the run.
    """

    draws: Mapping[str, _DrawRecord]
    firing_times: Array
    firing_laws: IntArray
    log_probability: float


class DrawRecorder(BaseConfig[None, int]):
    """A recorder of the named draws and jumps of a run, which also replays them.

    A run that records keeps every value it draws by name and step, with the arguments of its distribution, and every
    firing of a jump law with its time. A run that replays a log takes every draw and firing from it instead and sums
    the log probability of the forced values under its own parameters, which tells how likely the recorded run is under
    new parameters. `prepare()` forgets earlier draws and `run(step)` moves to the step the next draws fall in. It
    replays the moves of a random walker, the trades of a market, and the infections of an epidemic.

    Read more in the user guide, under Calibrate.

    Args:
        replay:
            The log to replay, or `None` to record.

    Attributes:
        step_:
            The step of the run the next draws fall in.

        log_probability_:
            The total log-probability of the draws and firings so far.

    See Also:
        DrawKernel: Draws the random numbers of update laws.

    Examples:
        >>> from skcomplex.core.engine.problems._draw_recorder import DrawRecorder
        >>> recorder = DrawRecorder().prepare().run(1)
        >>> recorder.step_, recorder.log_probability_
        (1, 0.0)
    """

    step_: int
    log_probability_: float

    def __init__(self, replay: _DrawLog | None = None) -> None:
        self.replay = replay

    @staticmethod
    def _check_replay(replay: _DrawLog) -> None:
        """Raise an error for a log whose lengths differ or whose times decrease."""
        if len(replay.firing_times) != len(replay.firing_laws):
            error_msg = 'The firings hold times and laws of different lengths.'
            raise ValidationError(error_msg)
        if np.any(np.diff(replay.firing_times) < 0):
            error_msg = 'The firing times must not decrease.'
            raise ValidationError(error_msg)
        for record in replay.draws.values():
            lengths = {len(record.steps), len(record.values), *(len(item) for item in record.arguments.values())}
            if len(lengths) > 1:
                error_msg = (
                    f'The draws of the distribution {record.distribution} hold steps, values, and arguments of '
                    'different lengths.'
                )
                raise ValidationError(error_msg)

    def _prepare(self, context: None) -> None:
        """Forget earlier draws and firings and check the log to replay."""
        if self.replay is not None:
            self._check_replay(self.replay)
        self.step_ = 0
        self.log_probability_ = 0.0
        self._kinds: dict[str, _Draw] = {}
        self._steps: dict[str, list[Array]] = defaultdict(list)
        self._values: dict[str, list[Array]] = defaultdict(list)
        self._arguments: dict[str, list[dict[str, Array]]] = defaultdict(list)
        self._cursors: dict[str, int] = defaultdict(int)
        self._firings: list[tuple[float, int]] = []
        self._firing_cursor = 0

    def _run(self, inputs: int | None) -> None:
        """Move the recorder to the step the next draws fall in."""
        self.step_ = 0 if inputs is None else int(inputs)

    @property
    def replaying(self) -> bool:
        """Whether the recorder replays a log."""
        return self.replay is not None

    def _get_forced(self, label: str, size: int) -> Array:
        """Return the recorded values of the next draw of a name.

        Args:
            label:
                The name of the draw, the path of its owner and its name.

            size:
                The number of values the draw takes.

        Returns:
            values:
                The recorded values.

        Raises:
            ValidationError:
                The log has no draws of the name, or its next values do not belong to the current step.
        """
        replay = self.replay
        if replay is None:
            error_msg = 'The recorder records, so it forces no draws.'
            raise ValidationError(error_msg)
        record = replay.draws.get(label)
        if record is None:
            error_msg = (
                f'The system draws {label!r}, which the replayed trajectory lacks. The trajectory holds the draws '
                f'{", ".join(sorted(replay.draws)) or "none"}.'
            )
            raise ValidationError(error_msg)
        start = self._cursors[label]
        steps = np.asarray(record.steps[start : start + size])
        if steps.size < size or np.any(steps != self.step_):
            error_msg = (
                f'At step {self.step_} the system draws {size} values of {label!r}, but the replayed trajectory holds '
                f'{int(np.sum(steps == self.step_))} at that step. Replay a trajectory of a run with the same draws.'
            )
            raise ValidationError(error_msg)
        self._cursors[label] = start + size
        return np.asarray(record.values[start : start + size], dtype=float)

    @staticmethod
    def _get_keywords(draw: _Draw) -> tuple[str, ...]:
        """Return the keywords of the arguments of a draw."""
        if draw.distribution == 'categorical':
            return ('weights',)
        return draw.keywords

    @staticmethod
    def _get_named(draw: _Draw, arguments: Sequence[npt.ArrayLike], size: int) -> dict[str, Array]:
        """Return the arguments of a draw by keyword, one value or row per drawn value."""
        columns = [np.broadcast_to(np.asarray(item, dtype=float), (size,)) for item in arguments]
        if draw.distribution == 'categorical':
            return {'weights': np.stack(columns, axis=-1)}
        return dict(zip(DrawRecorder._get_keywords(draw), columns, strict=True))

    @staticmethod
    def _log_probability(draw: _Draw, named: dict[str, Array], values: Array) -> float:
        """Return the total log-probability of values under the arguments of a draw."""
        with np.errstate(divide='ignore', invalid='ignore'):
            if draw.distribution in {'uniform', 'norm'}:
                logs = getattr(stats, draw.distribution).logpdf(values, named['loc'], named['scale'])
            elif draw.distribution == 'bernoulli':
                logs = stats.bernoulli.logpmf(values, np.clip(named['p'], 0.0, 1.0))
            elif draw.distribution == 'categorical':
                weights = named['weights']
                chosen = weights[np.arange(values.size), values.astype(int)]
                logs = np.log(chosen / weights.sum(axis=-1))
            else:
                distribution = getattr(stats, draw.distribution)
                density = distribution.logpmf if isinstance(distribution, stats.rv_discrete) else distribution.logpdf
                logs = density(values, **named)
        return float(np.sum(logs))

    def draw(self, label: str, draw: _Draw, arguments: Sequence[npt.ArrayLike], values: Array) -> Array:
        """Record the values of a named draw, or return the recorded ones of a replay.

        The caller samples the values first, so a replay takes the same random numbers from the generator as the
        recorded run and every draw that is not named, such as the order of agents, stays the same.

        Args:
            label:
                The path of the owner and the name of the draw, such as `walker.kick`.

            draw:
                The draw, with its kind and distribution.

            arguments:
                The values of the arguments of the distribution, in the order of the draw, numbers or arrays with one
                value per drawn value.

            values:
                The freshly sampled values.

        Returns:
            values:
                The sampled values, or the recorded ones of a replay.

        Raises:
            ValidationError:
                A replay has no recorded values of the draw at the current step.
        """
        size = int(np.size(values))
        if self.replaying:
            values = self._get_forced(label, size)
        named = self._get_named(draw, arguments, size)
        self.log_probability_ += self._log_probability(draw, named, np.asarray(values, dtype=float))
        self._kinds[label] = draw
        self._steps[label].append(np.full(size, self.step_))
        self._values[label].append(np.asarray(values, dtype=float).reshape(size))
        self._arguments[label].append(named)
        return np.asarray(values, dtype=float)

    def get_firings(self, t: float, until: float) -> list[tuple[float, int]]:
        """Return the recorded firings after a time and up to another, in order.

        Args:
            t:
                The time after which the firings fall.

            until:
                The time up to which they fall.

        Returns:
            firings:
                The time and the law of every firing.
        """
        replay = self.replay
        if replay is None:
            return []
        times, laws = replay.firing_times, replay.firing_laws
        found = []
        while self._firing_cursor < len(times) and times[self._firing_cursor] <= until:
            time = float(times[self._firing_cursor])
            if time > t:
                found.append((time, int(laws[self._firing_cursor])))
            self._firing_cursor += 1
        return found

    def record_firing(self, time: float, law: int, log_probability: float) -> None:
        """Record a firing of a jump law with the log-probability it adds.

        Args:
            time:
                The time of the firing.

            law:
                The index of the jump law.

            log_probability:
                The log-probability the firing and the waiting before it add.
        """
        self._firings.append((time, law))
        self.add_log_probability(log_probability)

    def add_log_probability(self, value: float) -> None:
        """Add a log-probability to the total.

        Args:
            value:
                The log-probability.
        """
        self.log_probability_ += value

    @property
    def log_(self) -> _DrawLog:
        """Log of the draws and firings so far."""
        draws = {}
        for label, draw in self._kinds.items():
            keywords = self._get_keywords(draw)
            arguments = {
                keyword: np.concatenate([item[keyword] for item in self._arguments[label]]) for keyword in keywords
            }
            draws[label] = _DrawRecord(
                draw.distribution,
                np.concatenate(self._steps[label]),
                np.concatenate(self._values[label]),
                arguments,
            )
        times = np.asarray([time for time, _ in self._firings], dtype=float)
        laws = np.asarray([law for _, law in self._firings], dtype=np.int64)
        return _DrawLog(draws, times, laws, self.log_probability_)
