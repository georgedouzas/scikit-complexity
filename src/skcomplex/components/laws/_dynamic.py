"""Define the law that states how values change over time."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping

from ._law import BaseLaw


class DynamicLaw(BaseLaw):
    """A law that states how values change over time.

    It holds every term of a change of its `target`: a rate of change in continuous time, a random kick added to it,
    the next value or the change of a step in discrete time, jumps at random times or after a waiting time, and events
    that reset values when a condition crosses zero. A ball falls by `DynamicLaw(target=s.x.diff(s.t, 2), rate=-s.g)`,
    a population follows the logistic map by `DynamicLaw(target=s.n, update=s.r * s.n * (1 - s.n))`, and an infection
    moves one person at a time by `DynamicLaw(jumps={'infection': {'frequency': s.b * s.S * s.I, 'change': {s.S: -1,
    s.I: +1}}})`. Laws on the same value add up, so each cause of a change writes its own law.

    Read more in the user guide, under Laws.

    Args:
        target:
            The value that changes: a symbol, a derivative of it such as `x.diff(t, 2)`, the column of symbols of a
            vector value, a mapping from the symbol of each stock of a flow to the sign of its change, or the role of a
            group whose members run a rule. `None` for a law whose jumps or events name their own values.

        rate:
            The rate of change of `target` in continuous time, a symbolic expression, a `Call`, or a function
            `f(t, values)`.

        noise:
            The size of a random kick added to the change of `target` in continuous time.

        noise_params:
            The settings of the noise, `convention`, `process`, `conserved`, and `hurst`, or `None` for their defaults.

        update:
            The next value of `target` after one step of discrete time.

        increment:
            The change added to `target` at each step of discrete time, which adds to the changes of other laws.

        update_params:
            The settings of the update, `source`, `neighborhood`, `reads`, `rule`, `rule_params`, `arrays`, `score`,
            and `stochastic`, or `None` for their defaults.

        jumps:
            The jumps of the law keyed by name. Each is a dict of `frequency` in continuous time, `probability` in
            discrete time, or `waiting`, with `change` and `reset`.

        events:
            The events of the law keyed by name. Each is a dict of `when`, `reset`, `direction`, and `stop`.

        label:
            The name that solvers and trajectories give the law, or the empty string for none.

    See Also:
        StaticLaw: States which values are allowed or chosen.
        Interaction: Returns the laws of the elements its roles bind.

    Examples:
        >>> from sage.all__sagemath_symbolics import function, var
        >>> from skcomplex.components.laws import DynamicLaw
        >>> t, g = var('t g')
        >>> x = function('x')(t)
        >>> DynamicLaw(target=x.diff(t, 2), rate=-g).rate
        -g
    """

    def __init__(
        self,
        *,
        target: object = None,
        rate: object = None,
        noise: object = None,
        noise_params: Mapping[str, object] | None = None,
        update: object = None,
        increment: object = None,
        update_params: Mapping[str, object] | None = None,
        jumps: Mapping[str, Mapping[str, object]] | None = None,
        events: Mapping[str, Mapping[str, object]] | None = None,
        label: str = '',
    ) -> None:
        self.target = target
        self.rate = rate
        self.noise = noise
        self.noise_params = noise_params
        self.update = update
        self.increment = increment
        self.update_params = update_params
        self.jumps = jumps
        self.events = events
        self.label = label
