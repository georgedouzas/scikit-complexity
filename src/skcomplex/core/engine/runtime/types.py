"""Define the protocols of the systems and records that a run reads."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Protocol

from ..problems import BaseProblem


class ProblemRecordProtocol(Protocol):
    """A protocol of a record of a run that holds the problem it ran.

    A record such as a trajectory holds the compiled problem of its run, whose layouts name the states and parameters,
    such as the size of a population, the heading of a bird, or the price of a market.

    Read more in the user guide, under Simulate.

    See Also:
        TrajectoryResult: The record of a run that `simulate` returns.

    Examples:
        >>> from skcomplex.core.engine.runtime.types import ProblemRecordProtocol
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> record: ProblemRecordProtocol = LogisticGrowthSystem().prepare().simulate(until=0)
        >>> record.problem.states.names
        ['population.x']
    """

    @property
    def problem(self) -> BaseProblem:
        """The compiled problem of the run."""
        ...


class SimulatorProtocol(Protocol):
    """A protocol of a prepared system that simulates, which a trajectory reads.

    A ready-made system or a `System` satisfies it once prepared, and `TrajectoryResult.get_member` reads the layout of
    one member from a run of no length, for an epidemic, a flock, or a market alike.

    Read more in the user guide, under Simulate.

    See Also:
        TrajectoryResult: The record whose members it lays out.

    Examples:
        >>> from skcomplex.core.engine.runtime.types import SimulatorProtocol
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> system: SimulatorProtocol = LogisticGrowthSystem().prepare()
        >>> system.simulate(until=0).problem.states.names
        ['population.x']
    """

    def simulate(self, until: float | None = None) -> ProblemRecordProtocol:
        """Simulate the prepared system until a time.

        Args:
            until:
                The end time.

        Returns:
            record:
                The record of the run.
        """
        ...
