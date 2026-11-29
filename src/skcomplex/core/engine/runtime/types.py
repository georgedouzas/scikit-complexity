"""Define the protocols of the systems and records that a run reads."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from typing import Protocol

from ..problems import BaseProblemSpec


class ProblemRecordProtocol(Protocol):
    """A protocol of a record of a run that holds the problem it ran, such as a trajectory.

    Examples:
        >>> from skcomplex.core.engine.runtime.types import ProblemRecordProtocol
        >>> from skcomplex.systems.biology.ecology import LogisticGrowthSystem
        >>> record: ProblemRecordProtocol = LogisticGrowthSystem().prepare().simulate(until=0)
        >>> record.problem.states.names
        ['population.x']
    """

    @property
    def problem(self) -> BaseProblemSpec:
        """The compiled problem of the run."""
        ...


class SimulatorProtocol(Protocol):
    """A protocol of a prepared system that simulates, such as a ready-made system, which a trajectory reads.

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
