"""Record the frames of a simulation as a trajectory."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass

import numpy as np
import numpy.typing as npt
import xarray as xr
from scipy.spatial import cKDTree

from ...components.spaces import LatticeSpace
from ...types import AnyArray, Indices
from ..problems import (
    AgentSnapshotResult,
    BaseProblem,
    BaseRecord,
    Layout,
    NetworkSnapshotResult,
    Problem,
)
from ..problems._draw_recorder import _DrawLog
from ..problems._monte_carlo_kernel import MonteCarloKernel
from ..problems._rule_kernel import RuleKernel
from .types import SimulatorProtocol

FRAME_ROWS = 2
SPACE_AXES = ('x', 'y', 'z')


@dataclass(frozen=True)
class TrajectoryResult:
    """A result of a run, the values over time, which `simulate` returns.

    It holds the time of every frame and the values of the states and parameters at each, read by name with
    `get_values`, such as `trajectory.get_values('population.x')` for the size of a population at every frame. It also
    holds the agents, observables, and events of a run that has them. It records the spread of an epidemic, the path of
    a planet, and the prices of a market.

    Read more in the user guide, under Simulate.

    Args:
        problem:
            The compiled problem, which gives the names of the values.

        times:
            The time of each recorded frame.

        states:
            One row of state values per frame.

        parameters:
            One row of parameter values per frame.

        agents:
            One mapping from the path of a group of agents to its agents per frame, empty for problems without agents.

        reporters:
            One mapping from the dotted name of a reporter to its value per frame, empty for problems without reporters.

        observables:
            One mapping from the path of an observable to its value per frame, empty for systems without observables.

        events:
            The events that fired during the run, in order, each with its time and the states before and after its
            reset, the cascades of lattices with their sizes, durations, and areas, and the renewals of renewal laws
            with their members.

        structures:
            One mapping from the path of a rewritten element to its structure per frame, empty for other systems.

        draws:
            The named draws and jump firings of a run that records or replays them, or `None`.

        log_probability:
            The total log probability of the draws and firings of a run that records or replays them, or `None`.

    See Also:
        System: Returns it from `simulate`.
        RecorderObserver: Gathers the frames of a run into one.

    Examples:
        >>> from skcomplex.components.elements import Element
        >>> from skcomplex.components.interactions import Interaction
        >>> from skcomplex.components.laws import DynamicLaw, StaticLaw
        >>> from skcomplex.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> trajectory = system.prepare().simulate([1.0, 2.0])
        >>> trajectory.times.tolist(), trajectory.get_values('population.x').round(2).tolist()
        ([0.0, 1.0, 2.0], [10.0, 23.2, 45.09])
    """

    problem: BaseProblem
    times: npt.NDArray[np.float64]
    states: npt.NDArray[np.float64]
    parameters: npt.NDArray[np.float64]
    _: KW_ONLY
    agents: Sequence[Mapping[str, AgentSnapshotResult]] = ()
    reporters: Sequence[Mapping[str, float]] = ()
    observables: Sequence[Mapping[str, object]] = ()
    events: Sequence[BaseRecord] = ()
    structures: Sequence[Mapping[str, object]] = ()
    draws: _DrawLog | None = None
    log_probability: float | None = None

    def _get_present(self, name: str, values: AnyArray) -> AnyArray:
        """Return the values of a variable with NaN where a group holds no member."""
        topology = self.problem.topology
        if topology is None or topology.get_presence(name, self.parameters[0]) is None:
            return values
        present = np.array([topology.get_presence(name, row) for row in self.parameters])
        shaped = present.reshape(present.shape + (1,) * (np.ndim(values) - present.ndim))
        return np.where(shaped, np.asarray(values, dtype=float), np.nan)

    def _get_agent_names(self) -> list[str]:
        """Return the dotted names of the states of the agent groups."""
        groups = self.agents[0] if self.agents else {}
        return [f'{group}.{state}' for group, snapshot in groups.items() for state in snapshot.values]

    def _get_agent_values(self, name: str) -> AnyArray | list[AnyArray]:
        """Return the values of a state of an agent group at every frame."""
        group, _, state = name.rpartition('.')
        snapshots = [frame[group] for frame in self.agents]
        values = [np.asarray(snapshot.values[state]) for snapshot in snapshots]
        if all(np.array_equal(snapshot.ids, snapshots[0].ids) for snapshot in snapshots):
            return np.stack(values)
        return values

    def get_values(self, name: str) -> AnyArray | list[AnyArray]:
        """Return the values of a state or a parameter over time by dotted name.

        Args:
            name:
                The dotted name, such as `rabbits.n`, `growth.r`, or `words.count` for the count of every word.

        Returns:
            values:
                One value per frame for a scalar, or one row per frame for a vector, NaN in the rows of a variable
                group on a network that hold no member at a frame. A state of agents is one row per frame when the
                group keeps the same members, and else a list of one array per frame, in the order of the members
                at that frame, as `get_agents` gives them.

        Raises:
            KeyError:
                The name is neither a state nor a parameter.

        Examples:
            A text of words grows its vocabulary, so the counts of the words are one array per frame.

            >>> from skcomplex.components.elements import Element
            >>> from skcomplex.components.interactions import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> from skcomplex.systems import System
            >>> def write(system):
            ...     for word in system.get_agents('target'):
            ...         word.count += 1
            ...     system.create('target', count=1.0)
            >>> writing = Interaction('writing', roles={'target': 'words'}, laws=lambda s: [DynamicLaw(target=s,
            ...     update=write)])
            >>> words = Element('words', values={'count': 1.0}, n_members=1)
            >>> trajectory = System(elements=[words], interactions=[writing]).prepare().simulate(2)
            >>> [counts.tolist() for counts in trajectory.get_values('words.count')]
            [[1.0], [2.0, 1.0], [3.0, 2.0, 1.0]]
        """
        if name in self._get_agent_names():
            return self._get_agent_values(name)
        name = Layout.get_internal_name(name)
        if self.problem.states.has(name):
            entry = self.problem.states.get_entry(name)
            return self._get_present(name, entry.read(np.asarray(self.problem.states.read(self.states, name))))
        if self.problem.parameters.has(name):
            entry = self.problem.parameters.get_entry(name)
            values = entry.read(np.asarray(self.problem.parameters.read(self.parameters, name)))
            return self._get_present(name, values)
        if self.reporters and name in self.reporters[0]:
            found = [frame[name] for frame in self.reporters]
            if all(isinstance(item, numbers.Real) for item in found):
                return np.asarray(found, dtype=float)
            return np.fromiter(found, dtype=object, count=len(found))
        if self.observables and name in self.observables[0]:
            return np.asarray([frame[name] for frame in self.observables])
        reporter_names = list(self.reporters[0]) if self.reporters else []
        observable_names = list(self.observables[0]) if self.observables else []
        names = [
            Layout.get_display_name(item)
            for item in [*self.problem.states.names, *self.problem.parameters.names, *reporter_names, *observable_names]
        ]
        names = list(dict.fromkeys([*names, *self._get_agent_names()]))
        error_msg = f'No state or parameter named {name!r}. Available names are: {", ".join(names)}.'
        raise KeyError(error_msg)

    def get_member(self, index: int, system: SimulatorProtocol) -> 'TrajectoryResult':
        """Return the trajectory of one member of a replicated system.

        It is a trajectory of the original system, whose layout a run of no length reads.

        Args:
            index:
                The member index, the same in every group of the replicated system.

            system:
                The prepared original system, whose single elements the replicated groups hold.

        Returns:
            trajectory:
                The times, states, and parameters of the member, laid out as the original problem lays them out.

        Examples:
            Three logistic maps run as one group, and the second member is the map that starts at 0.2.

            >>> from skcomplex.components.elements import Element
            >>> from skcomplex.components.interactions import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> from skcomplex.systems import System
            >>> logistic = Interaction('logistic', roles={'target': 'map'}, laws=lambda s: [DynamicLaw(
            ...     target=s.target.x, update=3.7 * s.target.x * (1 - s.target.x))])
            >>> single = System(elements=[Element('map', values={'x': 0.2})], interactions=[logistic])
            >>> maps = Element('map', values={'x': [0.1, 0.2, 0.3]}, n_members=3)
            >>> trajectory = System(elements=[maps], interactions=[logistic]).prepare().simulate(2)
            >>> trajectory.get_member(1, single.prepare()).get_values('map.x').round(3).tolist()
            [0.2, 0.592, 0.894]
        """
        problem = system.simulate(horizon=0.0).problem
        frames = len(self.times)
        states = np.zeros((frames, problem.states.size))
        parameters = np.zeros((frames, problem.parameters.size))
        for layout, source, target, values in (
            (problem.states, self.problem.states, states, self.states),
            (problem.parameters, self.problem.parameters, parameters, self.parameters),
        ):
            for entry in layout.entries:
                origin = source.get_entry(entry.name)
                if origin.size == entry.size:
                    target[:, entry.start : entry.start + entry.size] = np.asarray(values)[
                        :,
                        origin.start : origin.start + origin.size,
                    ]
                    continue
                columns = np.asarray(values)[:, origin.start : origin.start + origin.size].reshape(
                    frames,
                    -1,
                    entry.size,
                )
                target[:, entry.start : entry.start + entry.size] = columns[:, index]
        return TrajectoryResult(problem, self.times, states, parameters)

    @property
    def names(self) -> list[str]:
        """Names that `get_values` reads.

        They are the names of the states, parameters, reporters, observables, and states of agents.
        """
        reporters = list(self.reporters[0]) if self.reporters else []
        observables = list(self.observables[0]) if self.observables else []
        names = [*self.problem.states.names, *self.problem.parameters.names, *reporters, *observables]
        return list(dict.fromkeys([*(Layout.get_display_name(name) for name in names), *self._get_agent_names()]))

    def _get_dataset_dimensions(self, name: str, values: AnyArray) -> tuple[tuple[str, ...], AnyArray]:
        """Return the dimensions and the values of a variable over time."""
        frames = len(self.times)
        shape = self.problem.get_lattice_shape(Layout.get_internal_name(name))
        if shape is not None and values.ndim == FRAME_ROWS and int(np.prod(shape)) == values.shape[1]:
            return ('time', *SPACE_AXES[: len(shape)]), values.reshape(frames, *shape)
        extra = values.ndim - 1
        dimensions = ('time', *('member',)[:extra], *(f'{name}_dim_{index}' for index in range(1, extra)))
        return dimensions, values

    def to_dataset(self) -> xr.Dataset:
        """Return the recorded values as named variables over `time`.

        Every state, parameter, observable, and reporter is a variable by its dotted name, with the dimension `member`
        for the values of a group and the space axes for a lattice. A state of agents whose members change over the
        run, and a value that is no number, are left out.

        Returns:
            dataset:
                The values of the run as an `xarray.Dataset` with the coordinate `time`.

        Examples:
            >>> from skcomplex.components.elements import Element
            >>> from skcomplex.components.interactions import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> from skcomplex.systems import System
            >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
            ...     laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x * (1 - s.target.x / s.K))])
            >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
            >>> dataset = system.prepare().simulate(horizon=[1.0, 2.0]).to_dataset()
            >>> dataset['population.x'].dims, dataset['time'].values.tolist()
            (('time',), [0.0, 1.0, 2.0])
        """
        times = np.asarray(self.times, dtype=float)
        variables: dict[str, tuple[tuple[str, ...], AnyArray]] = {}
        for name in self.names:
            found = self.get_values(name)
            if isinstance(found, list):
                continue
            values = np.asarray(found)
            if values.dtype == object or values.ndim == 0 or values.shape[0] != len(times):
                continue
            variables[name] = self._get_dataset_dimensions(name, values)
        return xr.Dataset(variables, coords={'time': times})

    def get_agent_locations(self, group: str) -> list[AnyArray]:
        """Return the locations of the agents of a group.

        There is one array per frame with one row per agent alive.

        Args:
            group:
                The path of the agent group.

        Returns:
            locations:
                The locations at every frame, empty arrays for frames without locations.

        Examples:
            >>> from skcomplex.components.elements import Element
            >>> from skcomplex.components.interactions import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> from skcomplex.components.spaces import ContinuousSpace
            >>> from skcomplex.systems import System
            >>> def fly(system):
            ...     for bird in system.get_agents('target'):
            ...         bird.x += 1.0
            >>> flight = Interaction('flight', roles={'target': 'flock'}, laws=lambda s: [DynamicLaw(target=s,
            ...     update=fly)])
            >>> space = ContinuousSpace(extent=(10.0, 10.0))
            >>> flock = Element('flock', values={'x': [1.0, 2.0, 3.0], 'y': [1.0, 2.0, 3.0]}, n_members=3, space=space)
            >>> trajectory = System(elements=[flock], interactions=[flight]).prepare().simulate(2)
            >>> [locations.shape[1] for locations in trajectory.get_agent_locations('flock')]
            [2, 2, 2]
        """
        frames = [self.get_agents(group, frame) for frame in range(len(self.times))]
        return [
            np.asarray(snapshot.locations) if snapshot.locations is not None else np.zeros((0, 0))
            for snapshot in frames
        ]

    def get_lattice(self, name: str) -> AnyArray:
        """Return the values of a lattice state over time in lattice shape.

        Args:
            name:
                The dotted name of a state of a lattice group, such as `cells.alive`.

        Returns:
            values:
                One array of the lattice shape per frame, with the components of a vector or a tensor state on a last
                axis.

        Raises:
            KeyError:
                The name is not a state of a lattice group.
        """
        shape = self.problem.get_lattice_shape(name)
        if shape is None:
            error_msg = f'{name!r} is not a state of a lattice group.'
            raise KeyError(error_msg)
        values = np.asarray(self.get_values(name))
        return values.reshape(len(self.times), *shape, *self.problem.states.get_entry(name).member_shape)

    def get_agents(self, group: str, frame: int) -> AgentSnapshotResult:
        """Return the agents of a group alive at a frame.

        They come with their ids, states, and locations.

        Args:
            group:
                The path of the agent group.

            frame:
                The index of the frame.

        Returns:
            agents:
                The agents of the group at that frame.

        Raises:
            KeyError:
                The trajectory has no agent group of that path.
        """
        groups = self.agents[frame] if self.agents else {}
        if group not in groups:
            error_msg = f'No agent group {group!r}. Available groups are: {", ".join(groups)}.'
            raise KeyError(error_msg)
        return groups[group]

    def _get_lattice_pairs(self, nodes: str | None) -> tuple[int, Indices, Indices] | None:
        """Return the size and the neighbour pairs that the laws of a lattice group read."""
        if not isinstance(self.problem, Problem):
            return None
        for step in self.problem.lattice:
            if isinstance(step, MonteCarloKernel):
                state = step.target
            elif isinstance(step, RuleKernel):
                state = step.targets[0]
            else:
                continue
            group = state.name.rpartition('.')[0]
            if not isinstance(state.space, LatticeSpace) or state.part != 'sites' or nodes not in (None, group):
                continue
            size, width = step.table.shape
            return size, np.repeat(np.arange(size), width), step.table.ravel()
        spaces = {element.path: element.element.space for element in self.problem.elements}
        for kernel in self.problem.neighbourhoods:
            search = kernel.search
            if search.method != 'static' or not isinstance(spaces.get(kernel.group), LatticeSpace):
                continue
            if nodes not in (None, kernel.group):
                continue
            assert search.indptr is not None
            assert search.indices is not None
            return kernel.size, np.repeat(np.arange(kernel.size), np.diff(search.indptr)), search.indices
        return None

    def _get_radius_pairs(self, frame: int, nodes: str | None) -> tuple[int, Indices, Indices] | None:
        """Return the size and the pairs of members within the radius at a frame."""
        if not isinstance(self.problem, Problem):
            return None
        for kernel in self.problem.neighbourhoods:
            search = kernel.search
            if search.method != 'metric' or search.neighbourhood is None or search.neighbourhood.kind != 'radius':
                continue
            if search.neighbourhood._is_cone() or nodes not in (None, kernel.group):
                continue
            positions = search.get_wrapped(self.states[frame])
            box = None if search.periods is None else np.asarray(search.periods)
            pairs = cKDTree(positions, boxsize=box).query_pairs(
                search.neighbourhood._get_number('radius'),
                output_type='ndarray',
            )
            return positions.shape[0], pairs[:, 0], pairs[:, 1]
        return None

    def get_network(self, frame: int, nodes: str | None = None, layer: str | None = None) -> NetworkSnapshotResult:
        """Return the nodes and edges of the network the interactions read at a frame.

        It is the network whose topology changes, or else the neighbourhood the interactions of a fixed space read.
        That is the neighbour pairs of a lattice, such as the four sites around a spin of an Ising lattice or the eight
        cells around a cell of Life, or the pairs of agents within the interaction radius of a continuous space at that
        frame, such as the birds of a Vicsek flock.

        Args:
            frame:
                The index of the frame.

            nodes:
                The path of the group on the nodes of the network, or `None` for the first one.

            layer:
                The layer of a network whose topology changes, or `None` for its graph.

        Returns:
            snapshot:
                The rows of the nodes present and the ends and rows of the edges present.

        Raises:
            KeyError:
                The system has neither a network whose topology changes nor a fixed space whose neighbours its
                interactions read.

        Examples:
            >>> import numpy as np
            >>> from skcomplex.components.elements import Element
            >>> from skcomplex.components.interactions import Interaction
            >>> from skcomplex.components.laws import StaticLaw
            >>> from skcomplex.components.laws.utils import neighbors
            >>> from skcomplex.components.spaces import LatticeSpace
            >>> from skcomplex.engine.solvers import MetropolisSolver
            >>> from skcomplex.systems import System
            >>> ising = Interaction('ising', roles={'target': 'spins'}, laws=lambda s: [StaticLaw(
            ...     objective=-s.target.spin * neighbors(s.target.other.spin), over=s.target.spin)])
            >>> spins = Element('spins', values={'spin': np.ones(25)}, space=LatticeSpace((5, 5)))
            >>> solver = MetropolisSolver(moves={'spins.spin': 'flip'})
            >>> system = System(elements=[spins], interactions=[ising], solver=solver, random_state=0)
            >>> trajectory = system.prepare().simulate(1)
            >>> network = trajectory.get_network(0)
            >>> network.nodes.size, network.sources.size
            (25, 50)
        """
        topology = self.problem.topology
        if topology is not None:
            return topology.read_network(self.parameters[frame], nodes, layer)
        found = self._get_lattice_pairs(nodes) or self._get_radius_pairs(frame, nodes)
        if found is None:
            error_msg = (
                'The system has no network whose topology changes and no lattice or continuous space whose neighbours '
                'its interactions read. Give its groups `variable=True`, or let its interactions read the neighbours '
                'of a lattice or the agents within a radius.'
            )
            raise KeyError(error_msg)
        size, readers, others = found
        keep = (others < size) & (others != readers)
        ends = np.unique(np.sort(np.column_stack([readers[keep], others[keep]]), axis=1), axis=0).reshape(-1, 2)
        return NetworkSnapshotResult(
            nodes=np.arange(size, dtype=np.intp),
            sources=ends[:, 0].astype(np.intp),
            targets=ends[:, 1].astype(np.intp),
            edges=np.arange(ends.shape[0], dtype=np.intp),
        )

    def get_structure(self, path: str, frame: int) -> object:
        """Return the word or patch of a rewritten element at a frame.

        Args:
            path:
                The path of the rewritten element.

            frame:
                The index of the frame.

        Returns:
            structure:
                The structure recorded at that frame, which later generations do not change.

        Raises:
            KeyError:
                The path is not a rewritten element of the system.

        Examples:
            >>> from dataclasses import replace
            >>> from skcomplex.components.elements import Element
            >>> from skcomplex.components.interactions import Interaction
            >>> from skcomplex.components.laws import DynamicLaw
            >>> from skcomplex.systems import System
            >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
            ...     laws=lambda s: [DynamicLaw(target=s.target.x, rate=s.r * s.target.x * (1 - s.target.x / s.K))])
            >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
            >>> trajectory = system.prepare().simulate([1.0, 2.0])
            >>> trajectory = replace(trajectory, structures=[{'word': 'A'}, {'word': 'AB'}, {'word': 'ABA'}])
            >>> trajectory.get_structure('word', 2)
            'ABA'
        """
        structures = self.structures[frame] if self.structures else {}
        if path not in structures:
            names = ', '.join(structures) or 'none'
            error_msg = f'No rewritten element {path!r}. The rewritten elements of the system are: {names}.'
            raise KeyError(error_msg)
        return structures[path]
