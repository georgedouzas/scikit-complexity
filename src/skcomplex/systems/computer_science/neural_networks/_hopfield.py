"""Neural network systems: Hopfield's associative memory."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, runtime_checkable

import networkx as nx
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import ZZ

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.spaces import BaseSpace, NetworkSpace
from ....core.components.types import AgentViewProtocol, SystemViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable, PerMember, Role, check_random_state


@runtime_checkable
class NeuronView(AgentViewProtocol, Protocol):
    """View of a neuron of a Hopfield network, with its states as attributes."""

    spin: float


class NeuronElement(Element):
    """Binary neuron of a Hopfield network.

    The update aligns it with the sign of its weighted input. The neuron sits on its node of a complete graph, and the
    update holds the weights of its incoming links.

    Args:
        label:
            The label of the agent or group.

        spin:
            The initial state, -1 or 1.

        values:
            Further values by name, such as the node `node` of every neuron.

        n_members:
            The number of neurons, or `None` for one.

        space:
            The complete graph whose nodes hold the neurons, or `None` for none.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import NeuronElement
        >>> group = NeuronElement('neurons', spin=1.0, n_members=4)
        >>> group.label, group.n_members
        ('neurons', 4)
    """

    _visual = ('agents', {'color_by': 'spin', 'color_range': (-1.0, 1.0)})

    def __init__(
        self,
        label: str,
        *,
        spin: Annotated[object, ZZ] = 1.0,
        values: Mapping[str, object] | None = None,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, values=values, n_members=n_members, space=space)
        self.spin = spin


class HopfieldUpdateInteraction(Interaction):
    """Asynchronous update of a Hopfield network.

    Every neuron in turn takes the sign of its weighted input. The neurons update one after the other in a new random
    order every step, each reading the states the neurons before it set, so the energy `-sum w_ij s_i s_j / 2` never
    increases. A neuron whose input is zero keeps its state. The update holds the weights of the incoming links of
    every neuron, one row per neuron with one value per node, such as the Hebbian weights that store patterns.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of neurons.

        weights:
            The weights of the links into every neuron, an array of one row per neuron and one column per node.

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import HopfieldUpdateInteraction
        >>> HopfieldUpdateInteraction('update', target='neurons').target
        'neurons'
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        weights: Annotated[npt.ArrayLike, PerMember('target')] = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.weights = weights

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of every neuron, which the agent solver runs in a new random order every step.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        self.laws_: list[BaseLaw] = [UpdateLaw(context.target, self._update)]

    def _update(self, agent: NeuronView, system: SystemViewProtocol) -> None:
        """Set a neuron to the sign of its weighted input from the other neurons, or keep it for a zero input.

        Args:
            agent:
                The neuron.

            system:
                The system.
        """
        neighbors = [other for other in agent.get_neighbors() if isinstance(other, NeuronView)]
        field = sum(
            system.get_parameter(f'weights[{int(np.asarray(other.location))}]', agent) * other.spin
            for other in neighbors
        )
        agent.spin = float(np.sign(field)) if field != 0 else float(agent.spin)


class HopfieldSystem(BaseSystem):
    """A Hopfield network that stores patterns and recalls the first.

    It stores the patterns with Hebb's rule and recalls the first from a corrupted copy. Neurons update one at a time in
    random order, so the energy `-Σ w_ij s_i s_j / 2` never increases and the network settles in a stored pattern when
    few patterns are stored, about fewer than `0.14 n` for `n` neurons. The system has the group `neurons` of the state
    `spin` on a complete graph, and the update holds their Hebbian weights as `weights`, one row per neuron.

    `simulate()` runs to time 10 by default, in frames at the default spacing of its form.

    Args:
        patterns:
            The stored patterns of -1 and 1, one row per pattern, or `None` for random patterns.

        n_neurons:
            The number of neurons of random patterns.

        n_patterns:
            The number of random patterns.

        noise:
            The probability that a neuron starts flipped from the first pattern.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Hopfield 1982
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.computer_science.neural_networks import HopfieldSystem
        >>> HopfieldSystem(n_neurons=16, n_patterns=2, random_state=0).prepare().system_.elements[0].n_members
        16
    """

    _horizon = 10

    _topics = ('neural network', 'associative memory', 'agents', 'attractor')

    def __init__(
        self,
        *,
        patterns: npt.ArrayLike | None = None,
        n_neurons: int = 64,
        n_patterns: int = 3,
        noise: float = 0.2,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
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
        self.patterns = patterns
        self.n_neurons = n_neurons
        self.n_patterns = n_patterns
        self.noise = noise

    @staticmethod
    def _get_hebbian_weights(patterns: Array) -> Array:
        """Return the Hebbian weights `w_ij = Σ_μ ξ_i ξ_j / n` that store patterns.

        There is no self-coupling.
        """
        weights = patterns.T @ patterns / patterns.shape[1]
        np.fill_diagonal(weights, 0.0)
        return weights

    def _build_system(self) -> System:
        """Return the components of the system built from its model parameters."""
        rng = check_random_state(self.random_state)
        stored: Array = np.asarray(
            rng.choice([-1.0, 1.0], size=(self.n_patterns, self.n_neurons)) if self.patterns is None else self.patterns,
            dtype=np.float64,
        )
        size = stored.shape[1]
        spins = np.where(rng.random(size) < self.noise, -stored[0], stored[0])
        graph = NetworkSpace(nx.complete_graph(size))
        neurons = NeuronElement(
            'neurons',
            spin=spins,
            values={'node': np.arange(size)},
            n_members=size,
            space=graph,
        )
        return System(
            self.label,
            elements=[neurons],
            interactions=[
                HopfieldUpdateInteraction('update', target='neurons', weights=self._get_hebbian_weights(stored)),
            ],
            space=graph,
        )
