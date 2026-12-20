"""
# Noisy Boolean network

Every node of a random network follows the majority of its three inputs, but disobeys with a probability. Below a
critical noise the network orders, most nodes sharing one state, and above it the order melts into fluctuations, a
continuous phase transition that mean-field theory places at 1/6.
"""

# %%
# The example builds `NoisyBooleanNetworkSystem` with two hundred nodes at the noise 0.1, and the observer saves every
# step with the default blueprint, whose primary view is the time series of the states.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.laws.utils import draw, reduction, where
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Role, check_random_state


class MajorityNodeElement(Element):
    """Node of a noisy Boolean network, a state of plus or minus one.

    The node follows the majority of its inputs.

    Args:
        label:
            The label of the node or of the group of nodes.

        sigma:
            The state, -1 or 1.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        sigma: Annotated[float | Array, FiniteEnumeratedSet([-1, 1])] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.sigma = sigma


class NoisyMajorityInteraction(Interaction):
    """Update of every node of a Boolean network to the sign of the sum of its inputs.

    The sign is flipped with a probability.

    Node `i` takes `sign(sum_j sigma_ij)` over its inputs with the probability `1 - eta` and the opposite sign with
    the probability `eta`, all nodes at once, the network of Huepe and Aldana-González (2002).

    Args:
        label:
            The label of the interaction.

        nodes:
            The path of the group of nodes.

        inputs:
            The input matrix, dense or sparse, one row per node with 1 for every input, an odd number per row.

        eta:
            The probability that a node takes the state opposite to the majority.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        nodes: Role,
        inputs: Sequence[Sequence[float]] | scipy.sparse.sparray = ((0.0,),),
        eta: Annotated[float, RealSet.closed(0, 1)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.nodes = nodes
        self.inputs = inputs
        self.eta = eta

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noisy majority update.

        Args:
            context:
                The namespace of the group of nodes.
        """
        super()._prepare(context)
        node = context.nodes
        weights = self.inputs if scipy.sparse.issparse(self.inputs) else np.asarray(self.inputs, dtype=float)
        majority = where(reduction(node.sigma, weights=weights) > 0, 1, -1)
        self.laws_: list[BaseLaw] = [
            UpdateLaw(node.sigma, where(draw('flip', 'uniform') < context.eta, -majority, majority)),
        ]


class NoisyBooleanNetworkSystem(BaseSystem):
    """The Boolean network of Huepe and Aldana-González.

    Its nodes follow the noisy majority of `k` inputs.

    Every node takes the sign of the sum of its `k` random inputs, flipped with the probability `eta`. The order
    parameter `Psi`, the time average of the absolute mean state, undergoes a continuous phase transition at the noise
    `eta_c = (1 - 1 / Phi'(0)) / 2` of mean-field theory, with `Phi'(0) = k C(k - 1, (k - 1) / 2) / 2^(k - 1)`, which is
    1/6 for `k = 3`. Below it the network orders, above it the mean state falls to fluctuations of order `1 / sqrt(n)`.
    The system has the states `nodes.sigma`.

    Args:
        n_nodes:
            The number of nodes.

        k:
            The number of inputs of every node, odd.

        eta:
            The noise, the probability of a flip.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the inputs.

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

    Raises:
        ValidationError:
            The number of inputs is even.

    References:
        - Huepe and Aldana-González 2002
        - Gros 2015
    """

    _topics = ('boolean network', 'noise', 'phase transition', 'mean field', 'stochastic map')

    def __init__(
        self,
        *,
        n_nodes: int = 1000,
        k: int = 3,
        eta: float = 0.1,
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
        self.n_nodes = n_nodes
        self.k = k
        self.eta = eta

    def _check(self) -> None:
        """Raise an error for an argument of the system that is invalid.

        Raises:
            ValidationError:
                An argument is invalid, named in the message.
        """
        super()._check()
        if self.k % 2 == 0:
            error_msg = (
                f'NoisyBooleanNetworkSystem {self.label!r}: the number of inputs must be odd so that the majority '
                f'is defined, not {self.k}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the Boolean network of Huepe and Aldana-González."""
        rng = check_random_state(self.random_state)
        inputs = np.zeros((self.n_nodes, self.n_nodes))
        for node in range(self.n_nodes):
            inputs[node, rng.choice(np.delete(np.arange(self.n_nodes), node), size=self.k, replace=False)] = 1.0
        nodes = MajorityNodeElement('nodes', sigma=np.ones(self.n_nodes), n_members=self.n_nodes)
        majority = NoisyMajorityInteraction(
            'majority',
            nodes='nodes',
            inputs=scipy.sparse.csr_array(inputs),
            eta=self.eta,
        )
        return System(self.label, elements=[nodes], interactions=[majority])


SYSTEM = 'noisy_boolean_network'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NoisyBooleanNetworkSystem(n_nodes=200, random_state=0)
    .set_params(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(201), observers=[observer])
)

# %%
# The phase transition
# --------------------
# The order parameter `Psi`, the time average of `|mean sigma|`, should fall to zero near the mean-field critical
# noise `eta_c = 1/6`.

noises = np.linspace(0.0, 0.3, 13)
order = []
for eta in noises:
    run = NoisyBooleanNetworkSystem(eta=eta, random_state=0).prepare().simulate(horizon=150)
    order.append(np.abs(run.get_values('nodes.sigma').mean(axis=1)[50:]).mean())
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(noises, order, 'o-')
ax.axvline(1 / 6, color='black', linestyle='--', label='eta_c = 1/6')
ax.set_xlabel('noise eta')
ax.set_ylabel('order parameter Psi')
ax.set_title('Order melts at the critical noise')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the order vanishes above the critical noise, and an even
# number of inputs is rejected.


def _order(eta: float) -> float:
    """Return the time average of the absolute mean state over the last half of a run."""
    trajectory = NoisyBooleanNetworkSystem(eta=eta, random_state=0).prepare().simulate(horizon=200)
    return float(np.abs(trajectory.get_values('nodes.sigma').mean(axis=1)[100:]).mean())


check_system(NoisyBooleanNetworkSystem(n_nodes=200, random_state=0))

# Test Huepe and Aldana-González: order below `eta_c = 1/6` for three inputs, disorder above it.
assert _order(0.05) > 0.8
assert _order(0.12) > 0.4
assert _order(0.25) < 0.1

# An even number of inputs, which leaves ties, raises an error.
with expect_error(ValidationError):
    NoisyBooleanNetworkSystem(k=2, random_state=0).prepare()
