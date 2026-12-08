"""Random Lotka-Volterra communities with interactions among three species."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
from scipy.special import comb

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import contraction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.populations import LogisticGrowthInteraction


class TripletInteraction(Interaction):
    """Interactions of every species with the pairs of other species.

    They add `dx_i/dt += x_i sum_(j<k) a_ijk x_j x_k`.

    The coefficient `a_ijk` is the effect of the combination of the species `j` and `k` on the growth of the species
    `i` (Sidhom and Galla 2024, Eq. 2). The tensor holds it for both orders of the pair, `a_ijk = a_ikj`, so the sum
    over the sets `j < k` is half the contraction of the tensor with the abundances, and it holds 0 where indices
    coincide.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of species.

        a:
            The coupling tensor of order 3, with one index per species, or a number for every entry.

        state:
            The name of the state that holds the abundance of a species.

    Examples:
        >>> from skcomplex.systems.biology.ecology import TripletInteraction
        >>> TripletInteraction('triplets', target='species', a=0.0, state='x').state
        'x'
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        a: object = 0.0,
        state: str = 'x',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.a = a
        self.state = state

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of every species from the pairs of other species.

        Args:
            context:
                The namespace of the species, the time `t`, and the tensor.
        """
        super()._prepare(context)
        abundance = getattr(context.target, self.state)
        self.laws_ = [RateLaw(abundance, abundance * contraction(context.a, abundance, abundance) / 2)]


class HigherOrderRandomLotkaVolterraSystem(BaseSystem):
    """A random Lotka-Volterra community with third-order interactions.

    The abundances follow `dx_i/dt = x_i (k - x_i + sum_(j<k) a_ijk x_j x_k)` (Sidhom and Galla 2024, Eq. 2), where the
    sum runs over the pairs of other species. The coefficients are Gaussian with mean `mu / binom(N - 1, 2)` and
    variance `3 sigma^2 / (2 binom(N - 1, 2))`, and the three coefficients of a set of three species have the
    correlation `gamma` (Eqs. 4 and 5). The defaults are the competitive community of the paper's Fig. 2, 200 species
    with uncorrelated coefficients at `mu = -4` and `sigma = 1`, in its phase with a unique stable fixed point, where
    the theory gives a fraction `0.928` of surviving species and a mean abundance `0.392`. The paper does not state the
    distribution of the initial abundances, which are drawn uniformly from the interval from 0 to 1. The system has the
    abundances `species.x` of the members of the group `species`, the growth `growth`, and the interactions `triplets`,
    whose tensor is the parameter `triplets.a`.

    `simulate()` runs to time 1000 in frames 10 apart by default.

    Args:
        n_species:
            The number of species.

        mu:
            The mean of the interactions, negative for competition.

        sigma:
            The heterogeneity of the interactions.

        gamma:
            The correlation of the three coefficients of a set of three species, from `-1/2` to 1, where 1 gives every
            species of a set the same coefficient.

        k:
            The growth rate at low abundance, which is also the carrying capacity without interactions.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator that draws the tensor and the initial abundances.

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
        - Sidhom and Galla 2024

    Examples:
        >>> from skcomplex.systems.biology.ecology import HigherOrderRandomLotkaVolterraSystem
        >>> HigherOrderRandomLotkaVolterraSystem(n_species=5, random_state=0).prepare().system_.interactions[1].a.shape
        (5, 5, 5)
    """

    _horizon = np.arange(101) * 10.0

    _topics = ('random community', 'Lotka-Volterra', 'higher-order interactions', 'coupling tensor', 'ode')

    def __init__(
        self,
        *,
        n_species: int = 200,
        mu: float = -4.0,
        sigma: float = 1.0,
        gamma: float = 0.0,
        k: float = 1.0,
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
        self.n_species = n_species
        self.mu = mu
        self.sigma = sigma
        self.gamma = gamma
        self.k = k

    @staticmethod
    def _draw_tensor(
        size: int,
        mu: float,
        sigma: float,
        gamma: float,
        rng: np.random.Generator,
    ) -> npt.NDArray[np.float64]:
        """Return the coupling tensor with the moments and the correlation of the source.

        They follow equations 4 and 5 of Sidhom and Galla.
        """
        pairs = comb(size - 1, 2)
        correlation = (1 - gamma) * np.eye(3) + gamma * np.ones((3, 3))
        triples = np.array(list(combinations(range(size), 3)))
        values = rng.multivariate_normal(
            np.full(3, mu / pairs),
            1.5 * sigma**2 / pairs * correlation,
            size=len(triples),
        )
        tensor = np.zeros((size, size, size))
        for position in range(3):
            i, j, k = (triples[:, (position + shift) % 3] for shift in range(3))
            tensor[i, j, k] = tensor[i, k, j] = values[:, position]
        return tensor

    def _build_system(self) -> System:
        """Return the system of a random Lotka-Volterra community of third order.

        Its interactions are of third order.
        """
        rng = check_random_state(self.random_state)
        tensor = self._draw_tensor(self.n_species, self.mu, self.sigma, self.gamma, rng)
        species = Element('species', values={'x': rng.random(self.n_species)}, n_members=self.n_species)
        return System(
            self.label,
            elements=[species],
            interactions=[
                LogisticGrowthInteraction('growth', target='species', r=self.k, K=self.k),
                TripletInteraction('triplets', target='species', a=tensor, state='x'),
            ],
        )
