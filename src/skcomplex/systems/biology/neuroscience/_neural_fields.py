"""Neural fields: the potential of a continuum of neurons.

The neurons excite near and inhibit distant neighbours.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression, exp

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import convolve, displacement, where
from ....core.components.spaces import BaseSpace, LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Array, Observable


class NeuralFieldSiteElement(Element):
    """Site of a neural field.

    The site holds the mean membrane potential of the neurons at one position.

    The site holds the potential `u`. The rate of the field holds its time constant `tau`, the resting level `h`, and
    the amplitude `A` and the range `sigma` of the lateral-inhibition kernel `w(x) = A (1 - |x| / sigma) exp(-|x| /
    sigma)`, which excites near neighbours and inhibits distant ones.

    Args:
        label:
            The label of the site or the field.

        u:
            The initial membrane potential.

        space:
            The lattice whose sites hold one site of the field each, or `None` for one site.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import NeuralFieldSiteElement
        >>> NeuralFieldSiteElement('site', u=-0.5).u
        -0.5
    """

    def __init__(
        self,
        label: str,
        *,
        u: float | Array = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.u = u


class AmariNeuralFieldSystem(BaseSystem):
    """The Amari neural field.

    Its lateral inhibition holds a stationary bump of activity.

    The potential follows `tau u_t = -u + integral w(x - y) H(u(y)) dy + h` on a periodic line, where `H` is the
    Heaviside firing rate, `h < 0` the resting level, and `w(x) = A (1 - |x| / sigma) exp(-|x| / sigma)` the
    lateral-inhibition kernel. Amari showed that a bump of width `a` is stationary when `W(a) + h = 0`, with `W(a) = A a
    exp(-a / sigma)` the integral of `w` from 0 to `a`, and stable when `w(a) < 0`. A localized excitation then relaxes
    to the wide root, `a = 2.54` for the defaults. The system has the potential `field.u`.

    `simulate()` runs to time 40 in frames 0.5 apart by default.

    Args:
        n_sites:
            The number of sites of the line.

        length:
            The length of the line.

        tau:
            The time constant of the potential.

        h:
            The resting level.

        A:
            The amplitude of the kernel.

        sigma:
            The range of the kernel.

        width:
            The width of the initial excitation, a potential of 1 around the middle of the line and `h` elsewhere.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Amari 1977
        - arXiv:2112.12147

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import AmariNeuralFieldSystem
        >>> AmariNeuralFieldSystem(n_sites=100).prepare().system_.get_params()['rate__h']
        -0.2
    """

    _horizon = np.arange(81) * 0.5

    _topics = ('neural field', 'field', 'convolution', 'bump', 'working memory', 'pde')

    def __init__(
        self,
        *,
        n_sites: int = 800,
        length: float = 20.0,
        tau: float = 1.0,
        h: float = -0.2,
        A: float = 1.0,
        sigma: float = 1.0,
        width: float = 1.0,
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
        self.n_sites = n_sites
        self.length = length
        self.tau = tau
        self.h = h
        self.A = A
        self.sigma = sigma
        self.width = width

    @staticmethod
    def _get_amari_rate(s: SimpleNamespace) -> Expression:
        """Return the rate of the Amari field.

        The rate is the leak, the input of firing sites through the kernel, and the rest.
        """
        site = s.target
        distance = abs(displacement(0)) / s.sigma
        kernel = s.A * (1 - distance) * exp(-distance)
        rate: Expression = (-site.u + convolve(where(site.u > 0, 1, 0), kernel) + s.h) / s.tau
        return rate

    def _build_system(self) -> System:
        """Return the system of the Amari neural field."""
        spacing = self.length / self.n_sites
        positions = (np.arange(self.n_sites) + 0.5) * spacing - self.length / 2
        field = NeuralFieldSiteElement(
            'field',
            u=np.where(np.abs(positions) < self.width / 2, 1.0, self.h),
            space=LatticeSpace(self.n_sites, spacing=spacing),
        )
        rate = Interaction(
            'rate',
            roles={'target': 'field'},
            laws=lambda s: [RateLaw(s.target.u, self._get_amari_rate(s))],
            params={'tau': self.tau, 'h': self.h, 'A': self.A, 'sigma': self.sigma},
        )
        return System(self.label, elements=[field], interactions=[rate])
