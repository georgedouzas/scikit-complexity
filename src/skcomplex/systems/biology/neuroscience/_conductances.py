"""Neuroscience systems: conductance-based and reduced excitable neurons."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, Expression, exp, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, EventLaw, RateLaw
from ....core.components.laws.utils import laplacian
from ....core.components.spaces import LatticeSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.dynamics import EquationInteraction
from .types import GateRates

LATTICE_RANK = 2


class FitzHughNagumoInteraction(Interaction):
    """FitzHugh-Nagumo kinetics of a fast variable `v` and a slow recovery `w`.

    The fast variable and the recovery are states of a target.

    The fast variable follows `v' = v - v³/3 - w + I` and the recovery `w' = epsilon (v + a - b w)`. On a field the
    kinetics act on every cell, and a diffusion of the fast variable makes the medium excitable.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the element or field whose states follow the kinetics.

        fast:
            The name of the fast state, such as a membrane potential.

        slow:
            The name of the slow recovery state.

        a:
            The offset of the recovery.

        b:
            The damping of the recovery.

        epsilon:
            The time scale of the recovery.

        I:
            The applied current.

    Raises:
        ValidationError:
            A state name is not a name, or the fast and the slow state are the same.

    Examples:
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.biology.neuroscience import FitzHughNagumoInteraction
        >>> kinetics = FitzHughNagumoInteraction('kinetics', target='cell', I=0.5)
        >>> cell = Element('cell', values={'v': -1.2, 'w': -0.6})
        >>> system = System(elements=[cell], interactions=[kinetics]).prepare()
        >>> trajectory = system.simulate(horizon=100.0)
        >>> bool(trajectory.get_values('cell.v').max() > 1.5)
        True
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        fast: str = 'v',
        slow: str = 'w',
        a: float = 0.7,
        b: Annotated[float, RealSet.closed_open(0, oo)] = 0.8,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 0.08,
        I: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.fast = fast
        self.slow = slow
        self.a = a
        self.b = b
        self.epsilon = epsilon
        self.I = I

    def _check(self) -> None:
        """Raise an error for an argument the interaction cannot take.

        Raises:
            ValidationError:
                A state name is not a name, or the fast and the slow state are the same.
        """
        super()._check()
        names = (self.fast, self.slow)
        if not all(isinstance(name, str) and name.isidentifier() for name in names) or self.fast == self.slow:
            error_msg = f'{self.label!r} reads the states {names!r}. Give two different names of states.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the cubic fast kinetics and the slow linear recovery.

        Args:
            context:
                The namespace of the target.
        """
        super()._prepare(context)
        v, w, t = getattr(context.target, self.fast), getattr(context.target, self.slow), context.t
        self.laws_: list[BaseLaw] = [
            RateLaw(v.diff(t), v - v**3 / 3 - w + context.I),
            RateLaw(w.diff(t), context.epsilon * (v + context.a - context.b * w)),
        ]


class FitzHughNagumoNeuronElement(Element):
    """FitzHugh-Nagumo neuron, with a fast potential `v` and a slow recovery `w`.

    The neuron has no laws of its own. FitzHugh-Nagumo kinetics change it.

    Args:
        label:
            The label of the neuron.

        v:
            The initial potential.

        w:
            The initial recovery.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import FitzHughNagumoNeuronElement
        >>> FitzHughNagumoNeuronElement('neuron').w
        -0.6
    """

    def __init__(
        self,
        label: str,
        *,
        v: float = -1.2,
        w: float = -0.6,
    ) -> None:
        super().__init__(label)
        self.v = v
        self.w = w


class HodgkinHuxleyElement(Element):
    """Squid giant axon membrane of Hodgkin and Huxley.

    The membrane has sodium, potassium, and leak currents.

    The potential follows `C v' = I - g_Na m³ h (v - E_Na) - g_K n⁴ (v - E_K) - g_L (v - E_L)`, and each gate `x` of
    `n`, `m`, and `h` relaxes as `x' = alpha_x(v) (1 - x) - beta_x(v) x`, in the modern convention with rest near -65
    mV. Upward crossings of 0 mV are recorded as `spike` events. Units are mV, ms, mS/cm², and µA/cm². The element holds
    the states and has no laws of its own. The current, gating, and crossing interactions of `HodgkinHuxleySystem` hold
    the parameters.

    Args:
        label:
            The label of the neuron.

        v:
            The initial membrane potential.

        n:
            The initial potassium activation.

        m:
            The initial sodium activation.

        h:
            The initial sodium inactivation.

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import HodgkinHuxleyElement
        >>> HodgkinHuxleyElement('axon', v=-65.0).v
        -65.0
    """

    def __init__(
        self,
        label: str,
        *,
        v: float = -65.0,
        n: Annotated[float, RealSet.closed_open(0, oo)] = 0.3177,
        m: Annotated[float, RealSet.closed_open(0, oo)] = 0.0529,
        h: Annotated[float, RealSet.closed_open(0, oo)] = 0.5961,
    ) -> None:
        super().__init__(label)
        self.v = v
        self.n = n
        self.m = m
        self.h = h


class HodgkinHuxleySystem(BaseSystem):
    """The Hodgkin-Huxley neuron.

    Its sodium and potassium channels produce action potentials.

    The gates start at their steady state at the initial potential, and the current is switched on at the start. A
    constant current above about 6.2 µA/cm² makes the neuron fire periodically, and a weaker one gives at most a few
    spikes before it settles. The system has the potential `neuron.v`, the gates `neuron.n`, `neuron.m`, and `neuron.h`,
    and its spikes as `spike` events.

    `simulate()` runs to time 50 in frames 0.1 apart by default.

    Args:
        v:
            The initial membrane potential in mV.

        I:
            The applied current in µA/cm².

        C:
            The membrane capacitance in µF/cm².

        g_na:
            The maximal sodium conductance in mS/cm².

        g_k:
            The maximal potassium conductance in mS/cm².

        g_l:
            The leak conductance in mS/cm².

        e_na:
            The sodium reversal potential.

        e_k:
            The potassium reversal potential.

        e_l:
            The leak reversal potential.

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
        - Hodgkin and Huxley 1952
        - Rinzel and Miller 1980
        - Trzaska 2023
        - arXiv:2112.12147

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import HodgkinHuxleySystem
        >>> round(HodgkinHuxleySystem().prepare().system_.elements[0].h, 4)
        0.5961
    """

    _horizon = np.arange(501) * 0.1

    _topics = ('neuron', 'excitability', 'spiking', 'conductance')

    def __init__(
        self,
        *,
        v: float = -65.0,
        I: float = 10.0,
        C: float = 1.0,
        g_na: float = 120.0,
        g_k: float = 36.0,
        g_l: float = 0.3,
        e_na: float = 50.0,
        e_k: float = -77.0,
        e_l: float = -54.387,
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
        self.v = v
        self.I = I
        self.C = C
        self.g_na = g_na
        self.g_k = g_k
        self.g_l = g_l
        self.e_na = e_na
        self.e_k = e_k
        self.e_l = e_l

    @staticmethod
    def _get_gate_rates(v: Expression) -> GateRates:
        """Return the opening and closing rates per ms of the gates `n`, `m`, and `h`.

        The rates are at a potential in mV.
        """
        return {
            'n': (0.01 * (v + 55) / (1 - exp(-(v + 55) / 10)), 0.125 * exp(-(v + 65) / 80)),
            'm': (0.1 * (v + 40) / (1 - exp(-(v + 40) / 10)), 4 * exp(-(v + 65) / 18)),
            'h': (0.07 * exp(-(v + 65) / 20), 1 / (1 + exp(-(v + 35) / 10))),
        }

    def _get_gate_kinetics(self, gate: str) -> Callable[[SimpleNamespace], list[BaseLaw]]:
        """Return the rate `alpha(v) (1 - x) - beta(v) x` of a gate `x`.

        The rate is a function of the namespace of the neuron.
        """

        def kinetics(s: SimpleNamespace) -> list[BaseLaw]:
            opening, closing = self._get_gate_rates(s.target.v)[gate]
            x = getattr(s.target, gate)
            return [RateLaw(x, opening * (1 - x) - closing * x)]

        return kinetics

    def _get_resting_gates(self, v: float) -> dict[str, float]:
        """Return the steady-state opening of every gate at a fixed potential in mV."""
        return {
            gate: float(opening / (opening + closing)) for gate, (opening, closing) in self._get_gate_rates(v).items()
        }

    def _build_system(self) -> System:
        """Return the system of the Hodgkin-Huxley neuron."""
        gates = self._get_resting_gates(self.v)
        return System(
            self.label,
            elements=[
                HodgkinHuxleyElement(
                    'neuron',
                    v=self.v,
                    n=gates['n'],
                    m=gates['m'],
                    h=gates['h'],
                ),
            ],
            interactions=[
                Interaction(
                    'applied_current',
                    roles={'target': 'neuron'},
                    params={'I': self.I, 'C': self.C},
                    laws=lambda s: [RateLaw(s.target.v, s.I / s.C)],
                ),
                Interaction(
                    'sodium_current',
                    roles={'target': 'neuron'},
                    params={'g_na': self.g_na, 'e_na': self.e_na, 'C': self.C},
                    laws=lambda s: [
                        RateLaw(
                            s.target.v,
                            -s.g_na * s.target.m**3 * s.target.h * (s.target.v - s.e_na) / s.C,
                        ),
                    ],
                ),
                Interaction(
                    'potassium_current',
                    roles={'target': 'neuron'},
                    params={'g_k': self.g_k, 'e_k': self.e_k, 'C': self.C},
                    laws=lambda s: [
                        RateLaw(s.target.v, -s.g_k * s.target.n**4 * (s.target.v - s.e_k) / s.C),
                    ],
                ),
                Interaction(
                    'leak_current',
                    roles={'target': 'neuron'},
                    params={'g_l': self.g_l, 'e_l': self.e_l, 'C': self.C},
                    laws=lambda s: [RateLaw(s.target.v, -s.g_l * (s.target.v - s.e_l) / s.C)],
                ),
                *[
                    Interaction(f'{gate}_gating', roles={'target': 'neuron'}, laws=self._get_gate_kinetics(gate))
                    for gate in ('n', 'm', 'h')
                ],
                Interaction(
                    'spike',
                    roles={'target': 'neuron'},
                    laws=lambda s: [EventLaw(SR(s.target.v), None, 1, False, label='spike')],
                ),
            ],
        )


class FitzhughNagumoSystem(BaseSystem):
    """The FitzHugh-Nagumo neuron, alone or as the sites of an excitable medium.

    It is the two-variable reduction of Hodgkin and Huxley's excitable membrane.

    Without current the neuron rests on a stable fixed point and answers a large enough kick with one spike. A current
    `I` between about 0.33 and 1.42 destabilizes the rest and the neuron fires periodically. Alone, the system has the
    potential `neuron.v` and the recovery `neuron.w`.

    Given a `shape`, every site of a lattice with zero-flux edges holds a neuron and the potential diffuses, as in
    cardiac tissue. The upper half starts excited and the left half refractory, so the free end of the broken wave
    rotates into a spiral. The system then has the potential `medium.v` and the recovery `medium.w`, and a lattice of
    100 by 100 sites runs fast with `solver=RungeKuttaSolver(dt=0.05)`.

    `simulate()` runs to time 100 in frames 0.2 apart by default.

    Args:
        shape:
            The number of rows and columns of the lattice of the medium, or `None` for one neuron.

        v:
            The initial potential, or the potential at rest outside the excited half of the medium.

        w:
            The initial recovery, or the recovery at rest outside the refractory half of the medium.

        a:
            The offset of the recovery.

        b:
            The damping of the recovery.

        epsilon:
            The time scale of the recovery.

        I:
            The applied current.

        D:
            The diffusion of the potential in the medium.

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
        - FitzHugh 1961
        - Nagumo, Arimoto, and Yoshizawa 1962
        - Trzaska 2023
        - Datseris and Parlitz 2022
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.biology.neuroscience import FitzhughNagumoSystem
        >>> FitzhughNagumoSystem(I=0.0).prepare().system_.interactions[0].I
        0.0
        >>> FitzhughNagumoSystem(shape=(20, 20), epsilon=0.02).prepare().system_.space.shape
        (20, 20)
    """

    _horizon = np.arange(501) * 0.2

    _topics = ('neuron', 'excitability', 'relaxation oscillations', 'field', 'excitable media', 'spirals', 'pde')

    def __init__(
        self,
        *,
        shape: Sequence[int] | None = None,
        v: float = -1.2,
        w: float = -0.6,
        a: float = 0.7,
        b: float = 0.8,
        epsilon: float = 0.08,
        I: float = 0.5,
        D: float = 1.0,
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
        self.shape = shape
        self.v = v
        self.w = w
        self.a = a
        self.b = b
        self.epsilon = epsilon
        self.I = I
        self.D = D

    def _check(self) -> None:
        """Raise an error for a lattice that is not two positive sizes or a negative diffusion.

        Raises:
            ValidationError:
                The shape is not two positive integers, or the diffusion is negative.
        """
        super()._check()
        if self.shape is not None and (
            len(self.shape) != LATTICE_RANK or not all(isinstance(size, int) and size > 0 for size in self.shape)
        ):
            error_msg = (
                f'The shape of FitzhughNagumoSystem {self.label!r} is {self.shape!r}. Give two positive integers or '
                '`None` for one neuron.'
            )
            raise ValidationError(error_msg)
        if self.D < 0:
            error_msg = (
                f'The diffusion D of FitzhughNagumoSystem {self.label!r} is {self.D!r}. Give a nonnegative number.'
            )
            raise ValidationError(error_msg)

    @staticmethod
    def _get_diffusion(namespace: SimpleNamespace) -> Expression:
        """Return the diffusion `D laplacian(v)` of the potential of the medium, with `D` of the interaction."""
        return namespace.D * laplacian(namespace.target.v)

    def _build_system(self) -> System:
        """Return the system of the FitzHugh-Nagumo neuron or medium."""
        target = 'neuron' if self.shape is None else 'medium'
        kinetics = FitzHughNagumoInteraction(
            'kinetics',
            target=target,
            a=self.a,
            b=self.b,
            epsilon=self.epsilon,
            I=self.I,
        )
        if self.shape is None:
            return System(
                self.label,
                elements=[FitzHughNagumoNeuronElement('neuron', v=self.v, w=self.w)],
                interactions=[kinetics],
            )
        rows, columns = self.shape
        space = LatticeSpace((rows, columns), boundary='reflecting')
        v, w = np.full((rows, columns), float(self.v)), np.full((rows, columns), float(self.w))
        v[: rows // 2, :] = 1.5
        w[:, : columns // 2] = 1.0
        diffusion = EquationInteraction(
            'v_diffusion',
            target='medium',
            equations={'v': self._get_diffusion},
            params={'D': self.D},
        )
        return System(
            self.label,
            elements=[Element('medium', values={'v': v, 'w': w}, space=space)],
            interactions=[kinetics, diffusion],
            space=space,
        )
