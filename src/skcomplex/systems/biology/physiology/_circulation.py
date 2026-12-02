"""Physiology systems: lumped circulation of the blood."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, sin
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import mod, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class ChamberElement(Element):
    """Elastic compartment of blood, a heart chamber or a vascular bed.

    Its pressure is the elastance times the volume.

    The pressure is `E(t) (V - V0)`. The elastance of a heart chamber rises from `E_min` to `E_max` and back as a half
    sine during the systole that starts every `period`, and the elastance of a vessel stays at `E_min` when `E_max`
    equals it. Volumes are in ml, pressures in mmHg, and times in s.

    Args:
        label:
            The label of the chamber.

        V:
            The initial volume.

        V0:
            The unstressed volume.

        E_min:
            The elastance in diastole, the inverse of the compliance.

        E_max:
            The largest elastance in systole.

        period:
            The duration of a heartbeat.

        systole:
            The duration of the contraction.

    Examples:
        >>> from skcomplex.systems.biology.physiology import ChamberElement
        >>> ChamberElement('arteries', V=150.0, E_min=0.8, E_max=0.8).E_max
        0.8
    """

    def __init__(
        self,
        label: str,
        *,
        V: Annotated[float, RealSet.closed_open(0, oo)] = 100.0,
        V0: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        E_min: Annotated[float, RealSet.open(0, oo)] = 1.0,
        E_max: Annotated[float, RealSet.open(0, oo)] = 1.0,
        period: Annotated[float, RealSet.open(0, oo)] = 0.8,
        systole: Annotated[float, RealSet.open(0, oo)] = 0.3,
    ) -> None:
        super().__init__(label)
        self.V = V
        self.V0 = V0
        self.E_min = E_min
        self.E_max = E_max
        self.period = period
        self.systole = systole


class ResistiveFlowInteraction(Interaction):
    """Flow of blood from one chamber to another through a resistance.

    The flow is `Q = (P_source - P_target) / R`.

    A valve lets blood pass forward only, so the flow is zero when the target pressure is higher.

    Args:
        label:
            The label of the interaction.

        source:
            The path of the chamber the blood leaves.

        target:
            The path of the chamber the blood enters.

        R:
            The resistance in mmHg s/ml.

        valve:
            Whether a valve prevents backward flow.

    Examples:
        >>> from skcomplex.systems.biology.physiology import ResistiveFlowInteraction
        >>> ResistiveFlowInteraction('aortic_valve', source='ventricle', target='arteries', valve=True).valve
        True
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        target: Role,
        R: Annotated[float, RealSet.open(0, oo)] = 1.0,
        valve: bool = False,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.target = target
        self.R = R
        self.valve = valve

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the flow of blood from the source chamber to the target chamber.

        Args:
            context:
                The namespace of the two chambers.
        """
        super()._prepare(context)
        flow = {context.source.V: -1, context.target.V: +1}
        self.laws_: list[BaseLaw] = [RateLaw(flow, self._get_flow(context), label='flow')]

    def _get_pressure(self, chamber: SimpleNamespace, t: Expression) -> Expression:
        """Return the pressure of a chamber.

        It is its elastance times its volume above the unstressed volume.
        """
        phase = mod(t, chamber.period)
        activation = where(phase < chamber.systole, sin(math.pi * phase / chamber.systole), 0)
        return (chamber.E_min + (chamber.E_max - chamber.E_min) * activation) * (chamber.V - chamber.V0)

    def _get_flow(self, s: SimpleNamespace) -> Expression:
        """Return the flow of the pressure drop through the resistance.

        It is zero backwards through a valve.
        """
        drop = self._get_pressure(s.source, s.t) - self._get_pressure(s.target, s.t)
        return where(drop > 0, drop / s.R, 0) if self.valve else drop / s.R


class CardiovascularSystem(BaseSystem):
    """A closed lumped system of the systemic circulation.

    A left ventricle of varying elastance drives it.

    Blood leaves the ventricle through the aortic valve into the compliant arteries, flows through the systemic
    resistance into the veins, and returns through the mitral valve. The ventricle stiffens in systole, so the system
    beats, the valves open and close, and the total volume of blood stays constant. With the defaults the arterial
    pressure swings between about 80 and 120 mmHg. The system has the volumes `ventricle.V`, `arteries.V`, and
    `veins.V`.

    Args:
        heart_rate:
            The number of beats per minute.

        E_max:
            The largest elastance of the ventricle in mmHg/ml.

        R_systemic:
            The systemic resistance in mmHg s/ml.

        C_arterial:
            The arterial compliance in ml/mmHg.

        C_venous:
            The venous compliance in ml/mmHg.

        volume:
            The total volume of blood in ml, split at the start among the ventricle, arteries, and veins.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        until:
            The end time of a run.

        dt:
            The time between frames, or `None` for the default of the form of the problem.

        observables:
            The observables recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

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
        - Suga and Sagawa 1974
        - Trzaska 2023

    Examples:
        >>> from skcomplex.systems.biology.physiology import CardiovascularSystem
        >>> sum(chamber.V for chamber in CardiovascularSystem().prepare().system_.elements)
        1500.0
    """

    _topics = ('cardiovascular', 'circulation', 'lumped system', 'hybrid')

    def __init__(
        self,
        *,
        heart_rate: float = 75.0,
        E_max: float = 2.5,
        R_systemic: float = 1.0,
        C_arterial: float = 1.3,
        C_venous: float = 50.0,
        volume: float = 1500.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        until: float | None = 8.0,
        dt: float | None = 0.02,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            label,
            random_state=random_state,
            until=until,
            dt=dt,
            observables=observables,
            invariants=invariants,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.heart_rate = heart_rate
        self.E_max = E_max
        self.R_systemic = R_systemic
        self.C_arterial = C_arterial
        self.C_venous = C_venous
        self.volume = volume

    def _prepare(self, context: None = None) -> None:
        """Set a closed lumped system of the systemic circulation.

        Args:
            context:
                Nothing: a system prepares on its own components.
        """
        super()._prepare(context)
        period = 60.0 / self.heart_rate
        systole = 0.375 * period
        ventricle = ChamberElement(
            'ventricle',
            V=0.1 * self.volume,
            V0=10.0,
            E_min=0.08,
            E_max=self.E_max,
            period=period,
            systole=systole,
        )
        arteries = ChamberElement(
            'arteries',
            V=0.3 * self.volume,
            V0=250.0,
            E_min=1 / self.C_arterial,
            E_max=1 / self.C_arterial,
            period=period,
            systole=systole,
        )
        veins = ChamberElement(
            'veins',
            V=0.6 * self.volume,
            V0=500.0,
            E_min=1 / self.C_venous,
            E_max=1 / self.C_venous,
            period=period,
            systole=systole,
        )
        flows = [
            ResistiveFlowInteraction('aortic_valve', source='ventricle', target='arteries', R=0.02, valve=True),
            ResistiveFlowInteraction('systemic', source='arteries', target='veins', R=self.R_systemic),
            ResistiveFlowInteraction('mitral_valve', source='veins', target='ventricle', R=0.02, valve=True),
        ]
        self.system_ = System(self.label, elements=[ventricle, arteries, veins], interactions=flows)
