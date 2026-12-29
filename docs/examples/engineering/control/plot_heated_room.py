"""
# Heated room

A room is assembled from thermal and electrical components: a voltage source, a switched heating resistor, the air of
the room, and a wall to the outside. A thermostat with hysteresis opens the switch above its band and closes it below,
so the temperature cycles inside the band.
"""

# %%
# The room starts at 10 °C with 5 °C outside and a setting of 20 °C, and runs for four hours. The default blueprint
# shows the temperatures and the power.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.engineering.electrical import BranchInteraction, GroundInteraction, VoltageSourceInteraction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role

POSITIVE = RealSet.open(0, oo)


class HeatCapacityInteraction(Interaction):
    """Heat capacity `C` of a node of temperature `T`, which stores the heat `C T'` that flows into the node.

    The heat flows of the components that join a node add into its balance, which is zero, so with a capacity the node
    warms at `T' = Q / C` under the net heat flow `Q` into it.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        node:
            The path of the node, an element with the temperature `T`.

        C:
            The heat capacity.
    """

    def __init__(self, label: str, *, node: Role, C: Annotated[float, POSITIVE] = 1.0) -> None:
        super().__init__(label)
        self.node = node
        self.C = C

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the heat the capacity stores as a term of the balance of the node.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        T = context.get_value(f'{self.node}.T')
        self.laws_: list[DynamicLaw | StaticLaw] = [
            StaticLaw(constraint=-context.get_value('C') * T.diff(context.get_value('time')) == 0, over=T),
        ]


class ThermalConductorInteraction(Interaction):
    """Conductor of the heat flow `G (a.T - b.T)` from the node `a` to the node `b`.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the node the heat leaves.

        b:
            The path of the node the heat enters.

        G:
            The thermal conductance.
    """

    def __init__(self, label: str, *, a: Role, b: Role, G: Annotated[float, POSITIVE] = 1.0) -> None:
        super().__init__(label)
        self.a = a
        self.b = b
        self.G = G

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the heat flow as a term of the balances of both nodes.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        a, b = context.get_value(f'{self.a}.T'), context.get_value(f'{self.b}.T')
        flow = context.get_value('G') * (a - b)
        self.laws_: list[DynamicLaw | StaticLaw] = [
            StaticLaw(constraint=-flow == 0, over=a),
            StaticLaw(constraint=flow == 0, over=b),
        ]


class ConvectionInteraction(Interaction):
    """Surface of a node that loses the heat flow `h (T - fluid)` to a fluid of a fixed temperature.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        node:
            The path of the node, an element with the temperature `T`.

        h:
            The convective conductance of the surface.

        fluid:
            The temperature of the fluid.
    """

    def __init__(
        self,
        label: str,
        *,
        node: Role,
        h: Annotated[float, POSITIVE] = 1.0,
        fluid: float = 0.0,
    ) -> None:
        super().__init__(label)
        self.node = node
        self.h = h
        self.fluid = fluid

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the heat lost to the fluid as a term of the balance of the node.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        T = context.get_value(f'{self.node}.T')
        self.laws_: list[DynamicLaw | StaticLaw] = [
            StaticLaw(constraint=-context.get_value('h') * (T - context.get_value('fluid')) == 0, over=T),
        ]


class HeatingResistorInteraction(BranchInteraction):
    """Resistor between the electrical nodes `a` and `b` that heats the thermal node `heated`.

    It conducts while the value `closed` of the element `switch` is 1. Its current is `closed (a.v - b.v) / R`, and
    the power it dissipates, the voltage times the current, flows into the heated node.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        a:
            The path of the electrical node the current leaves.

        b:
            The path of the electrical node the current enters.

        heated:
            The path of the thermal node the heat enters, an element with the temperature `T`.

        switch:
            The path of the element that holds the switch `closed`, 1 for closed and 0 for open.

        R:
            The resistance.
    """

    def __init__(
        self,
        label: str,
        *,
        a: Role,
        b: Role,
        heated: Role,
        switch: Role,
        R: Annotated[float, POSITIVE] = 1.0,
    ) -> None:
        super().__init__(label, a=a, b=b)
        self.heated = heated
        self.switch = switch
        self.R = R

    def _get_branch_laws(self, s: SimpleNamespace) -> list[DynamicLaw | StaticLaw]:
        """Return the switched current into both electrical balances and the power into the thermal balance."""
        a, b = s.get_value(f'{self.a}.v'), s.get_value(f'{self.b}.v')
        voltage = a - b
        current = s.get_value(f'{self.switch}.closed') * voltage / s.get_value('R')
        return [
            StaticLaw(constraint=-current == 0, over=a),
            StaticLaw(constraint=current == 0, over=b),
            StaticLaw(constraint=voltage * current == 0, over=s.get_value(f'{self.heated}.T')),
        ]


class SwitchInteraction(Interaction):
    """Switch that opens or closes when the temperature of a sensor crosses a threshold.

    When the temperature `T` of `sensor` crosses `threshold` in `direction`, the value `closed` of `switch` becomes
    `value`, as a thermostat switches a heater or a pressure switch a pump.

    Args:
        label:
            The label of the interaction, which names its events.

        sensor:
            The path of the element whose temperature `T` the switch watches.

        switch:
            The path of the element that holds the switch `closed`.

        threshold:
            The temperature at which the switch acts.

        value:
            The value the switch takes, 1 for closed and 0 for open.

        direction:
            The direction of the crossing, 1 when the temperature rises and -1 when it falls.
    """

    def __init__(
        self,
        label: str,
        *,
        sensor: Role,
        switch: Role,
        threshold: float = 0.0,
        value: float = 0.0,
        direction: int = 1,
    ) -> None:
        super().__init__(label)
        self.sensor = sensor
        self.switch = switch
        self.threshold = threshold
        self.value = value
        self.direction = direction

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the crossing of the threshold and the value of the switch it sets.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        guard = context.get_value(f'{self.sensor}.T') - context.get_value('threshold')
        self.laws_: list[DynamicLaw | StaticLaw] = [
            DynamicLaw(
                events={
                    self.label: {
                        'when': guard,
                        'reset': {context.get_value(f'{self.switch}.closed'): context.get_value('value')},
                        'direction': self.direction,
                    },
                },
            ),
        ]


def _get_heating_power(s: SimpleNamespace) -> Expression:
    """Return the power that the source delivers to the heater."""
    power: Expression = -(s.supply.v - s.neutral.v) * s.source.i
    return power


class HeatedRoomSystem(BaseSystem):
    """A room assembled from thermal and electrical components.

    It is heated under a thermostat with hysteresis. A voltage source drives a heating resistor whose heat enters the
    room, and the room loses heat through a wall of its own heat capacity to the outside air. The thermostat opens the
    switch of the resistor when the room rises through `setting + band / 2` and closes it when the room falls through
    `setting - band / 2`. The system has the room temperature `room.T` and the switch `heater.closed`, in seconds.

    Args:
        T:
            The initial temperature of the room.

        setting:
            The temperature the thermostat keeps.

        band:
            The width of the hysteresis band around the setting.

        outside:
            The temperature of the outside air, which is also the initial temperature of the wall.

        V:
            The voltage of the source.

        R:
            The resistance of the heater.

        C:
            The heat capacity of the room.

        wall_capacity:
            The heat capacity of the wall.

        wall_conductance:
            The thermal conductance between the room and the wall.

        surface_conductance:
            The convective conductance between the wall and the outside air.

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
        - Fritzson 2015
    """

    _topics = ('control', 'thermal', 'acausal components', 'hysteresis', 'ode', 'events')
    _observables = (Observable('power', _get_heating_power),)

    def __init__(
        self,
        *,
        T: float = 10.0,
        setting: float = 20.0,
        band: float = 1.0,
        outside: float = 5.0,
        V: float = 230.0,
        R: float = 25.0,
        C: float = 2e5,
        wall_capacity: float = 1e6,
        wall_conductance: float = 100.0,
        surface_conductance: float = 50.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = _observables,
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
        self.T = T
        self.setting = setting
        self.band = band
        self.outside = outside
        self.V = V
        self.R = R
        self.C = C
        self.wall_capacity = wall_capacity
        self.wall_conductance = wall_conductance
        self.surface_conductance = surface_conductance

    def _build_system(self) -> System:
        """Return the components of the system built from its model constants."""
        upper, lower = self.setting + self.band / 2, self.setting - self.band / 2
        return System(
            self.label,
            components=[
                Element('supply', states={'v': 0.0}),
                Element('neutral', states={'v': 0.0}),
                Element('source', states={'i': 0.0}),
                Element('earth', states={'i': 0.0}),
                Element('heater', states={'closed': 1.0}),
                Element('room', states={'T': self.T}),
                Element('wall', states={'T': self.outside}),
                VoltageSourceInteraction('mains', a='supply', b='neutral', branch='source', V=self.V),
                GroundInteraction('ground', node='neutral', branch='earth'),
                HeatingResistorInteraction(
                    'heating',
                    a='supply',
                    b='neutral',
                    heated='room',
                    switch='heater',
                    R=self.R,
                ),
                HeatCapacityInteraction('air', node='room', C=self.C),
                ThermalConductorInteraction('inner', a='room', b='wall', G=self.wall_conductance),
                HeatCapacityInteraction('masonry', node='wall', C=self.wall_capacity),
                ConvectionInteraction('surface', node='wall', h=self.surface_conductance, fluid=self.outside),
                SwitchInteraction('open_switch', sensor='room', switch='heater', threshold=upper, value=0.0),
                SwitchInteraction(
                    'close_switch',
                    sensor='room',
                    switch='heater',
                    threshold=lower,
                    value=1.0,
                    direction=-1,
                ),
            ],
        )


SYSTEM = 'heated_room'

system = HeatedRoomSystem()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=5)
trajectory = system.prepare().simulate(horizon=np.arange(1441) * 10, observers=[observer])

# %%
# Temperature inside the band
# ---------------------------
# Once warm, the room stays between 19.5 °C and 20.5 °C while the heater switches on and off.

hours = trajectory.times / 3600
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(hours, trajectory.get_values('room.T'))
ax.axhline(19.5, color='black', linestyle='--')
ax.axhline(20.5, color='black', linestyle='--')
ax.set_xlabel('hours')
ax.set_ylabel('room temperature (°C)')
ax.set_title('A thermostat with hysteresis')
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the room rises to the band of its thermostat and stays in it,
# the heater draws `V^2 / R` while its switch is closed, and a body cools through a conductor and convection in
# closed form.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


check_system(HeatedRoomSystem())

checked = HeatedRoomSystem().prepare().simulate(horizon=_horizon(14400, 10))
temperature = checked.get_values('room.T').ravel()
reached = int(np.argmax(temperature >= 19.5))
assert np.isclose(temperature[0], 10.0)
assert reached > 0
assert np.all(np.diff(temperature[: reached + 1]) > 0)
assert temperature[reached:].min() >= 19.5 - 1e-6
assert temperature[reached:].max() <= 20.5 + 1e-6
opened = [event for event in checked.events if event.label == 'open_switch']
closed = [event for event in checked.events if event.label == 'close_switch']
assert len(opened) >= 2
assert len(closed) >= 2
assert set(np.unique(checked.get_values('heater.closed'))) == {0.0, 1.0}

checked = HeatedRoomSystem().prepare().simulate(horizon=_horizon(200, 10))
assert np.allclose(checked.get_values('power').ravel(), 230.0**2 / 25.0)

cooling = System(
    components=[
        Element('body', states={'T': 80.0}),
        Element('skin', states={'T': 0.0}),
        HeatCapacityInteraction('capacity', node='body', C=4.0),
        ThermalConductorInteraction('wall', a='body', b='skin', G=2.0),
        ConvectionInteraction('surface', node='skin', h=2.0, fluid=20.0),
    ],
)
checked = cooling.prepare().simulate(horizon=_horizon(5, 0.5))
expected = 20.0 + 60.0 * np.exp(-checked.times * (2.0 * 2.0 / (2.0 + 2.0)) / 4.0)
assert np.allclose(checked.get_values('body.T').ravel(), expected, rtol=1e-4)
assert np.allclose(checked.get_values('skin.T').ravel(), (expected + 20.0) / 2, rtol=1e-4)
