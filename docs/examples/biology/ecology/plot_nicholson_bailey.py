"""
# Nicholson-Bailey

Hosts and the parasitoids that lay their eggs in them oscillate from generation to generation with an ever larger
amplitude, because their equilibrium is unstable: the populations spiral away from it until they crash.
"""

# %%
# The example builds `NicholsonBaileySystem` and starts it close to its equilibrium of about 27.7 hosts and 13.9
# parasitoids. The observer saves every generation with the default blueprint, whose primary view is the time series of
# both populations.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from shared.biology.populations import PopulationElement
from shared.checks import check_system
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, UpdateLaw
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role


class ParasitismInteraction(Interaction):
    """Nicholson-Bailey parasitism of hosts by parasitoids in discrete generations.

    Parasitoids search at random, so a host escapes with probability `exp(-a P)`, giving `H' = k H exp(-a P)` and
    `P' = c H (1 - exp(-a P))`.

    Args:
        label:
            The label of the interaction.

        host:
            The path of the host population `H`.

        parasitoid:
            The path of the parasitoid population `P`.

        k:
            The reproductive rate of the hosts.

        a:
            The searching efficiency of the parasitoids.

        c:
            The number of viable eggs a parasitoid lays in a host.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        host: Role,
        parasitoid: Role,
        k: Annotated[float, RealSet.open(0, oo)] = 2.0,
        a: Annotated[float, RealSet.open(0, oo)] = 0.05,
        c: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.host = host
        self.parasitoid = parasitoid
        self.k = k
        self.a = a
        self.c = c

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the next generations `k H exp(-a P)` and `c H (1 - exp(-a P))`.

        Args:
            context:
                The namespace of the bound elements, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        hosts, parasitoids = s.host.x, s.parasitoid.x
        escape = exp(-s.a * parasitoids)
        self.laws_ = [
            DynamicLaw(target=hosts, update=s.k * hosts * escape),
            DynamicLaw(target=parasitoids, update=s.c * hosts * (1 - escape)),
        ]


class NicholsonBaileySystem(BaseSystem):
    """Hosts and parasitoids in discrete generations.

    Their equilibrium is unstable to growing oscillations.

    The equilibrium is `H = k ln k / ((k - 1) a c)` and `P = ln k / a`. The system has the populations `hosts` and
    `parasitoids`.

    Args:
        hosts:
            The initial number of hosts.

        parasitoids:
            The initial number of parasitoids.

        k:
            The reproductive rate of the hosts.

        a:
            The searching efficiency of the parasitoids.

        c:
            The number of viable eggs a parasitoid lays in a host.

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
        - Nicholson and Bailey 1935
        - Argun et al. 2021
    """

    _topics = ('host-parasitoid', 'discrete map', 'oscillation')

    def __init__(
        self,
        *,
        hosts: float = 25.0,
        parasitoids: float = 10.0,
        k: float = 2.0,
        a: float = 0.05,
        c: float = 1.0,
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
        self.hosts = hosts
        self.parasitoids = parasitoids
        self.k = k
        self.a = a
        self.c = c

    def _build_system(self) -> System:
        """Return the system of hosts and parasitoids in discrete generations."""
        return System(
            self.label,
            elements=[PopulationElement('hosts', x=self.hosts), PopulationElement('parasitoids', x=self.parasitoids)],
            interactions=[
                ParasitismInteraction(
                    'parasitism',
                    host='hosts',
                    parasitoid='parasitoids',
                    k=self.k,
                    a=self.a,
                    c=self.c,
                ),
            ],
        )


SYSTEM = 'nicholson_bailey'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = (
    NicholsonBaileySystem(hosts=25.0, parasitoids=12.0).prepare().simulate(horizon=np.arange(31), observers=[observer])
)

# %%
# An unstable spiral
# ------------------
# The equilibrium is `H = k ln k / ((k - 1) a c)` and `P = ln k / a`. In the phase plane the generations should
# spiral outwards from it, until a crash leaves almost no hosts and the parasitoids starve.

hosts, parasitoids = trajectory.get_values('hosts.x'), trajectory.get_values('parasitoids.x')
before_crash = np.cumprod((hosts > 1) & (parasitoids > 1)).astype(bool)
hosts, parasitoids = hosts[before_crash], parasitoids[before_crash]
k, a, c = 2.0, 0.05, 1.0
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(hosts, parasitoids, 'o-', markersize=3, label='generations')
ax.plot(k * np.log(k) / ((k - 1) * a * c), np.log(k) / a, '*', color='black', markersize=12, label='equilibrium')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('hosts')
ax.set_ylabel('parasitoids')
ax.set_title(f'Generations spiral away from the equilibrium, crash after {before_crash.sum()} generations')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the equilibrium of Nicholson and Bailey is unstable.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _simulate(system, solver=None, *, until, dt=None, random_state=None):
    """Return the trajectory of a system, prepared and simulated with a solver and a seed if given."""
    if solver is not None:
        system.set_params(solver=solver)
    if random_state is not None and system.get_params(deep=False).get('random_state', 0) is None:
        system.set_params(random_state=random_state)
    return system.prepare().simulate(_horizon(until, dt))


def _run_until(system, until, *, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with its tuned settings unless others are given."""
    return _simulate(system, solver, until=until, dt=dt, random_state=random_state)


check_system(NicholsonBaileySystem(hosts=25.0, parasitoids=12.0))

# Check that the Nicholson-Bailey equilibrium is a fixed point that perturbations move away from.
k, a, c = 2.0, 0.05, 1.0
hosts, parasitoids = k * np.log(k) / ((k - 1) * a * c), np.log(k) / a
fixed = _run_until(NicholsonBaileySystem(hosts=hosts, parasitoids=parasitoids, k=k, a=a, c=c), 10, dt=1)
np.testing.assert_allclose(fixed.get_values('hosts.x')[-1], hosts, rtol=1e-06, atol=1e-12)
perturbed = _run_until(NicholsonBaileySystem(hosts=hosts * 1.05, parasitoids=parasitoids, k=k, a=a, c=c), 20, dt=1)
deviations = np.abs(perturbed.get_values('hosts.x') - hosts)
assert deviations[10:].max() > 3 * deviations[0]
assert '\nReferences:\n' in str(NicholsonBaileySystem.__doc__)
