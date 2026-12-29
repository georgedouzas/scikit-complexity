"""
# Chemical Langevin equation

Schlögl's reaction has a low stable state near 17 molecules of `X` and a high one near 113. In a small volume the
intrinsic noise of the reactions is strong enough to carry the system across the barrier between them, so it
fluctuates around one state for a while and then switches to the other, again and again.
"""

# %%
# The example builds `ChemicalLangevinEquationSystem` with its default rate constants, Gillespie's scaled to a volume
# five times smaller, and starts at `x = 50`. It is integrated with the Euler-Maruyama scheme for 200 time units. The
# default blueprint shows `x` in one time series view.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import Expression, oo, var
from sage.sets.real_set import RealSet

from shared.checks import check_system, expect_error
from shared.general.elements import NonnegativeElement
from shared.general.reactions import ReactionInteraction
from skcomplex.analysis import distribution
from skcomplex.components.spaces import LatticeSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, System
from skcomplex.types import Observable, Role

X = ('reactor', 'x')
FIELDS = ('rate', 'noise', 'jumps')


SOLVER = SDESolver(dt=1e-3)


class SchloglElement(Element):
    """Reactor of Schlögl's reaction, the number of molecules of `X`.

    The buffered species are `A` and `B`.

    The reactions of `ChemicalLangevinEquationSystem` change `x` and hold the rate constants and the constant numbers
    of molecules of `A` and `B`.

    Args:
        label:
            The label of the reactor.

        x:
            The initial number of molecules of `X`.
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 50.0,
    ) -> None:
        super().__init__(label)
        self.x = x


class ChemicalLangevinEquationSystem(BaseSystem):
    """The chemical Langevin equation of Schlögl's bistable reaction.

    Its noise switches between two states.

    The channels `A + 2X -> 3X`, `3X -> A + 2X`, `B -> X`, and `X -> B` have the propensities `c1 A x (x - 1) / 2`,
    `c2 x (x - 1) (x - 2) / 6`, `c3 B`, and `c4 x`. Every channel adds its propensity times its change of `x` to the
    drift and drives `x` with its own Wiener process of amplitude the square root of its propensity. The default rate
    constants are those of Gillespie 2000 scaled to a volume five times smaller, so the stable states lie near 17 and
    113 molecules and the noise switches between them within 200 time units. The number of molecules is `reactor.x`.
    Each channel holds its rate constant as `k`, and the autocatalysis and the production hold `A` and `B`.

    Args:
        x:
            The initial number of molecules of `X`.

        c1:
            The rate constant of the autocatalytic production.

        c2:
            The rate constant of the reverse of the autocatalytic production.

        c3:
            The rate constant of the production from `B`.

        c4:
            The rate constant of the conversion into `B`.

        A:
            The constant number of molecules of `A`.

        B:
            The constant number of molecules of `B`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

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
            The solver of the problem: by default the one the system is tuned to, `'auto'` for the one the problem
            chooses, the name of a solver, such as `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Schlögl 1972
        - Gillespie 2000
        - Trzaska 2023
    """

    _topics = ('sde', 'chemical Langevin equation', 'bistability', 'noise')

    def __init__(
        self,
        *,
        x: float = 50.0,
        c1: float = 1.5e-6,
        c2: float = 2.5e-3,
        c3: float = 2e-4,
        c4: float = 3.5,
        A: float = 1e5,
        B: float = 2e5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SOLVER,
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
        self.x = x
        self.c1 = c1
        self.c2 = c2
        self.c3 = c3
        self.c4 = c4
        self.A = A
        self.B = B

    @staticmethod
    def _get_autocatalysis(s: SimpleNamespace) -> Expression:
        """Return the propensity `c1 A x (x - 1) / 2` of `A + 2X -> 3X`."""
        x = s.get_value('reactor.x')
        return s.get_value('k') / 2 * s.get_value('A') * x * (x - 1)

    @staticmethod
    def _get_reversal(s: SimpleNamespace) -> Expression:
        """Return the propensity `c2 x (x - 1) (x - 2) / 6` of `3X -> A + 2X`."""
        x = s.get_value('reactor.x')
        return s.get_value('k') / 6 * x * (x - 1) * (x - 2)

    @staticmethod
    def _get_production(s: SimpleNamespace) -> Expression:
        """Return the propensity `c3 B` of `B -> X`."""
        return s.get_value('k') * s.get_value('B')

    def _build_system(self) -> System:
        """Return the reactor and the four channels of Schlögl's reaction.

        The channels are chemical Langevin equations.
        """
        return System(
            self.label,
            components=[
                SchloglElement('reactor', x=self.x),
                ReactionInteraction(
                    'autocatalysis',
                    reactants={X: 2},
                    products={X: 3},
                    k=self.c1,
                    propensity=self._get_autocatalysis,
                    constants={'A': self.A},
                    mode='langevin',
                ),
                ReactionInteraction(
                    'reversal',
                    reactants={X: 3},
                    products={X: 2},
                    k=self.c2,
                    propensity=self._get_reversal,
                    mode='langevin',
                ),
                ReactionInteraction(
                    'production',
                    products={X: 1},
                    k=self.c3,
                    propensity=self._get_production,
                    constants={'B': self.B},
                    mode='langevin',
                ),
                ReactionInteraction('conversion', reactants={X: 1}, k=self.c4, mode='langevin'),
            ],
        )


SYSTEM = 'chemical_langevin_equation'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=20)
trajectory = (
    ChemicalLangevinEquationSystem(random_state=0)
    .prepare()
    .simulate(horizon=np.arange(4001) * 0.05, observers=[observer])
)

# %%
# Two states and the switches between them
# ----------------------------------------
# The deterministic drift `c1 A x (x - 1) / 2 - c2 x (x - 1) (x - 2) / 6 + c3 B - c4 x` has two stable roots and an
# unstable one between them. The run should spend its time near the two stable roots, so the histogram of `x` should
# have two peaks at them and a dip at the unstable root, which the switches cross.

c1, c2, c3, c4, A, B = 1.5e-6, 2.5e-3, 2e-4, 3.5, 1e5, 2e5
drift = np.polynomial.Polynomial([c3 * B, -c1 * A / 2 - c4 - c2 / 3, c1 * A / 2 + c2 / 2, -c2 / 6])
roots = np.sort(drift.roots().real)
x = trajectory.get_values('reactor.x')
histogram = distribution(x[trajectory.times > 5], kind='histogram', kind_params={'bins': 40})
edges, density = histogram.edges, histogram.density
fig, (series, distribution) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, x, linewidth=0.5)
for root in roots:
    series.axhline(root, color='black', linestyle='--', linewidth=0.8)
series.set_xlabel('time')
series.set_ylabel('molecules x')
series.set_title('Noise-driven switches between two states')
distribution.stairs(density, edges, fill=True, alpha=0.5)
for root, label in zip(roots, ['stable', 'unstable', 'stable'], strict=True):
    distribution.axvline(root, color='black', linestyle='--' if label == 'stable' else ':', linewidth=1)
distribution.set_xlabel('molecules x')
distribution.set_ylabel('probability density')
distribution.set_title('Two peaks at the stable states')
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, fluctuates around its low or its high state by its start,
# switches between them by noise, and holds its rates on the channels. The general reaction it builds on runs as
# rate equations, jumps, or Langevin equations, on elements, fields, and groups.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, dt, *, solver=None):
    """Return the trajectory of a system, with its tuned solver unless one is given, seeded if it takes a seed."""
    prepared = system.prepare() if solver is None else system.set_params(solver=solver).prepare()
    return _configured(prepared, random_state=0).prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(ChemicalLangevinEquationSystem(random_state=0))

low = _run(ChemicalLangevinEquationSystem(x=17.0), until=1.0, dt=0.05)
high = _run(ChemicalLangevinEquationSystem(x=113.0), until=1.0, dt=0.05)
assert abs(low.get_values('reactor.x').mean() - 17.0) < 10.0
assert abs(high.get_values('reactor.x').mean() - 113.0) < 25.0
assert low.get_values('reactor.x').std() > 1.0

late = trajectory.get_values('reactor.x')[trajectory.times > 20]
assert late.min() < 30.0
assert late.max() > 90.0

species = [NonnegativeElement('A', x=200.0), NonnegativeElement('B', x=150.0), NonnegativeElement('C')]
reactants, products = {('A', 'x'): 1, ('B', 'x'): 1}, {('C', 'x'): 1}
binding = System(
    components=[
        *species,
        ReactionInteraction('binding', reactants=reactants, products=products, k=0.001, mode='langevin'),
    ],
)
noisy = _run(binding, 5.0, 0.05, solver=SDESolver(dt=1e-3))
np.testing.assert_allclose(noisy.get_values('A.x') - noisy.get_values('B.x'), 50.0, rtol=1e-9)
deterministic = _run(
    System(
        components=[*species, ReactionInteraction('binding', reactants=reactants, products=products, k=0.001)],
    ),
    5.0,
    0.05,
)
assert np.max(np.abs(noisy.get_values('A.x') - deterministic.get_values('A.x'))) > 0.5

unknown = System(
    components=[
        NonnegativeElement('A', x=10.0),
        NonnegativeElement('B', x=10.0),
        NonnegativeElement('C'),
        ReactionInteraction('binding', reactants=reactants, products=products, mode='stochastic'),
    ],
)
with expect_error(ValidationError, 'binding'):
    PassCompiler().prepare(unknown).apply()

params = ChemicalLangevinEquationSystem(c1=2e-6, B=1e5).prepare().system_.get_params()
assert (params['autocatalysis__k'], params['production__B'], params['conversion__k']) == (2e-6, 1e5, 3.5)
assert 'reactor__c4' not in params

UNITS = 20_000
SEEDS = range(4)


class ConcentrationElement(Element):
    """Concentrations `x` and `y` of two species, one per member or site."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        y: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
        space: LatticeSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.n_members = n_members
        self.x = x
        self.y = y


def _epidemic(mode):
    """Return the reactions `S + I -> 2 I` and `I -> R` of 20,000 units in a mode."""
    return System(
        components=[
            NonnegativeElement('S', x=UNITS - UNITS // 50),
            NonnegativeElement('I', x=UNITS // 50),
            NonnegativeElement('R'),
            ReactionInteraction(
                'infection',
                reactants={('S', 'x'): 1, ('I', 'x'): 1},
                products={('I', 'x'): 2},
                k=0.25 / UNITS,
                mode=mode,
            ),
            ReactionInteraction('recovery', reactants={('I', 'x'): 1}, products={('R', 'x'): 1}, k=0.1, mode=mode),
        ],
    )


def _states(mode, random_state=None):
    """Return the amounts of `S`, `I`, and `R` over 40 time units, one row per time."""
    trajectory = _epidemic(mode).set_params(random_state=random_state).prepare().simulate(horizon=np.arange(41.0))
    return np.column_stack([trajectory.get_values(f'{name}.x') for name in ('S', 'I', 'R')])


def test_reaction_jump_means_agree_with_the_rate_solution() -> None:
    """Test that the means of the jumps stay within 4 percent of the rate solution, and both keep the units."""
    rate = _states('rate')
    jumps = [_states('jump', seed) for seed in SEEDS]
    np.testing.assert_allclose(rate.sum(axis=1), UNITS)
    for states in jumps:
        assert np.all(states.sum(axis=1) == UNITS)
        assert np.all(states == np.round(states))
    assert np.all(np.abs(np.mean(jumps, axis=0) - rate) <= 0.04 * rate.max(axis=0))


def test_reaction_langevin_conserves_the_units() -> None:
    """Test that the chemical Langevin noise of a reaction drives its states with one process, keeping the total."""
    states = _states('langevin', 0)
    np.testing.assert_allclose(states.sum(axis=1), UNITS)
    assert np.abs(states - _states('rate')).max() > 0


def test_reaction_runs_into_the_laws_of_its_mode() -> None:
    """Test that a reaction runs into rate laws, one jump law, or rate and noise laws, by its mode."""
    for mode, kinds in [('rate', ['rate'] * 2), ('jump', ['jumps']), ('langevin', ['rate'] * 2 + ['noise'] * 2)]:
        a, b, k = var('a b k')
        namespace = SimpleNamespace(
            reactants=(SimpleNamespace(x=a),),
            products=(SimpleNamespace(x=b),),
            modifiers=(),
            k=k,
        )
        reaction = ReactionInteraction('conversion', reactants={('A', 'x'): 1}, products={('B', 'x'): 1}, mode=mode)
        laws = reaction._prepare_in(namespace).laws_
        assert [next(key for key in FIELDS if law.get_params()[key] is not None) for law in laws] == kinds


def test_reaction_default_propensity_is_the_product_of_the_reactants() -> None:
    """Test that the default propensity of `2 A -> B` at the rate constant `k` is `k A^2`."""
    a, b, k = var('a b k')
    namespace = SimpleNamespace(reactants=(SimpleNamespace(x=a),), products=(SimpleNamespace(x=b),), modifiers=(), k=k)
    reaction = ReactionInteraction('dimerization', reactants={('A', 'x'): 2}, products={('B', 'x'): 1})
    laws = reaction._prepare_in(namespace).laws_
    assert [(law.get_params()['target'], law.get_params()['rate']) for law in laws] == [
        (a, -2 * k * a**2),
        (b, k * a**2),
    ]


def test_reaction_reads_modifiers_without_changing_them() -> None:
    """Test that a modifier enters the product propensity, and the reaction does not change it."""
    system = System(
        components=[
            NonnegativeElement('E', x=1.0),
            NonnegativeElement('S', x=1.0),
            NonnegativeElement('P'),
            ReactionInteraction(
                'catalysis',
                reactants={('S', 'x'): 1},
                products={('P', 'x'): 1},
                modifiers={('E', 'x'): 1},
                k=1.0,
            ),
        ],
    )
    trajectory = system.prepare().simulate(horizon=_horizon(2, 0.5))
    assert trajectory.get_values('E.x').tolist() == [1.0] * 5
    np.testing.assert_allclose(trajectory.get_values('S.x'), np.exp(-np.asarray(trajectory.times)), rtol=1e-4)


def test_reaction_moves_states_of_one_element_with_real_coefficients() -> None:
    """Test that `2 x -> 1.5 y` on two states of one element moves the units by its real stoichiometry."""
    system = System(
        components=[
            ConcentrationElement('cell', x=1.0),
            ReactionInteraction('dimerization', reactants={('cell', 'x'): 2}, products={('cell', 'y'): 1.5}, k=0.5),
        ],
    )
    trajectory = system.prepare().simulate(horizon=_horizon(4, 0.5))
    x, y = trajectory.get_values('cell.x'), trajectory.get_values('cell.y')
    times = np.asarray(trajectory.times)
    np.testing.assert_allclose(x, 1 / (1 + times), rtol=1e-4)
    np.testing.assert_allclose(y, 0.75 * (1 - x), rtol=1e-4)


def test_reaction_sources_and_sinks_reach_their_balance() -> None:
    """Test that a source without reactants and a sink without products balance at `k_source / k_sink`."""
    system = System(
        components=[
            ConcentrationElement('X'),
            ReactionInteraction('synthesis', products={('X', 'x'): 1}, k=2.0),
            ReactionInteraction('degradation', reactants={('X', 'x'): 1}, k=0.5),
        ],
    )
    trajectory = system.prepare().simulate(horizon=np.arange(41.0))
    assert np.allclose(trajectory.get_values('X.x')[-1], 4.0, rtol=1e-4, atol=0)


def test_reaction_takes_a_propensity_function() -> None:
    """Test that a reaction takes its propensity from a function of its namespace instead of the product propensity."""
    system = System(
        components=[
            NonnegativeElement('A', x=8.0),
            NonnegativeElement('B'),
            ReactionInteraction(
                'saturation',
                reactants={('A', 'x'): 1},
                products={('B', 'x'): 1},
                k=1.0,
                propensity=lambda s: s.get_value('k') * s.get_value('A.x') / (1 + s.get_value('A.x')),
            ),
        ],
    )
    trajectory = system.prepare().simulate(horizon=_horizon(0.001, 0.001))
    rate = (trajectory.get_values('B.x')[-1] - trajectory.get_values('B.x')[0]) / 0.001
    assert np.allclose(rate, 8 / 9, rtol=1e-3, atol=0)


def test_reaction_rejects_invalid_arguments() -> None:
    """Test that a reaction rejects an unknown mode, no species, and entries or coefficients it cannot take."""
    for arguments, message in [
        ({'reactants': {('A', 'x'): 1}, 'mode': 'ode'}, 'has the mode'),
        ({}, 'neither reactants nor products'),
        ({'reactants': ['A']}, 'Map pairs of a path and a state name'),
        ({'reactants': {('A', 'not a name'): 1}}, 'Map pairs of a path and a state name'),
        ({'reactants': {('A', 'x'): -1}}, 'positive numbers or functions'),
        ({'reactants': {('A', 'x'): 1}, 'schedule': 'parallel'}, 'Unknown schedule'),
        ({'reactants': {('A', 'x'): 1}, 'schedule': 'synchronous'}, 'but no target'),
        ({'target': 'cells', 'reactants': {'x': 1}, 'schedule': 'synchronous', 'mode': 'langevin'}, 'Use rate or jump'),
        ({'target': 'cells', 'reactants': {('A', 'x'): 1}, 'schedule': 'synchronous'}, 'state names alone'),
        ({'reactants': {'x': 1}}, 'state names of the target'),
    ]:
        with expect_error(ValidationError, message):
            ReactionInteraction('reaction', **arguments).prepare()


class ConversionInteraction(ReactionInteraction):
    """Conversion `A -> B` at the rate `c A` between the states `x` of its roles.

    The roles are `source` and `sink`, and the states are those of their elements.
    """

    def __init__(
        self,
        label: str,
        *,
        source: Role,
        sink: Role,
        c: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.source = source
        self.sink = sink
        self.c = c

    def _get_reactants(self):
        """Return the state `x` of the source."""
        return {(self.source, 'x'): 1}

    def _get_products(self):
        """Return the state `x` of the sink."""
        return {(self.sink, 'x'): 1}

    def _get_rate(self, namespace):
        """Return the product propensity at the rate constant `c`."""
        return self._get_product_propensity(namespace, namespace.get_value('c'))


class SiteReactionInteraction(ReactionInteraction):
    """Reaction that binds its field as `sites`."""

    def __init__(
        self,
        label: str,
        *,
        sites: Role,
        reactants: dict | None = None,
        products: dict | None = None,
        k: float = 1.0,
        mode: str = 'rate',
    ) -> None:
        super().__init__(label, target=sites, reactants=reactants, products=products, k=k, mode=mode)
        self.sites = sites

    def _get_role(self, role: str) -> str:
        """Return `sites` for the target."""
        return 'sites' if role == 'target' else role


def test_reaction_runs_at_every_site_of_a_field() -> None:
    """Test that a reaction on state names of a field target reacts at every site with the states of the site."""
    values = {'x': np.array([1.0, 2.0, 4.0])}
    cells = ConcentrationElement('cells', x=values['x'], space=LatticeSpace((3,)))
    dimerization = ReactionInteraction('dimerization', target='cells', reactants={'x': 2}, products={'y': 1.5}, k=0.5)
    system = System(components=[cells, dimerization])
    trajectory = system.prepare().simulate(horizon=_horizon(4, 0.5))
    x, y = trajectory.get_lattice('cells.x')[-1], trajectory.get_lattice('cells.y')[-1]
    np.testing.assert_allclose(x, values['x'] / (1 + values['x'] * 4), rtol=1e-4)
    np.testing.assert_allclose(y, 0.75 * (values['x'] - x), rtol=1e-4)


def test_reaction_jumps_in_every_member_of_a_group() -> None:
    """Test that jumps on a group target move whole units in every member on its own and keep each member's total."""
    values = {'x': np.array([50.0, 100.0])}
    group = ConcentrationElement('cells', x=values['x'], n_members=2)
    conversion = ReactionInteraction('conversion', target='cells', reactants={'x': 1}, products={'y': 1}, mode='jump')
    system = System(components=[group, conversion], random_state=0)
    states = system.prepare().simulate(horizon=_horizon(1, 0.5)).states
    totals = states[:, :2] + states[:, 2:]
    assert np.all(totals == values['x'])
    assert np.all(states == np.round(states))
    assert np.all(states[-1, :2] < values['x'])


def test_reaction_subclass_reads_species_under_its_own_roles() -> None:
    """Test that a subclass binding its species under roles of its own names follows its product propensity."""
    system = System(
        components=[
            NonnegativeElement('A', x=8.0),
            NonnegativeElement('B'),
            ConversionInteraction('conversion', source='A', sink='B', c=0.5),
        ],
    )
    trajectory = system.prepare().simulate(horizon=_horizon(2, 0.5))
    times = np.asarray(trajectory.times)
    np.testing.assert_allclose(trajectory.get_values('A.x'), 8 * np.exp(-0.5 * times), rtol=1e-4)
    np.testing.assert_allclose(trajectory.get_values('A.x') + trajectory.get_values('B.x'), 8.0)


class ScaledElement(Element):
    """Concentrations `x` and `y` with the time scales `epsilon` and `delta` that divide their changes."""

    def __init__(
        self,
        label: str,
        *,
        x: float = 1.0,
        y: float = 0.0,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 0.5,
        delta: Annotated[float, RealSet.open(0, oo)] = 0.25,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y
        self.epsilon = epsilon
        self.delta = delta


def test_reaction_scales_changes_by_parametric_coefficients() -> None:
    """Test that coefficients that are functions of constants scale the change of every state by their values."""
    for epsilon, delta in [(0.5, 0.25), (0.25, 1.0)]:
        conversion = ReactionInteraction(
            'conversion',
            target='box',
            reactants={'x': lambda s: 1 / s.get_value('box.epsilon')},
            products={'y': lambda s: 1 / s.get_value('box.delta')},
            propensity=lambda s: s.get_value('box.x'),
        )
        system = System(components=[ScaledElement('box', epsilon=epsilon, delta=delta), conversion])
        trajectory = system.prepare().simulate(horizon=_horizon(1, 0.01))
        x = np.exp(-np.asarray(trajectory.times) / epsilon)
        np.testing.assert_allclose(trajectory.get_values('box.x'), x, rtol=1e-4)
        np.testing.assert_allclose(trajectory.get_values('box.y'), epsilon / delta * (1 - x), rtol=1e-4, atol=1e-8)


def test_reaction_reads_its_params_in_coefficients_and_propensity() -> None:
    """Test that the coefficients and the propensity read the entries of `constants`, which the system sets by name."""
    conversion = ReactionInteraction(
        'conversion',
        target='box',
        reactants={'x': lambda s: 1 / s.get_value('epsilon')},
        products={'y': 1},
        propensity=lambda s: s.get_value('c') * s.get_value('box.x'),
        constants={'epsilon': 0.5, 'c': 1.0},
    )
    system = System(components=[ConcentrationElement('box', x=1.0, y=0.0), conversion])
    system.set_params(conversion__c=2.0)
    trajectory = system.prepare().simulate(horizon=_horizon(1, 0.01))
    x = np.exp(-4 * np.asarray(trajectory.times))
    np.testing.assert_allclose(trajectory.get_values('box.x'), x, rtol=1e-4)
    np.testing.assert_allclose(trajectory.get_values('box.y'), 0.5 * (1 - x), rtol=1e-4, atol=1e-8)


def test_reaction_schedule_reads_its_params_through_the_system() -> None:
    """Test that a propensity of an agent reads an entry of `constants` with `system.get_constant`."""
    cells = NonnegativeElement('cells', x=np.full(3, 3.0), n_members=3)
    decay = ReactionInteraction(
        'decay',
        target='cells',
        reactants={'x': 1},
        propensity=lambda agent, system: system.get_constant('c') * agent.x,
        constants={'c': 0.1},
        schedule='synchronous',
    )
    trajectory = System(components=[cells, decay]).prepare().simulate(horizon=3)
    np.testing.assert_allclose(trajectory.get_agents('cells', 3).values['x'], 3 * 0.9**3)


def _agent_decay(mode, size=2000):
    """Return cells of three units each that decay on their own by a rule of a schedule."""
    cells = NonnegativeElement('cells', x=np.full(size, 3.0), n_members=size)
    decay = ReactionInteraction('decay', target='cells', reactants={'x': 1}, k=0.1, schedule='synchronous', mode=mode)
    return System(components=[cells, decay])


def test_reaction_schedule_steps_every_member_by_its_rate() -> None:
    """Test that a rule of a schedule in the mode `rate` adds the changes times the propensity of every member."""
    trajectory = _agent_decay('rate', size=3).prepare().simulate(horizon=3)
    np.testing.assert_allclose(trajectory.get_agents('cells', 3).values['x'], 3 * 0.9**3)


def test_reaction_schedule_jumps_whole_units_at_the_step_probability() -> None:
    """Test that a rule of a schedule in the mode `jump` moves one unit with the probability `1 - exp(-propensity)`."""
    trajectory = _agent_decay('jump').set_params(random_state=0).prepare().simulate(horizon=1)
    counts = trajectory.get_agents('cells', 1).values['x']
    assert set(counts.tolist()) <= {2.0, 3.0}
    assert np.allclose(np.mean(counts == 2.0), 1 - np.exp(-0.3), rtol=0, atol=0.03)


def test_reaction_agent_schedules_react_in_every_member_once() -> None:
    """Test that every agent schedule reacts once in every member per step, by its rate or at the step probability."""
    for schedule in ['sequential', 'random-sequential', 'member']:
        rate = _agent_decay('rate', size=3)
        rate.components[1].set_params(schedule=schedule)
        trajectory = rate.prepare().simulate(horizon=3)
        np.testing.assert_allclose(trajectory.get_agents('cells', 3).values['x'], 3 * 0.9**3)
        jump = _agent_decay('jump')
        jump.components[1].set_params(schedule=schedule)
        counts = jump.set_params(random_state=0).prepare().simulate(horizon=1).get_agents('cells', 1).values['x']
        assert np.allclose(np.mean(counts == 2.0), 1 - np.exp(-0.3), rtol=0, atol=0.03)


def test_get_laws_reads_a_renamed_target() -> None:
    """Test that a reaction that binds its field as `sites` gives the trajectory of the plain reaction."""
    for mode in ['rate', 'jump']:
        values = {'x': np.array([10.0, 20.0, 40.0])}
        cells = ConcentrationElement('cells', x=values['x'], space=LatticeSpace((3,)))
        arguments = {'reactants': {'x': 2}, 'products': {'y': 1}, 'k': 0.05, 'mode': mode}
        states = []
        for dimerization in (
            ReactionInteraction('dimerization', target='cells', **arguments),
            SiteReactionInteraction('dimerization', sites='cells', **arguments),
        ):
            system = System(components=[cells, dimerization], random_state=0)
            states.append(system.prepare().simulate(horizon=_horizon(2, 0.5)).states)
        np.testing.assert_allclose(states[1], states[0])
        assert not np.allclose(states[0][-1], states[0][0])


test_reaction_jump_means_agree_with_the_rate_solution()
test_reaction_langevin_conserves_the_units()
test_reaction_runs_into_the_laws_of_its_mode()
test_reaction_default_propensity_is_the_product_of_the_reactants()
test_reaction_reads_modifiers_without_changing_them()
test_reaction_moves_states_of_one_element_with_real_coefficients()
test_reaction_sources_and_sinks_reach_their_balance()
test_reaction_takes_a_propensity_function()
test_reaction_rejects_invalid_arguments()
test_reaction_runs_at_every_site_of_a_field()
test_reaction_jumps_in_every_member_of_a_group()
test_reaction_subclass_reads_species_under_its_own_roles()
test_reaction_scales_changes_by_parametric_coefficients()
test_reaction_reads_its_params_in_coefficients_and_propensity()
test_reaction_schedule_reads_its_params_through_the_system()
test_reaction_schedule_steps_every_member_by_its_rate()
test_reaction_schedule_jumps_whole_units_at_the_step_probability()
test_reaction_agent_schedules_react_in_every_member_once()
test_get_laws_reads_a_renamed_target()
