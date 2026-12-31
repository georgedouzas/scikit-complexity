"""Test the general compiler: its settings, its report on a system, and the problem it runs to."""

import re
import time
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated

import networkx as nx
import numpy as np
import pytest
from sage.all__sagemath_symbolics import NN, RR, SR, Expression, cos, identity_matrix, oo, sin, sqrt, vector
from sage.modules.free_module_element import FreeModuleElement
from sage.sets.real_set import RealSet

from skcomplex import LawTags, SolverTags, Tags
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import (
    codifferential,
    convolve,
    coordinate,
    cumulative_integral,
    displacement,
    exterior_derivative,
    hodge_star,
    integral,
    integral_transform,
    integration_variable,
    inverse_helmholtz,
    laplacian,
    mod,
    neighbors,
    reduction,
    tensor_divergence,
    where,
)
from skcomplex.components.spaces import (
    BaseSpace,
    CellComplexSpace,
    CellSpace,
    ContinuousSpace,
    LatticeSpace,
    Neighborhood,
    NetworkSpace,
    PhaseSpace,
)
from skcomplex.engine._utils import domain_of, symbol
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.compile import BaseCompiler, BasePass, Issue
from skcomplex.engine.compile._base import _ValidationReport
from skcomplex.engine.compile._flatten import FlattenPass
from skcomplex.engine.compile._operator_compiler import OperatorCompiler
from skcomplex.engine.compile._pass_compiler import PassCompiler
from skcomplex.engine.problems import BaseProblem, CompiledElement, Entry, Layout, Problem
from skcomplex.engine.solvers import (
    BaseSolver,
    GillespieSolver,
    LammpsSolver,
    MetropolisSolver,
    OptimalControlSolver,
    RungeKuttaSolver,
    SDESolver,
)
from skcomplex.engine.solvers._defaults import DEFAULT_SOLVERS
from skcomplex.enums import FormKind, NoiseKind
from skcomplex.errors import (
    IncompatibleLawsError,
    LabelError,
    PipelineError,
    RoleElementError,
    RoleError,
    SpaceError,
    SpaceTooLargeError,
    TagError,
    UnregisteredLawError,
    ValidationError,
)
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Observable, Tensor, WienerProcess

from ...conftest import (
    BodyElement,
    CallableGrowthInteraction,
    HoldingElement,
    NodeElement,
    _correlated,
    _lotka_volterra,
    _summed,
    _weighted,
)
from .conftest import pair_system

CUTOFF = 2.5
RECEIVED: dict[str, object] = {}
QUBIT_SPACE = SimpleNamespace(dimension=2, operators=None, basis=None, display=None, _get_compiler=OperatorCompiler)
ALGAE_PRODUCTIONS = {'A': 'AB', 'B': 'A'}


class AmountElement(Element):
    """Element that holds one nonnegative scalar `x`, an amount, or one per member of a group."""

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[object, RealSet.closed_open(0, oo)] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label)
        self.n_members = n_members
        self.x = x


def _rule(label: str, make) -> Interaction:
    """Return an interaction whose laws `make` returns from the system view."""
    return Interaction(label, laws=make)


def _exponential_growth(label: str, target: str, r: float = 1.0) -> Interaction:
    """Return the growth of the amount `x` of a target at the per-capita rate `r`."""
    return Interaction(
        label,
        constants={'r': r},
        laws=lambda s: [
            DynamicLaw(target=s.get_value(f'{target}.x'), rate=s.get_value('r') * s.get_value(f'{target}.x')),
        ],
    )


def _logistic_growth(label: str, target: str, r: float = 1.0, K: float = 100.0) -> Interaction:
    """Return the logistic growth of the amount `x` of a target towards the carrying capacity `K`."""
    return Interaction(
        label,
        constants={'r': r, 'K': K},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value(f'{target}.x'),
                rate=s.get_value('r')
                * s.get_value(f'{target}.x')
                * (1 - s.get_value(f'{target}.x') / s.get_value('K')),
            ),
        ],
    )


def _predation(label: str, predator: str, prey: str, a: float = 0.1, b: float = 0.01) -> Interaction:
    """Return the loss of prey and the gain of predators from their encounters."""

    def laws(s: SimpleNamespace) -> list[BaseTerm]:
        """Return the rates of the prey and the predators."""
        encounters = s.get_value(f'{predator}.x') * s.get_value(f'{prey}.x')
        return [
            DynamicLaw(target=s.get_value(f'{prey}.x'), rate=-s.get_value('a') * encounters),
            DynamicLaw(target=s.get_value(f'{predator}.x'), rate=s.get_value('b') * encounters),
        ]

    return Interaction(label, constants={'a': a, 'b': b}, laws=laws)


def _infection(label: str, susceptible: str, infected: str, beta: float = 0.0003) -> Interaction:
    """Return the infection `S + I -> 2 I` as a jump."""

    def laws(s: SimpleNamespace) -> list[BaseTerm]:
        """Return the jump of the infection."""
        return [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': SR(s.get_value('beta'))
                        * s.get_value(f'{susceptible}.x')
                        * s.get_value(f'{infected}.x'),
                        'change': {s.get_value(f'{susceptible}.x'): -1, s.get_value(f'{infected}.x'): 1},
                    },
                },
            ),
        ]

    return Interaction(
        label,
        constants={'beta': beta},
        laws=laws,
    )


def _recovery(label: str, infected: str, recovered: str, gamma: float = 0.1) -> Interaction:
    """Return the recovery `I -> R` as a jump."""

    def laws(s: SimpleNamespace) -> list[BaseTerm]:
        """Return the jump of the recovery."""
        return [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': SR(s.get_value('gamma')) * s.get_value(f'{infected}.x'),
                        'change': {s.get_value(f'{infected}.x'): -1, s.get_value(f'{recovered}.x'): 1},
                    },
                },
            ),
        ]

    return Interaction(
        label,
        constants={'gamma': gamma},
        laws=laws,
    )


def _geometric_brownian_motion(label: str, target: str, mu: float = 0.05, sigma: float = 0.2) -> Interaction:
    """Return the drift and the noise of the price of an asset, both proportional to the price."""

    def laws(s: SimpleNamespace) -> list[BaseTerm]:
        """Return the drift and the noise of the price."""
        price = s.get_value(f'{target}.price')
        return [
            DynamicLaw(target=price, rate=s.get_value('mu') * price),
            DynamicLaw(target=price, noise=s.get_value('sigma') * price),
        ]

    return Interaction(label, constants={'mu': mu, 'sigma': sigma}, laws=laws)


def _cobweb(label: str, target: str, a: float = 10.0, b: float = 0.5) -> Interaction:
    """Return the cobweb update of the price of a market, `price' = a - b price`."""
    return Interaction(
        label,
        constants={'a': a, 'b': b},
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value(f'{target}.price'),
                update=s.get_value('a') - s.get_value('b') * s.get_value(f'{target}.price'),
            ),
        ],
    )


def _inertia(label: str, mass: float = 1.0) -> Interaction:
    """Return the interaction that holds the mass of a body, which forces divide by."""
    return Interaction(label, constants={'mass': mass}, laws=lambda s: [])


def _constant_force(label: str, target: str, F: float = 0.0) -> Interaction:
    """Return the constant force `F` on a body, divided by the mass of the interaction `inertia`."""

    def laws(s: SimpleNamespace) -> list[BaseTerm]:
        """Return the acceleration of the body."""
        x = s.get_value(f'{target}.x')
        force = vector(SR, [s.get_value('F')] * len(x))
        return [DynamicLaw(target=s.get_value(f'{target}.x', order=2), rate=force / s.get_value('inertia.mass'))]

    return Interaction(label, constants={'F': F}, laws=laws)


def _harmonic_potential(label: str, target: str, k: float = 1.0, center: float = 0.0) -> Interaction:
    """Return the force `-k (x - center)` of a harmonic trap on a body, divided by the mass of `inertia`."""

    def laws(s: SimpleNamespace) -> list[BaseTerm]:
        """Return the acceleration of the body."""
        x = s.get_value(f'{target}.x')
        force = -s.get_value('k') * (x - vector(SR, [s.get_value('center')] * len(x)))
        return [DynamicLaw(target=s.get_value(f'{target}.x', order=2), rate=force / s.get_value('inertia.mass'))]

    return Interaction(label, constants={'k': k, 'center': center}, laws=laws)


class ZeroRangeHopInteraction(Interaction):
    """Hop of a particle along a link of two sites, at a rate that saturates with the occupation of the site."""

    def __init__(self, label: str, *, link: tuple[str, ...], p: float = 1.0, q: float = 0.0, b: float = 4.0) -> None:
        super().__init__(label)
        self.link = link
        self.p = p
        self.q = q
        self.b = b

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the hops along the link in both directions."""
        super()._prepare(context)
        first, second = (context.get_value(f'{label}.n') for label in self.link)
        b = context.get_value('b')
        self.laws_ = [
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('p') * self._get_departure_rate(first, b),
                        'change': {first: -1, second: 1},
                    },
                },
            ),
            DynamicLaw(
                jumps={
                    'jump': {
                        'frequency': context.get_value('q') * self._get_departure_rate(second, b),
                        'change': {second: -1, first: 1},
                    },
                },
            ),
        ]

    @staticmethod
    def _get_departure_rate(n: Expression, b: Expression) -> Expression:
        """Return the rate `1 + b / n` at which a particle leaves an occupied site, and 0 at an empty one."""
        return where(n > 0, 1 + b / where(n > 0, n, 1), 0)


class SimplexSpace(PhaseSpace):
    """Phase space over frequencies that sum to at most one, whose partial cells take no local operator."""

    def _supports_operator(self, name: str) -> bool:
        """Check whether a field on the simplex takes an operator, which no finite-difference operator is."""
        return name not in {'laplacian', 'partial', 'upwind', 'inverse_helmholtz'}


def _free_group_ball(rank: int, ball: int) -> nx.Graph:
    """Return the Cayley graph of a free group within a ball, a tree whose sites are its reduced words."""
    letters = [letter for name in 'abcdefgh'[:rank] for letter in (name, name.upper())]
    graph = nx.Graph()
    graph.add_node('')
    frontier = ['']
    for _ in range(ball):
        frontier = [word + letter for word in frontier for letter in letters if word[-1:] != letter.swapcase()]
        graph.add_edges_from((word[:-1], word) for word in frontier)
    return nx.convert_node_labels_to_integers(graph)


class FreeGroupBallSpace(BaseSpace):
    """Ball of the Cayley graph of a free group, which raises when it holds more sites than its limit."""

    def __init__(self, rank: int, *, ball: int, max_sites: int = 100_000, label: str = 'space') -> None:
        super().__init__(label)
        self.rank = rank
        self.ball = ball
        self.max_sites = max_sites

    def _prepare(self, context: None = None) -> None:
        """Count the sites of the ball and raise when they are more than the limit."""
        super()._prepare(context)
        size = 1 + 2 * self.rank * sum((2 * self.rank - 1) ** length for length in range(self.ball))
        if size > self.max_sites:
            error_msg = f'The ball of radius {self.ball} has {size} sites, more than {self.max_sites} sites.'
            raise SpaceTooLargeError(error_msg)
        self.size_ = size


class WordElement(Element):
    """Word that the productions `productions` rewrite once per generation, compiled by `WordCompiler`."""

    def __init__(self, label: str, *, axiom: str = 'A', productions: dict[str, str] | None = None) -> None:
        super().__init__(label)
        self.axiom = axiom
        self.productions = productions

    def _get_compiler(self) -> BaseCompiler:
        """Return the compiler of words."""
        return WordCompiler()


class WordSolver(BaseSolver[BaseProblem]):
    """Solver that rewrites every word of a problem once per generation."""

    def _get_tags(self) -> Tags:
        """Return the tags of a solver of rewriting systems that steps in discrete time."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'rewriting system',
                time=frozenset({'discrete'}),
                law_forms=frozenset({'rewriting'}),
                orders=frozenset({'integer'}),
                stepwise=True,
            ),
        )

    def _prepare(self, context: BaseProblem | None) -> None:
        """Set the words at generation 0."""
        super()._prepare(context)
        self.words_ = {item.path: item.element.axiom for item in self.problem_.elements}

    def _advance(self, t: float, x: np.ndarray, p: np.ndarray, until: float) -> np.ndarray:
        """Rewrite every word once per generation from `t` to `until`, and return the counts of its letters."""
        del x, p
        counts = []
        for item in self.problem_.elements:
            productions = item.element.productions or {}
            word = self.words_[item.path]
            for _ in range(round(until - t)):
                word = ''.join(productions.get(letter, letter) for letter in word)
            self.words_[item.path] = word
            counts += [word.count('A'), word.count('B'), len(word)]
        return np.asarray(counts, dtype=float)


class WordCompiler(BaseCompiler):
    """Compiler of a system of words into a problem of the rewriting form, whose states count their letters."""

    def _get_issues(self, system: object) -> list[Issue]:
        """Return no issues."""
        del system
        return []

    def _compile(self, initial_state: dict[str, object]) -> BaseProblem:
        """Compile every word to the counts of its letters `A` and `B` and its size."""
        del initial_state
        system = self.system_
        names = [f'{element.label}.{name}' for element in system.elements for name in ('A', 'B', 'size')]
        initial = [
            count for element in system.elements for count in (*map(element.axiom.count, 'AB'), len(element.axiom))
        ]
        elements = tuple(
            CompiledElement(
                path=element.label,
                element=element,
                states={name: f'{element.label}.{name}' for name in ('A', 'B', 'size')},
                constants={},
                visual=('scalars', {}),
            )
            for element in system.elements
        )
        return BaseProblem(
            form=FormKind.REWRITING,
            states=Layout(tuple(Entry(name, index, (), NN) for index, name in enumerate(names))),
            constants=Layout(()),
            initial_state=np.asarray(initial, dtype=float),
            initial_constants=np.zeros(0),
            time=SR.symbol('t'),
            elements=elements,
            system=system,
        )

    def _get_solver(self, problem: BaseProblem) -> WordSolver:
        """Return the solver of words."""
        del problem
        return WordSolver()


def _growth():
    """Return a system of one growing population."""
    return System(
        components=[AmountElement('rabbits', x=10), _exponential_growth('growth', 'rabbits', r=0.5)],
    )


def _pass(name, reads, writes, log=None):
    """Return a pass that records its name when it runs."""

    def _get_reads(self):
        """Return the fields the pass reads."""
        return reads

    def _get_writes(self):
        """Return the fields the pass writes."""
        return writes

    def _apply(self, inputs=None):
        """Record the run."""
        if log is not None:
            log.append(name)

    namespace = {'_get_reads': _get_reads, '_get_writes': _get_writes, '_apply': _apply, '__doc__': name}
    return type(name, (BasePass,), namespace)()


def _names(passes):
    """Return the class names of passes."""
    return [type(item).__name__ for item in passes]


class StockElement(Element):
    """Element with one nonnegative value."""

    def __init__(
        self,
        label: str,
        *,
        n: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.n = n


class CounterElement(Element):
    """Element whose count `k` the interaction `_tick` raises by one every step."""

    def __init__(self, label: str, *, k: float = 0.0) -> None:
        super().__init__(label)
        self.k = k


def _tick(label: str, target: str) -> Interaction:
    """Return the update that raises the count of its target by one every step."""
    return _rule(
        label,
        lambda s: [DynamicLaw(target=s.get_value(f'{target}.k'), update=s.get_value(f'{target}.k') + 1)],
    )


class GrowthInteraction(Interaction):
    """Exponential growth of the value `n` of its target."""

    def __init__(self, label: str, *, target: str, r: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of growth."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.n'),
                rate=context.get_value('r') * context.get_value(f'{self.target}.n'),
            ),
        ]


def _codes(report):
    """Return the codes of the issues of a report."""
    return [issue.code for issue in report.issues]


@dataclass(frozen=True)
class DecayLaw(BaseTerm):
    """A law of a class the engine has no form for, which is no rate law."""

    target: object
    value: object

    def _get_targets(self):
        """Return the state the law changes."""
        return (self.target,)

    @classmethod
    def _get_tags(cls):
        """Return the tags of an update of a form no solver runs."""
        return Tags('law', law_tags=LawTags('update', 'decay'))


class PlantElement(Element):
    """Element steered by a control input `u` bounded to `[0, 1]`."""

    def __init__(
        self,
        label: str,
        *,
        x: float = 1.0,
        u: Annotated[float, RealSet.closed(0, 1)] = 0.5,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.u = u


def _plant(*, noisy: bool = False) -> Interaction:
    """Return the rate `u - x` of the plant whose control `u` minimises `x^2`, with noise if `noisy`."""

    def laws(s):
        """Return the rate, the cost, and the noise of the plant."""
        plant = s.get_value('plant')
        noise = [DynamicLaw(target=plant.x, noise=0.1)] if noisy else []
        return [
            DynamicLaw(target=plant.x, rate=plant.u - plant.x),
            StaticLaw(objective=integral(plant.x**2), over=[plant.u]),
            *noise,
        ]

    return _rule('steer', laws)


class MisuseInteraction(Interaction):
    """Rate law that uses the handle of a Wiener process as a value."""

    def __init__(self, label: str, *, target: str, noise: WienerProcess) -> None:
        super().__init__(label)
        self.target = target
        self.noise = noise

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.target}.n'), rate=context.get_value('noise').dW)]


class CoupledInteraction(Interaction):
    """Stratonovich noise on a value, through a Wiener process another component also draws."""

    def __init__(self, label: str, *, target: str, other: str, noise: WienerProcess) -> None:
        super().__init__(label)
        self.target = target
        self.other = other
        self.noise = noise

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of the target, whose amplitude reads the other value."""
        super()._prepare(context)
        s = context
        self.laws_ = [
            DynamicLaw(
                target=s.get_value(f'{self.target}.n'),
                noise=s.get_value(f'{self.other}.n'),
                noise_params={'convention': 'stratonovich', 'process': s.get_value('noise').dW},
            ),
        ]


class SingleInteraction(Interaction):
    """Itô noise on one element from a Wiener process."""

    def __init__(self, label: str, *, target: str, noise: WienerProcess) -> None:
        super().__init__(label)
        self.target = target
        self.noise = noise

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.n'),
                noise=1.0,
                noise_params={'process': context.get_value('noise').dW},
            ),
        ]


def _spread(layer: str | None = None) -> Interaction:
    """Return the spread of the value of a node to its neighbours along the edges of a layer."""
    return Interaction(
        'spread',
        space=CellSpace(kind='edges', params=None if layer is None else {'layer': layer}),
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('nodes.x', at='target'),
                rate=s.get_value('nodes.x', at='source') - s.get_value('nodes.x', at='target'),
            ),
        ],
    )


def _consensus() -> Interaction:
    """Return the pull of the members of every hyperedge towards their mean."""
    return Interaction(
        'consensus',
        space=CellSpace(kind='hyperedges'),
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('nodes.x', at='member'),
                rate=reduction(
                    s.get_value('nodes.x', at='members'),
                    kind='mean',
                    over=s.get_value('nodes', at='members'),
                )
                - s.get_value('nodes.x', at='member'),
            ),
        ],
    )


def _bindings(interaction, space):
    """Return the binding issues of a group of four nodes on a space, coupled by an interaction."""
    nodes = NodeElement('nodes', x=np.zeros(4), n_members=4, space=space)
    system = System(components=[nodes, interaction], space=space)
    report = PassCompiler().prepare(system).report_
    issues = report.issues
    return [issue for issue in issues if issue.code == 'binding']


def _reading(label: str = 'read') -> Interaction:
    """Return a rate that reads the value `n` of its target."""
    return _rule(label, lambda s: [DynamicLaw(target=s.get_value('tank.n'), rate=-s.get_value('tank.n'))])


class TankElement(Element):
    """Element whose only value is `level`."""

    def __init__(self, label: str, level: float = 1.0) -> None:
        super().__init__(label)
        self.level = level


def _role_issues(system: System) -> list[Issue]:
    """Return the `role-element` issues of a system."""
    return [issue for issue in PassCompiler().prepare(system).report_.issues if issue.code == 'role-element']


def test_compiler_prepares_its_report_and_runs_to_the_problem():
    """Test that `prepare` sets the report of a system and `apply` sets its problem."""
    compiler = PassCompiler().prepare(_growth())
    assert isinstance(compiler.report_, _ValidationReport)
    assert compiler.report_.ok
    problem = compiler.apply({'rabbits.x': 20}).problem_
    assert isinstance(problem, Problem)
    assert problem.initial_state.tolist() == [20.0]


def _traders():
    """Return a group of three traders whose rule spends one unit of wealth per step."""
    traders = Element('traders', constants={'wealth': 1.0, 'n_members': 3})
    spend = Interaction(
        'spend',
        laws=lambda s: [DynamicLaw(target=s.get_value('traders'), update=lambda agent, system: None)],
    )
    return System(components=[traders, spend])


def test_compiler_run_sets_the_initial_values_of_an_agent_group():
    """Test that `apply` replaces the initial values of an agent state by its dotted name, per agent or shared."""
    compiler = PassCompiler().prepare(_traders())
    problem = compiler.apply({'traders.wealth': [1.0, 2.0, 3.0]}).problem_
    assert problem.agents[0].values['wealth'] == [1.0, 2.0, 3.0]
    assert compiler.apply({'traders.wealth': 5.0}).problem_.agents[0].values['wealth'] == 5.0


def test_compiler_run_refuses_agent_values_of_the_wrong_length():
    """Test that a value with neither one entry per agent nor one shared value names the state and the group size."""
    with pytest.raises(ValidationError, match=r'traders\.wealth has 2 entries.*3 agents'):
        PassCompiler().prepare(_traders()).apply({'traders.wealth': [1.0, 2.0]})


def test_compiler_run_lists_the_agent_states_for_an_unknown_name():
    """Test that an unknown name raises an error that lists the dotted names of the agent states."""
    with pytest.raises(ValidationError, match=r'traders\.cash.*such as traders\.wealth'):
        PassCompiler().prepare(_traders()).apply({'traders.cash': 1.0})


def test_compiler_run_raises_the_errors_of_its_report():
    """Test that `apply` raises the errors that `prepare` found, after `prepare` reported them."""
    compiler = PassCompiler(solver=GillespieSolver()).prepare(_growth())
    assert [issue.code for issue in compiler.report_.errors] == ['solver-unsupported']
    with pytest.raises(TagError, match='solver-unsupported'):
        compiler.apply()


@pytest.mark.parametrize(
    'settings',
    [{'partition': 'members'}, {'passes': [object()]}, {'backend': 'numpy'}, {'observables': ['x']}],
)
def test_compiler_check_rejects_invalid_settings(settings):
    """Test that `check` rejects a partition, passes, a backend, or observables of the wrong kind."""
    with pytest.raises(ValidationError):
        PassCompiler(**settings).prepare()


def test_compiler_rejects_a_target_that_is_not_a_system():
    """Test that a compiler prepares only on a system."""
    with pytest.raises(ValidationError, match='prepares on a system'):
        PassCompiler().prepare(object())


@pytest.mark.extra('physics-quantum')
def test_general_compiler_names_the_compiler_of_a_operator_system():
    """Test that the general compiler reports an operator system with the compiler it needs, which compiles it."""
    system = System(components=[Element('q', states={'psi': [1.0, 0.0]}, constants={'hilbert': QUBIT_SPACE})])
    assert OperatorCompiler().prepare(system).report_.ok
    compiler = PassCompiler().prepare(system)
    assert not compiler.report_.ok
    with pytest.raises(ValidationError, match='compiles it with OperatorCompiler'):
        compiler.apply()


def test_compiler_reports_an_observable_of_a_missing_system():
    """Test that an observable labelled with a nested system that does not exist is an issue of the report."""
    observable = Observable('village/size', lambda s: s.rabbits.x)
    report = PassCompiler(observables=[observable]).prepare(_growth()).report_
    assert [issue.code for issue in report.errors] == ['observable-path']


class Switch(Element):
    """Switch whose state `lit` is off or on."""

    def __init__(self, label: str, *, lit: Annotated[int, {0, 1}] = 0) -> None:
        super().__init__(label)
        self.lit = lit


def test_rate_of_a_value_of_a_finite_set_is_an_issue_of_its_domain():
    """Test that a rate law on a value allowed only 0 and 1 is rejected, since a rate moves it continuously."""
    turn = Interaction(
        'turn',
        laws=lambda s: [DynamicLaw(target=s.get_value('switch.lit'), rate=1.0)],
    )
    system = System(components=[Switch('switch'), turn])
    with pytest.raises(ValidationError, match=r'changes switch\.lit continuously.*\{0, 1\}.*\[law-domain\]'):
        system.prepare()


def test_census_of_plain_elements_holds_an_observable_a_role_binds():
    """Test that a role bound to an observable of another nested system lets its law make a plain value a state."""
    copy = Interaction(
        'copy',
        laws=lambda s: [DynamicLaw(target=s.get_value('ledger/tally.k'), update=s.get_value('herds/largest.value'))],
    )
    herds = System(
        'herds',
        components=[
            Element('herd', states={'x': [1.0, 2.0, 3.0]}, constants={'n_members': 3}),
            Interaction(
                'growth',
                laws=lambda s: [DynamicLaw(target=s.get_value('herd.x'), rate=0.0)],
            ),
        ],
    )
    ledger = System('ledger', components=[Element('tally', states={'k': 0.0})])
    largest = Observable('herds/largest', group='herd', kind=np.max, variable='x')
    system = System(components=[copy, ledger, herds], observables=[largest]).prepare()
    assert system.simulate(horizon=np.arange(2.0)).get_values('ledger/tally.k')[-1] == pytest.approx(3.0)


def _nonlocal_field(label, law, space):
    """Return a field of the value `u` and the value `k` on a space, and the rate `law` of `u` it changes at.

    The law reads the namespace of the field, and the interaction that sets it is labelled `<label>_rate`.
    """
    field = Element(label, states={'u': 0.0}, constants={'k': -1.0}, space=space)
    rate = _rule(
        f'{label}_rate',
        lambda s: [DynamicLaw(target=s.get_value(f'{label}.u'), rate=law(s.get_value(label)))],
    )
    return field, rate


def _nonlocal_report(*fields):
    """Return the report of a system of nonlocal fields with their rates."""
    elements = [field for field, _ in fields]
    interactions = [rate for _, rate in fields]
    return PassCompiler().prepare(System(components=[*elements, *interactions])).report_


def test_compiler_reports_a_negative_screening():
    """Test that a screening whose square is negative, or that reads a state, is a `screening` issue of the law."""
    for screening in (lambda s: sqrt(s.k), lambda s: s.u):
        field = _nonlocal_field(
            'm',
            lambda s, screening=screening: inverse_helmholtz(s.u, screening(s)),
            LatticeSpace(8),
        )
        report = _nonlocal_report(field)
        assert [(issue.code, issue.path) for issue in report.errors] == [('screening', 'm_rate')]
        assert 'screening' in report.errors[0].message


def test_compiler_reports_a_kernel_that_reads_a_state():
    """Test that a convolution kernel that reads a state is a `kernel-state` issue naming the state."""
    report = _nonlocal_report(_nonlocal_field('m', lambda s: convolve(s.u, s.u * displacement(0)), LatticeSpace(8)))
    assert [(issue.code, issue.path) for issue in report.errors] == [('kernel-state', 'm_rate')]
    assert 'u_m' in report.errors[0].message


def test_compiler_reports_a_two_point_kernel_that_reads_a_state():
    """Test that a two-point kernel that reads a state is a `kernel-state` issue naming the state."""
    space = PhaseSpace(LatticeSpace((1,)), [('z', 8, 0.0, 1.0, False)])
    field = _nonlocal_field('m', lambda s: integral_transform(s.u, s.u * integration_variable('z'), ('z',)), space)
    report = _nonlocal_report(field)
    assert [(issue.code, issue.path) for issue in report.errors] == [('kernel-state', 'm_rate')]
    assert 'u_m' in report.errors[0].message


def test_compiler_reports_a_two_point_integral_without_class_axes():
    """Test that an integral over class axes of a field on a lattice is a `law-space` issue."""
    field = _nonlocal_field('m', lambda s: integral_transform(s.u, integration_variable('z'), ('z',)), LatticeSpace(8))
    report = _nonlocal_report(field)
    assert {(issue.code, issue.path) for issue in report.errors} == {('law-space', 'm_rate')}
    assert any('two-point kernel' in issue.message for issue in report.errors)


def test_compiler_reports_a_cumulative_integral_on_a_network():
    """Test that a cumulative integral on a network is a `law-space` issue saying it needs a lattice space."""
    report = _nonlocal_report(
        _nonlocal_field('net', lambda s: cumulative_integral(s.u, 0), NetworkSpace(nx.path_graph(4))),
    )
    assert [(issue.code, issue.path) for issue in report.errors] == [('law-space', 'net_rate')]
    assert 'cumulative integral' in report.errors[0].message


def test_compiler_reports_a_local_operator_on_a_simplex():
    """Test that a Laplacian of a field on a simplex is a `law-space` issue asking for finite-volume fluxes."""
    space = SimplexSpace(LatticeSpace((1,)), [('x', 6, 0.0, 1.0, False), ('y', 6, 0.0, 1.0, False)])
    report = _nonlocal_report(_nonlocal_field('m', lambda s: laplacian(s.u) * coordinate('x'), space))
    assert [(issue.code, issue.path) for issue in report.errors] == [('law-space', 'm_rate')]
    assert 'finite-volume' in report.errors[0].message


def test_compiler_reports_a_convolution_on_a_network():
    """Test that a convolution on a network is a `law-space` issue saying it needs a lattice space."""
    report = _nonlocal_report(
        _nonlocal_field('net', lambda s: convolve(s.u, displacement(0)), NetworkSpace(nx.path_graph(4))),
    )
    assert [(issue.code, issue.path) for issue in report.errors] == [('law-space', 'net_rate')]
    assert 'lattice space' in report.errors[0].message


def test_compiler_reports_spectral_operators_on_edges_that_are_not_periodic():
    """Test that a spectral inversion on a lattice with fixed edges is a `law-space` issue."""
    space = LatticeSpace(8, boundary='fixed', discretization='spectral')
    report = _nonlocal_report(_nonlocal_field('m', lambda s: inverse_helmholtz(s.u, 1), space))
    assert [issue.code for issue in report.errors] == ['law-space']


def test_compiler_reports_an_operand_over_two_spaces():
    """Test that an operand reading fields of two spaces is an `operator-spaces` issue."""
    first, _ = _nonlocal_field('a', lambda s: 0 * s.u, LatticeSpace(8))
    second, _ = _nonlocal_field('b', lambda s: 0 * s.u, LatticeSpace(8))
    cross = Interaction(
        'cross',
        laws=lambda s: [
            DynamicLaw(target=s.get_value('a.u'), rate=inverse_helmholtz(s.get_value('a.u') + s.get_value('b.u'), 1)),
        ],
    )
    report = PassCompiler().prepare(System(components=[first, second, cross])).report_
    assert [issue.code for issue in report.errors] == ['operator-spaces']


def test_compiler_raises_every_nonlocal_issue_at_once():
    """Test that a convolution on a network and a negative screening raise one error that lists both laws."""
    network = _nonlocal_field('net', lambda s: convolve(s.u, displacement(0)), NetworkSpace(nx.path_graph(4)))
    lattice = _nonlocal_field('grid', lambda s: inverse_helmholtz(s.u, sqrt(s.k)), LatticeSpace(8))
    system = System(components=[network[0], lattice[0], network[1], lattice[1]])
    compiler = PassCompiler().prepare(system)
    with pytest.raises(ValidationError, match=r'(?s)net_rate: .*law-space.*grid_rate: .*screening'):
        compiler.apply()


class _TensorElement(Element):
    """Field with a symmetric traceless value `Q`."""

    def __init__(
        self,
        label: str,
        Q: Annotated[object, Tensor('traceless')] = 0.0,
        *,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.Q = Q


def _tensor_issues(rate):
    """Return the issues of a field whose tensor state has the given rate."""
    field = _TensorElement('film', space=LatticeSpace((4, 4)))
    relax = _rule(
        'relax',
        lambda s: [DynamicLaw(target=s.get_value('film.Q'), rate=rate(s.get_value('film')), label='relax')],
    )
    return PassCompiler().prepare(System(components=[field, relax])).report_.issues


def test_prepare_reports_a_rate_with_a_trace_on_a_traceless_state():
    """A rate with a nonzero trace is reported with the law, the state, and the trace."""
    issues = _tensor_issues(lambda s: s.Q + identity_matrix(SR, 2))
    assert [issue.code for issue in issues] == ['tensor-symmetry']
    assert 'relax' in issues[0].message
    assert 'film.Q' in issues[0].message
    assert 'trace' in issues[0].message
    assert 'random component values' in issues[0].message


def test_prepare_accepts_the_entrywise_laplacian_of_a_traceless_state():
    """The Laplacian of a dependent entry, which Sage keeps unevaluated, keeps the symmetry."""
    assert _tensor_issues(lambda s: s.Q.apply_map(laplacian)) == ()


def test_prepare_accepts_a_rate_that_needs_simplification():
    """A rate whose trace vanishes only after an identity keeps the symmetry."""
    assert _tensor_issues(lambda s: (sin(s.Q[0, 0]) ** 2 + cos(s.Q[0, 0]) ** 2 - 1) * identity_matrix(SR, 2)) == ()


def test_prepare_reports_the_tensor_divergence_of_a_scalar():
    """The tensor divergence of a scalar state is reported with the utility and the state."""
    field = Element('film', constants={'u': 0.0}, space=LatticeSpace((4, 4)))
    rate = _rule(
        'rate',
        lambda s: [DynamicLaw(target=s.get_value('film.u'), rate=tensor_divergence(s.get_value('film.u'))[0])],
    )
    issues = PassCompiler().prepare(System(components=[field, rate])).report_.issues
    assert [issue.code for issue in issues] == ['law-domain']
    assert 'tensor_divergence' in issues[0].message
    assert 'u_film' in issues[0].message


def _cell_groups():
    """Return groups on the sites, the edges, and the hyperedges of the complex of a lattice."""
    space = CellComplexSpace(LatticeSpace((4, 4)))
    return [
        Element('sites', states={'u': 0.0}, space=space),
        Element('links', states={'a': 0.0}, space=space.get_cells('edges')),
        Element('faces', states={'f': 0.0}, space=space.get_cells('hyperedges')),
    ]


def _report_of(system, solver=None):
    """Return the report of a system, prepared with a solver if one is given."""
    compiler = PassCompiler() if solver is None else PassCompiler(solver=solver)
    return compiler.prepare(system).report_


def _cell_rate(label, target, state, rate):
    """Return the rate `rate(s)` of a value of a cell group, which may read the cells of another group."""
    return Interaction(label, laws=lambda s: [DynamicLaw(target=s.get_value(f'{target}.{state}'), rate=rate(s))])


def _sampling(target, state, objective):
    """Return the objective `objective(s)` of a value of a group, which a sampling solver samples."""
    return Interaction(
        'sample',
        laws=lambda s: [StaticLaw(objective=objective(s), over=s.get_value(f'{target}.{state}'))],
    )


def test_report_holds_one_degree_issue_per_law_with_its_own_path_and_fix():
    """Test that a codifferential of a site state and a sampling of a hyperedge group give two issues."""
    interactions = [
        _cell_rate('down', 'sites', 'u', lambda s: codifferential(s.get_value('sites.u'))),
        _sampling('faces', 'f', lambda s: s.get_value('faces.f') ** 2),
    ]
    solver = MetropolisSolver(moves={'faces.f': 'gaussian'}, schedule='colored')
    report = _report_of(System(components=[*_cell_groups(), *interactions]), solver)
    issues = [issue for issue in report.issues if issue.code == 'law-degree']
    assert sorted(issue.path for issue in issues) == ['down', 'sample']
    assert 'exterior_derivative' in issues[0].fix
    assert 'edges' in issues[1].fix


def test_report_holds_a_degree_issue_for_an_exterior_derivative_of_the_highest_degree():
    """Test that an exterior derivative of a hyperedge state on a complex of dimension 2 is reported."""
    rate = _cell_rate('up', 'faces', 'f', lambda s: exterior_derivative(s.get_value('faces.f')))
    issues = _report_of(System(components=[*_cell_groups(), rate])).issues
    assert [issue.code for issue in issues if issue.path == 'up'] == ['law-degree']
    assert 'codifferential' in next(issue.fix for issue in issues if issue.path == 'up')


def test_report_holds_a_degree_issue_for_a_value_of_another_degree():
    """Test that a rate of a state from a value of another degree is reported, with or without an operation."""
    twice = _cell_rate(
        'twice',
        'links',
        'a',
        lambda s: exterior_derivative(exterior_derivative(s.get_value('links.a'))),
    )
    bare = _cell_rate('bare', 'sites', 'u', lambda s: s.get_value('faces.f'))
    wrong = _cell_rate('wrong', 'sites', 'u', lambda s: hodge_star(s.get_value('links.a')))
    for interaction in (twice, bare, wrong):
        issues = _report_of(System(components=[*_cell_groups(), interaction])).issues
        assert [issue.path for issue in issues if issue.code == 'law-degree'] == [interaction.label]


def test_report_holds_no_degree_issue_for_operations_of_the_right_degree():
    """Test that a curl of a curl on links and a gradient of a site state are not reported."""
    interactions = [
        _cell_rate('curl', 'links', 'a', lambda s: codifferential(exterior_derivative(s.get_value('links.a')))),
        _cell_rate('gradient', 'links', 'a', lambda s: exterior_derivative(s.get_value('sites.u'))),
    ]
    issues = _report_of(System(components=[*_cell_groups(), *interactions])).issues
    assert not [issue for issue in issues if issue.code == 'law-degree']


def test_report_holds_no_degree_issue_for_a_group_mean_of_another_degree():
    """Test that a mean over the faces of an exterior derivative scales a link rate as a number of no degree."""
    rate = _cell_rate(
        'scaled',
        'links',
        'a',
        lambda s: reduction(cos(exterior_derivative(s.get_value('links.a'))), kind='mean', over=s.get_value('faces'))
        * s.get_value('links.a'),
    )
    issues = _report_of(System(components=[*_cell_groups(), rate])).issues
    assert not [issue for issue in issues if issue.code == 'law-degree']


def test_report_holds_a_degree_issue_for_a_misapplied_operation_inside_a_group_mean():
    """Test that a codifferential of a site state inside a group mean is still reported."""
    rate = _cell_rate(
        'scaled',
        'sites',
        'u',
        lambda s: reduction(codifferential(s.get_value('sites.u')), kind='mean') * s.get_value('sites.u'),
    )
    issues = _report_of(System(components=[*_cell_groups(), rate])).issues
    assert [issue.path for issue in issues if issue.code == 'law-degree'] == ['scaled']


def test_report_holds_a_space_issue_for_cofaces_outside_a_cell_complex():
    """Test that a coface reduction of a rate or of a sampling outside a cell complex is a law-space issue."""
    space = NetworkSpace(nx.cycle_graph(4))
    sites = Element('sites', states={'u': 0.0}, space=space)
    rate = _cell_rate(
        'rate',
        'sites',
        'u',
        lambda s: neighbors(s.get_value('sites.u'), neighborhood=Neighborhood('coface')),
    )
    sampling = _sampling('sites', 'u', lambda s: neighbors(s.get_value('sites.u'), neighborhood=Neighborhood('coface')))
    issues = _report_of(System(components=[sites, rate])).issues
    assert [issue.code for issue in issues if issue.path == 'rate'] == ['law-space']
    solver = MetropolisSolver(moves={'sites.u': 'gaussian'}, schedule='colored')
    issues = _report_of(System(components=[sites, sampling]), solver).issues
    assert [issue.code for issue in issues if issue.path == 'sample'] == ['law-space']


def test_report_holds_a_space_issue_for_the_exterior_calculus_outside_a_cell_complex():
    """Test that an exterior derivative of a state of a plain network is reported as a law-space issue."""
    sites = Element('sites', states={'u': 0.0}, space=NetworkSpace(nx.cycle_graph(4)))
    rate = _cell_rate('rate', 'sites', 'u', lambda s: exterior_derivative(s.get_value('sites.u')))
    issues = _report_of(System(components=[sites, rate])).issues
    assert [issue.code for issue in issues if issue.path == 'rate'] == ['law-space']


def test_compiler_reports_a_bad_setting_before_a_missing_system():
    """Test that preparing a compiler without a system names its invalid setting, not the missing system."""
    with pytest.raises(ValidationError, match='backend'):
        PassCompiler(backend='numba').prepare()


def _ecology(growth):
    """Return a system of one population under a growth interaction."""
    return System(components=[AmountElement('rabbits', x=10), growth])


def _hub_and_sites(interaction):
    """Return a hub and a group of five sites with values 0 to 4, coupled by an interaction."""
    return System(
        components=[
            NodeElement('sites', x=np.arange(5.0), n_members=5),
            Element('hub', states={'y': 0.0}),
            interaction,
        ],
    )


def _site_drive(site):
    """Return the growth of a hub at the rate of the value of one site."""
    return Interaction(
        'link',
        laws=lambda s: [DynamicLaw(target=s.get_value('hub.y'), rate=s.get_value(f'{site}.x'))],
    )


class SitesDriveInteraction(Interaction):
    """Growth of a hub at the rate of the summed values of several sites."""

    def __init__(self, label: str, *, hub: str, sites: tuple[str, ...]) -> None:
        super().__init__(label)
        self.hub = hub
        self.sites = sites

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth of the hub."""
        super()._prepare(context)
        rate = sum((context.get_value(f'{label}.x') for label in self.sites), 0)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.hub}.y'), rate=rate)]


def _compile_time(n_links):
    """Return the shortest of two compile times of a zero-range ring written with one interaction per link."""
    sites = Element('sites', states={'n': np.ones(n_links)}, space=LatticeSpace(n_links).get_cells('sites'))
    links = [
        ZeroRangeHopInteraction(f'hop_{index}', link=(f'sites[{index}]', f'sites[{(index + 1) % n_links}]'))
        for index in range(n_links)
    ]
    system = System(components=[sites, *links])
    durations = []
    for _ in range(2):
        start = time.perf_counter()
        PassCompiler(backend=NumpyBackend()).prepare(system).apply()
        durations.append(time.perf_counter() - start)
    return min(durations)


class LennardJonesInteraction(Interaction):
    """Lennard-Jones pair potential between the members of two roles within the cutoff."""

    def __init__(
        self,
        label: str,
        *,
        first: str,
        second: str,
        cutoff: float = 1.0,
        epsilon: Annotated[float, RealSet.open(0, oo)] = 1.0,
        sigma: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label, space=Neighborhood('radius', {'radius': cutoff}))
        self.first = first
        self.second = second
        self.cutoff = cutoff
        self.epsilon = epsilon
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the forces `-U'(r)` of `4 * epsilon * ((sigma / r) ** 12 - (sigma / r) ** 6)` on both members."""
        super()._prepare(context)
        s = context
        separation = s.get_value(f'{self.first}.x', at='first') - s.get_value(f'{self.second}.x', at='second')
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        sigma = s.get_value('sigma')
        energy = 4 * s.get_value('epsilon') * ((sigma / distance) ** 12 - (sigma / distance) ** 6)
        force = -energy.diff(distance).subs({distance: r}) * separation / r
        self.laws_ = [
            DynamicLaw(target=s.get_value(f'{self.first}.x', at='first', order=2), rate=force),
            DynamicLaw(target=s.get_value(f'{self.second}.x', at='second', order=2), rate=-force),
        ]


def _lennard_jones_gas(n, seed=0):
    """Return a gas of Lennard-Jones particles on a jittered lattice."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n)))
    grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)[:n] * 1.2
    space = ContinuousSpace(n_dim=2)
    values = {'x': grid + rng.normal(0, 0.05, (n, 2)), "x'": rng.normal(0, 0.5, (n, 2))}
    return System(
        components=[
            BodyElement('gas', states=values, n_members=n, space=space),
            LennardJonesInteraction('lj', first='gas', second='gas', cutoff=CUTOFF),
        ],
        space=space,
    )


class RecorderInteraction(Interaction):
    """Interaction that records the symbols it receives and adds no change."""

    def __init__(self, label: str, *, target: str) -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Record the symbols and set a zero rate on the position."""
        super()._prepare(context)
        if 'target' not in vars(context):
            self.laws_ = []
            return
        RECEIVED.update(
            x=context.get_value(f'{self.target}.x'),
            m=context.get_value(f'{self.target}.m'),
            t=context.get_value('time'),
        )
        self.laws_ = [
            DynamicLaw(target=context.get_value(f'{self.target}.x'), rate=0 * context.get_value(f'{self.target}.x')),
        ]


@pytest.mark.parametrize(
    ('system', 'form'),
    [
        (_ecology(_logistic_growth('growth', 'rabbits')), FormKind.ODE),
        (
            System(
                components=[Element('stock', states={'price': 100.0}), _geometric_brownian_motion('gbm', 'stock')],
            ),
            FormKind.SDE,
        ),
        (
            System(
                components=[AmountElement('I', x=5), AmountElement('R'), _recovery('rec', 'I', 'R')],
            ),
            FormKind.JUMP,
        ),
        (
            System(components=[Element('m', states={'price': 1.0}), _cobweb('c', 'm')]),
            FormKind.DISCRETE,
        ),
        (System(components=[AmountElement('a', x=1.0)]), FormKind.STATIC),
    ],
)
def test_compiler_infers_form(system, form):
    """Test that the form follows from the law kinds."""
    assert PassCompiler().prepare(system).apply().problem_.form == form


def test_compiler_mixed_kinds_raises_error():
    """Test that updates and rates in one system are rejected."""
    system = System(
        components=[
            Element('m', states={'price': 1.0}),
            AmountElement('a', x=1.0),
            _cobweb('c', 'm'),
            _exponential_growth('g', 'a'),
        ],
    )
    with pytest.raises(IncompatibleLawsError, match='DynamicLaw rate: a; DynamicLaw update: m'):
        PassCompiler().prepare(system).apply()


def test_compiler_names_nested_states_by_path():
    """Test that nested states are named by their path."""
    still = _rule('still', lambda s: [DynamicLaw(target=s.get_value('rabbits.x'), rate=0)])
    system = System(components=[System('meadow', components=[AmountElement('rabbits', x=3), still])])
    problem = PassCompiler().prepare(system).apply().problem_
    assert problem.states.names == ['meadow/rabbits.x']
    assert problem.initial_state.tolist() == [3.0]


def test_compiler_couples_subsystems():
    """Test that an interaction couples elements of two subsystems."""
    system = System(
        components=[
            _predation('hunt', 'forest/foxes', 'meadow/rabbits', a=1.0, b=0.5),
            System('forest', components=[AmountElement('foxes', x=2)]),
            System('meadow', components=[AmountElement('rabbits', x=5)]),
        ],
    )
    problem = PassCompiler().prepare(system).apply().problem_
    drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    assert drift.tolist() == [5.0, -10.0]


def test_compiler_drift_takes_constants():
    """Test that the drift reflects the constant vector it receives."""
    system = _ecology(_exponential_growth('growth', 'rabbits', r=1.0))
    problem = PassCompiler().prepare(system).apply().problem_
    x = problem.initial_state
    assert problem.drift(0.0, x, np.array([1.0])).tolist() == [10.0]
    assert problem.drift(0.0, x, np.array([2.0])).tolist() == [20.0]


def test_compiler_callable_law_is_evaluated():
    """Test that a callable rate is added to the drift and left out of the equations."""
    growth = CallableGrowthInteraction('growth', target='rabbits', r=3.0)
    system = System(components=[HoldingElement('rabbits', n=10.0), growth])
    problem = PassCompiler().prepare(system).apply().problem_
    assert problem.drift(0.0, problem.initial_state, problem.initial_constants).tolist() == [30.0]
    assert problem.has_callables
    assert problem.equations == {}


@pytest.mark.slow
def test_compiler_rates_add_up():
    """Test that two forces on one particle add up."""
    space = ContinuousSpace(n_dim=1)
    system = System(
        components=[
            BodyElement('p', x=[1.0]),
            _inertia('inertia', mass=2.0),
            _constant_force('push', 'p', F=4.0),
            _harmonic_potential('trap', 'p', k=6.0),
        ],
        space=space,
    )
    problem = PassCompiler().prepare(system).apply().problem_
    assert problem.drift(0.0, problem.initial_state, problem.initial_constants).tolist() == [0.0, -1.0]


def test_compiler_keeps_oscillator_equations():
    """Test that the equation of the velocity of an oscillator is `-k * (x - center) / m`."""
    space = ContinuousSpace(n_dim=1)
    system = System(
        components=[BodyElement('p', x=[0.0]), _inertia('inertia'), _harmonic_potential('trap', 'p')],
        space=space,
    )
    problem = PassCompiler().prepare(system).apply().problem_
    x, v = problem.state_symbols
    k = problem.symbols['trap.k']
    m = problem.symbols['inertia.mass']
    center = problem.symbols['trap.center']
    assert problem.equations['p.x[0]'] == v
    assert (problem.equations['p.x_d1[0]'] + k * (x - center) / m).simplify_full() == 0


def test_compiler_vector_state_takes_space_dimension():
    """Test that vector states have one component per dimension."""
    rest = _rule('rest', lambda s: [DynamicLaw(target=s.get_value('p.x', order=2), rate=0 * s.get_value('p.x'))])
    system = System(components=[BodyElement('p', x=[0.0, 0.0]), rest], space=ContinuousSpace(n_dim=2))
    problem = PassCompiler().prepare(system).apply().problem_
    assert problem.states.component_names == ['p.x[0]', 'p.x[1]', 'p.x_d1[0]', 'p.x_d1[1]']


def test_compiler_vector_state_without_space_raises_error():
    """Test that a vector or tensor state needs a space."""
    relax = _rule('relax', lambda s: [DynamicLaw(target=s.get_value('film.Q'), rate=-s.get_value('film.Q'))])
    with pytest.raises(SpaceError, match='must have a space'):
        PassCompiler().prepare(System(components=[_TensorElement('film'), relax])).apply()


@pytest.mark.parametrize('m', [-2.0, 0.0, 'm'])
def test_compiler_value_outside_domain_raises_error(m):
    """Test that a constant outside its domain is rejected."""
    space = ContinuousSpace(n_dim=1)
    system = System(components=[BodyElement('p', x=[0.0], m=m)], space=space)
    with pytest.raises(ValidationError, match=r'p\.m'):
        PassCompiler().prepare(system).apply()


def test_compiler_wrong_shape_raises_error():
    """Test that a vector value of the wrong size is rejected."""
    space = ContinuousSpace(n_dim=2)
    rest = _rule('rest', lambda s: [DynamicLaw(target=s.get_value('p.x'), rate=0 * s.get_value('p.x'))])
    system = System(components=[BodyElement('p', x=[1, 2, 3]), rest], space=space)
    with pytest.raises(ValidationError, match='shape'):
        PassCompiler().prepare(system).apply()


def test_compiler_unknown_component_raises_error():
    """Test that a path must name a component in reach."""
    system = _ecology(_logistic_growth('growth', 'foxes'))
    with pytest.raises(LabelError, match="no component in reach is 'foxes'"):
        PassCompiler().prepare(system).apply()


def test_compiler_duplicate_label_raises_error():
    """Test that siblings must have distinct labels."""
    system = System(components=[AmountElement('a'), AmountElement('a')])
    with pytest.raises(LabelError, match="'a'"):
        PassCompiler().prepare(system).apply()


def test_compiler_invalid_label_raises_error():
    """Test that labels must be words."""
    with pytest.raises(LabelError, match='not valid'):
        PassCompiler().prepare(System(components=[AmountElement('a.b')])).apply()


def test_compiler_undeclared_symbol_raises_error():
    """Test that laws may only use declared symbols."""
    undeclared = _rule(
        'bad',
        lambda s: [DynamicLaw(target=s.get_value('rabbits.x'), rate=symbol('k') * s.get_value('rabbits.x'))],
    )
    with pytest.raises(ValidationError, match='symbols k'):
        PassCompiler().prepare(_ecology(undeclared)).apply()


def test_compiler_double_update_raises_error():
    """Test that a state takes one update law."""
    twice = _rule(
        'bad',
        lambda s: [
            DynamicLaw(target=s.get_value('m.price'), update=1),
            DynamicLaw(target=s.get_value('m.price'), update=2),
        ],
    )
    system = System(components=[Element('m', states={'price': 1.0}), twice])
    with pytest.raises(ValidationError, match='second time'):
        PassCompiler().prepare(system).apply()


def test_compiler_jump_stoichiometry():
    """Test that jump changes become rows of the stoichiometry matrix."""
    system = System(
        components=[AmountElement('S', x=9), AmountElement('I', x=1), _infection('inf', 'S', 'I', beta=0.5)],
    )
    problem = PassCompiler().prepare(system).apply().problem_
    assert problem.stoichiometry.tolist() == [[-1.0, 1.0]]
    assert problem.propensities(0.0, problem.initial_state, problem.initial_constants).tolist() == [4.5]


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_compile_variadic_role_sums_any_number_of_inputs(backend):
    """Test that a variadic role binds a sequence of elements that laws read as a tuple of namespaces."""
    problem = PassCompiler(backend=backend()).prepare(_summed(['a', 'b', 'c'])).apply().problem_
    state = problem.update(0.0, problem.initial_state, problem.initial_constants)
    assert problem.states.read(state, 'target.x') == 7.0
    assert problem.interactions[0].roles['inputs'] == ('a', 'b', 'c')


@pytest.mark.parametrize('backend', [NumpyBackend, NumbaBackend])
def test_compile_variadic_member_reference_reads_one_member(backend):
    """Test that a member reference of a variadic role reads the states of that member of a group."""
    problem = PassCompiler(backend=backend()).prepare(_summed(['hub', 'nodes[3]'], weights=[0.0, 1.0])).apply().problem_
    state = problem.update(0.0, problem.initial_state, problem.initial_constants)
    assert problem.states.read(state, 'target.x') == 3.0


@pytest.mark.parametrize(
    ('inputs', 'match'),
    [
        (['a', 'nodes[12]'], r"sum .*'inputs'.*'nodes\[12\]'.*10 members"),
        (['a', 'missing'], "'missing'"),
    ],
)
def test_compile_variadic_role_with_wrong_entry_raises_error(inputs, match):
    """Test that a variadic entry naming a missing member or no element raises a role error."""
    with pytest.raises(RoleError, match=match):
        PassCompiler().prepare(_summed(inputs)).apply()


def test_compile_variadic_group_entry_gives_symbolic_laws_no_states():
    """Test that a variadic entry naming a whole group, which binds its agents, gives symbolic laws no states."""
    with pytest.raises(RoleElementError, match="reads the state 'x'"):
        PassCompiler().prepare(_summed(['a', 'nodes'])).apply()


def test_compile_member_path_reads_one_group_member():
    """Test that a path to a member, such as `'sites[3].x'`, reads that member like a variadic entry does."""
    plain = PassCompiler().prepare(_hub_and_sites(_site_drive('sites[3]'))).apply().problem_
    system = _hub_and_sites(SitesDriveInteraction('link', hub='hub', sites=('sites[3]',)))
    variadic = PassCompiler().prepare(system).apply().problem_
    for problem in (plain, variadic):
        drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
        assert problem.states.read(drift, 'hub.y') == 3.0
    assert 'sites[3]' in plain.interactions[0].roles.values()


def test_compile_member_path_past_group_end_raises_error():
    """Test that a read of a member past the end of a group names the interaction, the path, and the size."""
    with pytest.raises(RoleError, match=r"The laws of link read 'sites\[7\]', but sites holds 5 members"):
        PassCompiler().prepare(_hub_and_sites(_site_drive('sites[7]'))).apply()


def test_compile_per_entry_constant_has_one_component_per_entry():
    """Test that a per-entry constant is laid out with one addressable component per entry."""
    problem = PassCompiler().prepare(_summed(['a', 'b', 'c'], weights=[1.0, 2.0, 3.0])).apply().problem_
    names = [name for name in problem.constants.component_names if name.startswith('sum.')]
    assert names == ['sum.weights[0]', 'sum.weights[1]', 'sum.weights[2]']


@pytest.mark.benchmark
def test_compiler_time_grows_linearly_with_interactions():
    """Test that compiling 800 one-link interactions takes at most 2.5 times as long as compiling 400."""
    assert _compile_time(800) <= 2.5 * _compile_time(400)


def _gas(n, values=None, boundary='reflecting'):
    """Return a gas of `n` bodies at rest in a unit box with a boundary, whose positions move at their velocity."""
    space = ContinuousSpace(extent=(1.0, 1.0), boundary=boundary)
    gas = BodyElement('gas', states=values or {'x': np.full((n, 2), 0.5)}, n_members=n, space=space)
    rest = _rule('rest', lambda s: [DynamicLaw(target=s.get_value('gas.x', order=2), rate=0 * s.get_value('gas.x'))])
    return System(components=[gas, rest], space=space)


@pytest.mark.benchmark
def test_compile_group_time_does_not_grow_with_size():
    """Test that compiling 100000 members takes no longer than 10 members within a factor of 2."""

    def compile_time(n):
        start = time.perf_counter()
        PassCompiler().prepare(_gas(n)).apply()
        return time.perf_counter() - start

    compile_time(10)
    assert compile_time(100_000) <= 2 * compile_time(10) + 0.05


def test_compile_group_names_states_by_group_path():
    """Test that a group state is named by its group path with the group shape."""
    space = ContinuousSpace(n_dim=2)
    gas = BodyElement('gas', states={'x': np.zeros((500, 2))}, n_members=500, space=space)
    rest = _rule('rest', lambda s: [DynamicLaw(target=s.get_value('gas.x', order=2), rate=0 * s.get_value('gas.x'))])
    problem = PassCompiler().prepare(System(components=[gas, rest], space=space)).apply().problem_
    assert problem.states.get_entry('gas.x').shape == (500, 2)
    assert problem.equations['gas.x[i, 0]'] == problem.symbols['gas.x_d1'][0]


def test_compile_pair_forces_match_brute_force_sum():
    """Test that pair forces equal the sum over members closer than the cutoff."""
    problem = PassCompiler().prepare(_lennard_jones_gas(60)).apply().problem_
    x, p = problem.initial_state, problem.initial_constants
    positions = problem.states.read(x, 'gas.x')
    accelerations = problem.states.read(problem.drift(0.0, x, p), 'gas.x_d1')
    expected = np.zeros_like(positions)
    for i in range(len(positions)):
        for j in range(len(positions)):
            separation = positions[i] - positions[j]
            r = np.linalg.norm(separation)
            if i != j and r < CUTOFF:
                expected[i] += 24 * (2 / r**13 - 1 / r**7) * separation / r
    assert np.allclose(accelerations, expected, rtol=1e-10, atol=1e-10)


def test_compile_pair_forces_between_two_groups():
    """Test that a pair interaction between two groups attracts both beyond the potential minimum."""
    space = ContinuousSpace(n_dim=2)
    system = System(
        components=[
            BodyElement('a', states={'x': [[0.0, 0.0]]}, n_members=1, space=space),
            BodyElement('b', states={'x': [[1.5, 0.0]]}, n_members=1, space=space),
            LennardJonesInteraction('lj', first='a', second='b', cutoff=CUTOFF),
        ],
        space=space,
    )
    problem = PassCompiler().prepare(system).apply().problem_
    drift = problem.drift(0.0, problem.initial_state, problem.initial_constants)
    a, b = problem.states.read(drift, 'a.x_d1'), problem.states.read(drift, 'b.x_d1')
    assert a[0, 0] > 0
    assert np.allclose(a, -b)


def test_compile_pair_forces_use_minimum_image():
    """Test that periodic pair interactions use minimum image distances."""
    space = ContinuousSpace(extent=(10.0, 10.0), boundary='periodic')
    system = System(
        components=[
            BodyElement('gas', states={'x': [[0.1, 0.5], [9.6, 0.5]]}, n_members=2, space=space),
            LennardJonesInteraction('lj', first='gas', second='gas', cutoff=CUTOFF),
        ],
        space=space,
    )
    problem = PassCompiler().prepare(system).apply().problem_
    accelerations = problem.states.read(
        problem.drift(0.0, problem.initial_state, problem.initial_constants),
        'gas.x_d1',
    )
    assert accelerations[0, 0] > 0
    assert accelerations[1, 0] < 0


def test_compile_reflecting_box_keeps_ode_form():
    """Test that a reflecting box adds boundary laws without changing the form."""
    problem = PassCompiler().prepare(_gas(4)).apply().problem_
    assert problem.form.name == 'ODE'
    assert problem.boundary is not None


@pytest.mark.parametrize(('name', 'wrapped'), [('x', 0.25), ('q', 1.25)])
def test_compile_periodic_box_wraps_places_named_after_its_axes(name, wrapped):
    """Test that a periodic box wraps a vector value named after its axes, a position, and no other."""
    space = ContinuousSpace(extent=(1.0, 1.0), boundary='periodic')
    gas = Element('gas', states={name: [[1.25, 0.5]]}, constants={'n_members': 1}, space=space)
    rest = _rule(
        'rest',
        lambda s: [DynamicLaw(target=s.get_value(f'gas.{name}'), rate=0.0 * s.get_value(f'gas.{name}'))],
    )
    problem = PassCompiler().prepare(System(components=[gas, rest], space=space)).apply().problem_
    state = problem.initial_state
    if problem.boundary is not None:
        state = problem.boundary(0.0, state, problem.initial_constants)
    assert problem.states.read(state, f'gas.{name}')[0, 0] == pytest.approx(wrapped)


def test_compile_periodic_box_wraps_positions():
    """Test that a periodic box wraps a position that left the box."""
    problem = PassCompiler().prepare(_gas(1, {'x': [[1.25, 0.5]], "x'": [[1.0, 0.0]]}, 'periodic')).apply().problem_
    state = problem.boundary(0.0, problem.initial_state, problem.initial_constants)
    assert np.allclose(problem.states.read(state, 'gas.x'), [[0.25, 0.5]])
    assert np.allclose(problem.states.read(state, 'gas.x_d1'), [[1.0, 0.0]])


def _herds(make, x=(1.0, 2.0, 3.0)):
    """Return a group of herds whose amounts take the laws `make` returns from the namespace."""
    herds = AmountElement('herds', x=np.asarray(x), n_members=len(x))
    return System(components=[herds, _rule('law', make)])


def test_compile_group_callable_rate():
    """Test that a callable law over a group returns one value per member."""
    problem = PassCompiler().prepare(
        _herds(lambda s: [DynamicLaw(target=s.get_value('herds.x'), rate=lambda t, values: 2 * values['herds.x'])]),
    )
    problem = problem.apply().problem_
    assert problem.drift(0.0, problem.initial_state, problem.initial_constants).tolist() == [2.0, 4.0, 6.0]
    assert problem.has_callables


def test_compile_group_jumps_have_one_channel_per_member():
    """Test that a jump law over a group has one channel per member."""
    problem = (
        PassCompiler()
        .prepare(
            _herds(
                lambda s: [
                    DynamicLaw(
                        jumps={
                            'jump': {'frequency': 1.0 * s.get_value('herds.x'), 'change': {s.get_value('herds.x'): 1}},
                        },
                    ),
                ],
            ),
        )
        .apply()
        .problem_
    )
    assert problem.propensities(0.0, problem.initial_state, problem.initial_constants).tolist() == [1.0, 2.0, 3.0]
    assert problem.stoichiometry.tolist() == np.eye(3).tolist()


def test_compile_group_noise_has_one_process_per_member():
    """Test that a noise law over a group drives every member with its own process."""
    problem = (
        PassCompiler()
        .prepare(_herds(lambda s: [DynamicLaw(target=s.get_value('herds.x'), noise=s.get_value('herds.x'))]))
        .apply()
        .problem_
    )
    assert problem.noise_rows.tolist() == [0, 1, 2]
    assert problem.diffusion(0.0, problem.initial_state, problem.initial_constants).tolist() == [1.0, 2.0, 3.0]


def test_compile_group_updates_every_member():
    """Test that a discrete update over a group updates every member."""
    system = _herds(
        lambda s: [DynamicLaw(target=s.get_value('herds.x'), update=s.get_value('herds.x') / 2)],
        x=(4.0, 8.0),
    )
    problem = PassCompiler().prepare(system).apply().problem_
    assert problem.update(0.0, problem.initial_state, problem.initial_constants).tolist() == [2.0, 4.0]
    assert problem.equations['herds.x[i]'] == problem.symbols['herds.x'] / 2


def test_compile_update_of_single_element_from_group_raises_error():
    """Test that an update cannot set a single element from a group."""
    update = Interaction(
        'sum',
        laws=lambda s: [DynamicLaw(target=s.get_value('total.x'), update=s.get_value('herds.x'))],
    )
    system = System(
        components=[AmountElement('herds', x=np.zeros(2), n_members=2), AmountElement('total'), update],
    )
    with pytest.raises(ValidationError, match='single element from a group'):
        PassCompiler().prepare(system).apply()


def test_compile_correction_twice_raises_error():
    """Test that a value takes one correction after each step."""
    wrap = _rule('wrap', lambda s: [DynamicLaw(target=s.get_value('gas.x')[0], update=mod(s.get_value('gas.x')[0], 1))])
    space = ContinuousSpace(extent=(1.0,), boundary='reflecting')
    gas = BodyElement('gas', states={'x': np.full((2, 1), 0.5)}, n_members=2, space=space)
    rest = _rule('rest', lambda s: [DynamicLaw(target=s.get_value('gas.x', order=2), rate=0 * s.get_value('gas.x'))])
    system = System(components=[gas, rest, wrap], space=space)
    with pytest.raises(ValidationError, match='second time'):
        PassCompiler().prepare(system).apply()


def test_compiler_without_processes_keeps_identity_columns():
    """Test that noise laws that name no process get one process per amplitude and no correlated block."""
    walkers = Element('walkers', states={'x': np.zeros(3)}, constants={'n_members': 3})
    walk = _rule(
        'walk',
        lambda s: [
            DynamicLaw(target=s.get_value('walkers.x'), noise=1.0),
            DynamicLaw(target=s.get_value('walkers.x'), noise=2.0),
        ],
    )
    problem = PassCompiler().prepare(System(components=[walkers, walk])).apply().problem_
    np.testing.assert_array_equal(problem.noise_columns, np.arange(6))
    assert problem.n_processes == 6
    assert problem.noise_blocks == ()


def test_compiler_shares_local_process():
    """Test that two laws of one element on one local process share one column."""
    problem = PassCompiler().prepare(pair_system()).apply().problem_
    np.testing.assert_array_equal(problem.noise_columns, [0, 0])
    assert problem.n_processes == 1


def test_compiler_gives_members_their_own_local_process():
    """Test that a local process of a group law gives every member its own process."""
    problem = PassCompiler().prepare(pair_system(size=3)).apply().problem_
    np.testing.assert_array_equal(problem.noise_columns, [0, 1, 2, 0, 1, 2])


def test_compiler_factors_covariance():
    """Test that Wiener processes with a covariance lowers to one block whose factor reproduces it."""
    problem = PassCompiler().prepare(_correlated([[1.0, 0.6], [0.6, 2.0]])).apply().problem_
    (block,) = problem.noise_blocks
    assert (block.start, block.size) == (0, 2)
    np.testing.assert_allclose(block.factor @ block.factor.T, [[1.0, 0.6], [0.6, 2.0]])


def test_compiler_factors_singular_covariance():
    """Test that perfectly correlated processes compile with an eigenvalue factor."""
    (block,) = PassCompiler().prepare(_correlated([[1.0, 1.0], [1.0, 1.0]])).apply().problem_.noise_blocks
    np.testing.assert_allclose(block.factor @ block.factor.T, np.ones((2, 2)), atol=1e-12)


def test_stratonovich_correction_covers_cross_terms():
    """Test that a shared Stratonovich process adds the cross terms `C G_kl dG_ij/dx_k` to the drift."""
    system = pair_system(conventions=('stratonovich', 'stratonovich'))
    problem = PassCompiler().prepare(system).apply().problem_
    drift = problem.drift(0.0, np.asarray([2.0, 3.0]), problem.initial_constants)
    np.testing.assert_allclose(drift, [0.5 * 0.5 * 0.5 * 2.0, 0.5 * 0.5 * 0.5 * 3.0])


def test_stratonovich_correction_of_several_laws_adds_up():
    """Test that two Stratonovich laws with independent processes on one state compile and add their corrections."""
    twice = _rule(
        'noise',
        lambda s: [
            DynamicLaw(
                target=s.get_value('twice.x'),
                noise=s.get_value('twice.x'),
                noise_params={'convention': 'stratonovich'},
            ),
            DynamicLaw(
                target=s.get_value('twice.x'),
                noise=2 * s.get_value('twice.x'),
                noise_params={'convention': 'stratonovich'},
            ),
        ],
    )
    system = System(components=[Element('twice', states={'x': 1.0}), twice])
    problem = PassCompiler().prepare(system).apply().problem_
    drift = problem.drift(0.0, np.asarray([2.0]), problem.initial_constants)
    assert drift[0] == pytest.approx(0.5 * 2.0 + 0.5 * 4 * 2.0)


def test_stratonovich_callable_amplitude_raises_an_error_naming_the_drift_correction():
    """Test that a Stratonovich noise law with a callable amplitude raises an error instead of running as Itô."""
    noise = _rule(
        'noise',
        lambda s: [
            DynamicLaw(
                target=s.get_value('noisy.x'),
                noise=lambda t, values: values['noisy.x'],
                noise_params={'convention': 'stratonovich'},
            ),
        ],
    )
    system = System(components=[Element('noisy', states={'x': 1.0}), noise])
    with pytest.raises(ValidationError, match='drift correction'):
        PassCompiler().prepare(system).apply()


def test_components_receive_sage_symbols_and_vectors():
    """Test that values are Sage functions of the time with their domains and vector values are Sage vectors."""
    space = ContinuousSpace(n_dim=3)
    system = System(
        components=[BodyElement('p', x=[0.0, 0.0, 0.0]), RecorderInteraction('record', target='p')],
        space=space,
    )
    PassCompiler().prepare(system).apply()
    assert isinstance(RECEIVED['x'], FreeModuleElement)
    assert len(RECEIVED['x']) == 3
    assert all(isinstance(component, Expression) for component in RECEIVED['x'])
    assert all(component.operands() == [RECEIVED['t']] for component in RECEIVED['x'])
    assert domain_of(RECEIVED['m']) is RR


@pytest.mark.benchmark
def test_small_system_drift_is_fast():
    """Test that the NumPy drift of 20 logistic populations takes at most 250 microseconds and is correct."""
    system = System(
        components=[
            *[AmountElement(f'p{index}', x=1.0 + index) for index in range(20)],
            *[_logistic_growth(f'g{index}', f'p{index}', r=1.0, K=100) for index in range(20)],
        ],
    )
    problem = PassCompiler(backend=NumpyBackend()).prepare(system).apply().problem_
    x, p = problem.initial_state, problem.initial_constants
    expected = x * (1 - x / 100)
    assert problem.drift(0.0, x, p) == pytest.approx(expected)
    repeats = 500
    start = time.perf_counter()
    for _ in range(repeats):
        problem.drift(0.0, x, p)
    assert (time.perf_counter() - start) / repeats <= 250e-6


def test_pass_compiler_get_ordered():
    """Test `PassCompiler._get_ordered` on a small case."""

    class LowerPass(BasePass):
        def _get_reads(self):
            return ('layout',)

        def _get_writes(self):
            return ('lowered',)

    class DeclarePass(BasePass):
        def _get_reads(self):
            return ('nodes',)

        def _get_writes(self):
            return ('layout',)

    ordered = PassCompiler._get_ordered([LowerPass(), DeclarePass()], present=['nodes'])
    assert [type(item).__name__ for item in ordered] == ['DeclarePass', 'LowerPass']


def test_passes_are_ordered_produced_refined_then_read():
    """Test that a producer runs before the refiners of its field, and those before its readers."""
    passes = [
        _pass('Read', ('layout',), ('kernels',)),
        _pass('Refine', ('layout',), ('layout',)),
        _pass('Produce', ('nodes',), ('layout',)),
    ]
    assert _names(PassCompiler._get_ordered(passes, present=['nodes'])) == ['Produce', 'Refine', 'Read']


def test_passes_keep_the_given_order_of_refiners():
    """Test that refiners of one field run in the order they are given."""
    passes = [
        _pass('Produce', (), ('layout',)),
        _pass('SecondElement', ('layout',), ('layout',)),
        _pass('FirstElement', ('layout',), ('layout',)),
    ]
    assert _names(PassCompiler._get_ordered(passes)) == ['Produce', 'SecondElement', 'FirstElement']


def test_ordering_names_a_missing_input():
    """Test that a field no pass produces and the compilation lacks names the pass that reads it."""
    with pytest.raises(PipelineError, match="Lower reads the field 'layout'"):
        PassCompiler._get_ordered([_pass('Lower', ('layout',), ('lowered',))], present=['nodes'])


def test_ordering_accepts_a_field_the_compilation_holds():
    """Test that a field the compilation holds needs no producer."""
    assert _names(PassCompiler._get_ordered([_pass('Lower', ('layout',), ('lowered',))], present=['layout'])) == [
        'Lower',
    ]


def test_ordering_rejects_two_producers():
    """Test that two passes producing one field are rejected."""
    with pytest.raises(PipelineError, match='both produce'):
        PassCompiler._get_ordered([_pass('One', (), ('layout',)), _pass('Two', (), ('layout',))])


def test_ordering_rejects_a_cycle():
    """Test that passes reading each other's fields are rejected."""
    with pytest.raises(PipelineError, match='cycle'):
        PassCompiler._get_ordered([_pass('One', ('b',), ('a',)), _pass('Two', ('a',), ('b',))])


def test_passes_run_only_what_a_field_needs():
    """Test that running until a field runs the passes that produce it and their inputs, once each."""
    log = []
    passes = [
        _pass('Problem', ('lowered',), ('problem',), log),
        _pass('Lower', ('layout',), ('lowered',), log),
        _pass('Layout', ('system',), ('layout',), log),
        _pass('OtherElement', ('system',), ('census',), log),
    ]
    compiler = PassCompiler(passes=passes)
    compiler.passes_ = tuple(passes)
    compilation = compiler._get_new_compilation(System())
    compiler._run_passes(compilation, until='lowered')
    assert log == ['Layout', 'Lower']
    compiler._run_passes(compilation)
    assert log == ['Layout', 'Lower', 'Problem']


def test_compiler_flattens_the_system_once(monkeypatch):
    """Test that validating and compiling a system whose values are declared flattens its tree once."""
    calls = []
    flatten = FlattenPass.flatten_system

    def counted(*args, **kwargs):
        calls.append(args[0])
        return flatten(*args, **kwargs)

    system = _lotka_volterra().prepare().system_
    monkeypatch.setattr(FlattenPass, 'flatten_system', staticmethod(counted))
    PassCompiler(backend=NumpyBackend()).prepare(system).apply()
    assert len(calls) == 1


def test_valid_system_has_no_issues():
    """Test that a system of stocks with growth validates without issues."""
    system = System(components=[StockElement('rabbits'), GrowthInteraction('growth', target='rabbits')])
    report = PassCompiler().prepare(system).report_
    assert report.ok
    assert report.issues == ()


def test_several_errors_are_reported_at_once():
    """Test that an unbound role and a tensor state without a space are both reported."""
    relax = _rule('relax', lambda s: [DynamicLaw(target=s.get_value('film.Q'), rate=-s.get_value('film.Q'))])
    system = System(
        components=[
            StockElement('rabbits'),
            _TensorElement('film'),
            GrowthInteraction('growth', target='foxes'),
            relax,
        ],
    )
    report = PassCompiler().prepare(system).report_
    assert sorted(_codes(report)) == ['role', 'space-missing']
    assert {issue.path for issue in report.errors} == {'growth', 'film'}
    assert all(issue.fix for issue in report.issues)


def _count_steps(agent, system):
    """Count one step of an agent."""
    agent.steps += 1


def test_unsupported_solver_lists_capable_solvers():
    """Test that agents validated with RK4 report the unsupported components and capable solvers."""
    ants = Element('ants', constants={'steps': np.zeros(3), 'n_members': 3})
    walk = _rule('walk', lambda s: [DynamicLaw(target=s.get_value('ants'), update=_count_steps)])
    report = PassCompiler(solver=RungeKuttaSolver()).prepare(System(components=[ants, walk])).report_
    issue = next(issue for issue in report.errors if issue.code == 'solver-unsupported')
    assert 'RungeKuttaSolver' in issue.message
    assert 'Pass a solver whose tags fit' in issue.fix


def test_mixed_laws_suggest_partitions():
    """Test that rates and updates in one system without children are reported with both components."""
    system = System(
        components=[
            StockElement('rabbits'),
            CounterElement('clock'),
            GrowthInteraction('growth', target='rabbits'),
            _tick('tick', 'clock'),
        ],
    )
    (issue,) = PassCompiler().prepare(system).report_.errors
    assert issue.code == 'laws-mixed'
    assert 'DynamicLaw rate: rabbits' in issue.message
    assert 'DynamicLaw update: clock' in issue.message
    assert 'nested system' in issue.fix


def test_law_of_a_class_with_no_form_names_its_class():
    """Test that a law of a class with no form raises the unregistered law error, not a mix of laws."""
    decay = _rule('decay', lambda s: [DecayLaw(s.get_value('rabbits.n'), -s.get_value('rabbits.n'))])
    system = System(
        components=[StockElement('rabbits'), CounterElement('clock'), decay, _tick('tick', 'clock')],
    )
    (issue,) = PassCompiler().prepare(system).report_.errors
    assert (issue.code, issue.error) == ('law-unregistered', UnregisteredLawError)
    with pytest.raises(UnregisteredLawError, match=r'rabbits: The law class DecayLaw has no form'):
        PassCompiler().prepare(system).apply()


def test_mixed_laws_in_nested_systems_are_valid():
    """Test that rates and updates in sibling nested systems validate as coupled partitions."""
    system = System(
        components=[
            System(
                'meadow',
                components=[StockElement('rabbits'), GrowthInteraction('growth', target='rabbits')],
            ),
            System('clock', components=[CounterElement('counter'), _tick('tick', 'counter')]),
        ],
    )
    assert PassCompiler().prepare(system).report_.ok


def test_validate_control_outside_bounds():
    """Test that a control starting outside its bounds is one error at the control, naming its bounds."""
    system = System(components=[PlantElement('plant', u=2.0), _plant()])
    (issue,) = PassCompiler(solver=OptimalControlSolver(method='pontryagin')).prepare(system).report_.errors
    assert issue.path == 'plant.u'
    assert issue.code == 'constant-bounds'
    assert re.search(r'\(0(\.0)?, 1(\.0)?\)', issue.fix)


def test_validate_controls_with_an_optimal_control_solver():
    """Test that a system with bounded controls is valid for an optimal control solver."""
    system = System(components=[PlantElement('plant'), _plant()])
    assert PassCompiler(solver=OptimalControlSolver(method='pontryagin')).prepare(system).report_.ok


def test_validate_noise_with_an_optimal_control_solver():
    """Test that a system with a noise law validated with Pontryagin reports that the solver lacks noise laws."""
    system = System(components=[PlantElement('plant'), _plant(noisy=True)])
    issues = PassCompiler(solver=OptimalControlSolver(method='pontryagin')).prepare(system).report_.errors
    issue = next(issue for issue in issues if issue.code == 'solver-unsupported')
    assert "OptimalControlSolver(method='pontryagin') does not fit the law forms noise" in issue.message


class SpinElement(Element):
    """Spins at the sites of a space, at the temperature `T`."""

    def __init__(
        self,
        label: str,
        *,
        spin: int = 1,
        T: float = 2.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.spin = spin
        self.T = T


def _ferromagnet(label: str = 'ferromagnet') -> Interaction:
    """Return the ferromagnetic energy of a spin and its neighbours along the edges of a Cayley graph."""

    def laws(s):
        """Return the energy over the temperature."""
        spin = s.get_value('spins.spin')
        energy = -spin * neighbors(s.get_value('spins.other').spin)
        return [StaticLaw(objective=energy / s.get_value('spins.T'), over=spin)]

    return _rule(label, laws)


def test_group_space_reports_the_checkerboard_schedule():
    """Test that a sample with the checkerboard schedule on a group space is one issue naming the other schedules."""
    space = NetworkSpace(_free_group_ball(2, 2))
    system = System(components=[SpinElement('spins', space=space), _ferromagnet()])
    solver = MetropolisSolver(rule='glauber', moves={'spins.spin': 'flip'}, schedule='checkerboard')
    report = PassCompiler(solver=solver).prepare(system).report_
    (issue,) = [issue for issue in report.issues if issue.code == 'schedule-unsupported']
    assert issue.path == 'ferromagnet'
    assert "'synchronous'" in issue.fix
    assert "'random-sequential'" in issue.fix


def test_group_space_draws_an_image_member_as_the_group_space():
    """Test that a member drawn as an image is drawn as the Cayley graph of a group space, with no visual issue."""

    class ImageSpinElement(SpinElement):
        """Spin drawn as an image."""

        _visual = ('image', {})

    space = NetworkSpace(_free_group_ball(2, 2))
    compiler = PassCompiler().prepare(System(components=[ImageSpinElement('spins', space=space)]))
    assert not [issue for issue in compiler.report_.issues if 'visual' in issue.code]
    assert compiler.apply().problem_.elements[0].visual[0] == 'sites'


def test_group_space_reports_a_ball_above_the_site_limit():
    """Test that a ball of the free group of rank 3 with more sites than the limit is reported."""
    space = FreeGroupBallSpace(3, ball=12, max_sites=100)
    issues = PassCompiler().prepare(System(space=space)).report_.issues
    assert [issue.code for issue in issues] == ['space-too-large']
    assert 'more than 100 sites' in issues[0].message


def test_lattice_with_a_bad_boundary_is_reported():
    """Test that a lattice whose boundary is not supported is a space-invalid error that lists the boundaries."""
    space = LatticeSpace((4, 4), boundary='spherical')
    (issue,) = PassCompiler().prepare(System(components=[StockElement('rabbits')], space=space)).report_.errors
    assert issue.code == 'space-invalid'
    assert "'spherical'" in issue.message
    assert 'periodic, fixed, reflecting' in issue.message


def test_invalid_space_among_other_errors_is_reported():
    """Test that an invalid lattice and an unbound role are both reported.

    Compiling raises the validation error.
    """
    system = System(
        components=[StockElement('rabbits'), GrowthInteraction('growth', target='hares')],
        space=LatticeSpace((4, 4), boundary='spherical'),
    )
    assert {issue.code for issue in PassCompiler().prepare(system).report_.errors} == {'space-invalid', 'role'}
    with pytest.raises(ValidationError, match='space-invalid'):
        PassCompiler().prepare(system).apply()


def test_validation_keeps_the_planned_compilation():
    """Test that validation returns the compilation state planned once, which holds the nodes and the plan."""
    system = System(components=[StockElement('rabbits'), GrowthInteraction('growth', target='rabbits')])
    compilation = PassCompiler().prepare(system).compilation_
    assert [node.path for node in compilation.nodes] == ['rabbits', 'growth']
    assert [partition.name for partition in compilation.plan[0]] == [system.label]


def test_validate_reports_mixed_conventions():
    """Test that laws of different conventions on one process are reported with both laws and the process."""
    report = PassCompiler().prepare(pair_system(conventions=('ito', 'stratonovich'))).report_
    (issue,) = [issue for issue in report.issues if issue.code == 'noise-convention-mixed']
    assert 'ito DynamicLaw noise of noise' in issue.message
    assert 'stratonovich DynamicLaw noise of noise' in issue.message
    assert "'common'" in issue.message
    assert 'one convention' in issue.fix


def test_validate_reports_correction_out_of_scope():
    """Test that a Stratonovich law reading a state another component drives on its process is reported."""
    system = System(
        components=[
            HoldingElement('a'),
            HoldingElement('b', n=1.0),
            CoupledInteraction('coupled', target='a', other='b', noise=('market', 1, None)),
            SingleInteraction('single', target='b', noise=('market', 1, None)),
        ],
    )
    report = PassCompiler().prepare(system).report_
    (issue,) = [issue for issue in report.issues if issue.code == 'noise-correction-scope']
    assert 'DynamicLaw noise of coupled' in issue.message
    assert 'DynamicLaw noise of single' in issue.message
    assert 'Itô' in issue.fix


def test_validate_reports_invalid_covariance():
    """Test that a covariance with a negative eigenvalue is reported with the element and the eigenvalue."""
    (issue,) = PassCompiler().prepare(_correlated([[1.0, 2.0], [2.0, 1.0]])).report_.issues
    assert issue.code == 'wiener-covariance'
    assert issue.path == 'market'
    assert '-1' in issue.message


@pytest.mark.parametrize(
    'covariance',
    [[[1.0, 0.0, 0.0]], [[1.0, 0.5], [0.0, 1.0]]],
)
def test_validate_reports_covariance_shape_and_symmetry(covariance):
    """Test that a covariance that is not square of the dimension or not symmetric is reported."""
    report = PassCompiler().prepare(_correlated(covariance)).report_
    assert [issue.code for issue in report.issues] == ['wiener-covariance']


def test_validate_reports_handle_as_value():
    """Test that a Wiener handle used inside a rate law is reported with the law."""
    system = System(
        components=[HoldingElement('a'), MisuseInteraction('misuse', target='a', noise=('market', 1, None))],
    )
    report = PassCompiler().prepare(system).report_
    (issue,) = [issue for issue in report.issues if issue.code == 'wiener-handle']
    assert 'DynamicLaw rate of misuse' in issue.message
    assert 'only the process of a noise law' in issue.message


def test_validate_reports_milstein_with_shared_process():
    """Test that Milstein with a shared process gives one error that names the law and suggests other solvers."""
    report = PassCompiler(solver=SDESolver(method='milstein')).prepare(pair_system()).report_
    (issue,) = report.issues
    assert issue.code == 'solver-unsupported'
    assert 'noise shared' in issue.message
    assert "SDESolver(method='milstein')" in issue.message


@pytest.mark.extra('physics-particles')
def test_validate_reports_lammps_with_shared_process():
    """Test that the LAMMPS backend with a shared process is reported with the backends that support it."""
    issues = PassCompiler(solver=LammpsSolver()).prepare(pair_system()).report_.issues
    (issue,) = [issue for issue in issues if issue.code == 'solver-unsupported']
    assert 'noise shared' in issue.message
    assert 'LammpsSolver' in issue.message


def test_validate_accepts_correlated_noise_with_automatic_solver():
    """Test that the automatic SDE solver declares correlated noise, so validation accepts it."""
    assert PassCompiler().prepare(_correlated([[1.0, 0.5], [0.5, 1.0]])).report_.ok
    assert NoiseKind.CORRELATED in DEFAULT_SOLVERS[FormKind.SDE]().get_tags().solver_tags.noise


def test_observable_among_the_laws_is_rejected():
    """Test that an observable among the laws is an error that names the component and the laws it takes."""
    mixed = _rule(
        'mixed',
        lambda s: [
            DynamicLaw(target=s.get_value('tank.a'), rate=-s.get_value('tank.a')),
            Observable('level', s.get_value('tank.a')),
        ],
    )
    system = System(components=[Element('tank', constants={'a': 1.0}), mixed])
    (issue,) = PassCompiler().prepare(system).report_.errors
    assert issue.path == 'mixed'
    assert 'of mixed must be a list of laws' in issue.message
    with pytest.raises(ValidationError, match='mixed'):
        PassCompiler().prepare(system).apply()


def test_neighbor_interaction_without_neighbours_takes_no_laws_per_edge():
    """Test that an interaction over neighbours of members on no lattice or network binds but has no laws per edge."""
    assert _bindings(_spread(), None) == []
    nodes = NodeElement('nodes', x=np.zeros(4), n_members=4)
    system = System(components=[nodes, _spread()])
    with pytest.raises(ValidationError, match='laws per edge'):
        PassCompiler().prepare(system).apply()


def test_neighbor_interaction_on_a_missing_layer_is_reported():
    """Test that an interaction over neighbours on a layer the network does not have names the layers it has."""
    (issue,) = _bindings(_spread('work'), NetworkSpace(nx.cycle_graph(4)))
    assert "the layer 'work'" in issue.message
    assert "layers={'work': ...}" in issue.fix


def test_neighbor_interaction_on_a_network_is_valid():
    """Test that an interaction over neighbours of members on a network has no binding issue."""
    assert _bindings(_spread(), NetworkSpace(nx.cycle_graph(4))) == []


def test_hyperedge_interaction_without_hyperedges_is_reported():
    """Test that an interaction over hyperedges of members on a network without hyperedges is reported."""
    (issue,) = _bindings(_consensus(), NetworkSpace(nx.cycle_graph(4)))
    assert 'a network space with hyperedges' in issue.message


def test_hyperedge_interaction_on_hyperedges_is_valid():
    """Test that an interaction over hyperedges of members on a network with hyperedges has no binding issue."""
    space = NetworkSpace(nx.cycle_graph(4), hyperedges=[(0, 1, 2), (1, 3)])
    assert _bindings(_consensus(), space) == []


def test_validate_shaped_constant_on_an_element():
    """Test that a constant shaped by a role bound to a single element is one issue at the constant."""
    report = PassCompiler().prepare(_weighted(np.ones((4, 2)), [1.0, 2.0], source='single')).report_
    (issue,) = report.errors
    assert (issue.code, issue.path) == ('constant-shape', 'input')
    assert 'input.W' in issue.message
    assert 'group' in issue.fix


def test_role_element_reports_a_missing_state_a_role_declares():
    """Test that a read of a value the element lacks is reported with its path, role, value, and fix."""
    growth = _rule('growth', lambda s: [DynamicLaw(target=s.get_value('tank.n'), rate=1.0)])
    issues = _role_issues(System(components=[TankElement('tank'), growth]))
    assert len(issues) == 1
    assert issues[0].path == 'growth'
    assert "'tank.n'" in issues[0].message
    assert 'level' in issues[0].message
    assert 'get_requirements()' in issues[0].fix


def test_role_element_reports_a_missing_state_no_role_declares():
    """Test that an undeclared read of a missing state gets the same issue.

    No `AttributeError` reaches the user.
    """
    system = System(components=[TankElement('tank'), _reading()])
    issues = _role_issues(system)
    assert len(issues) == 1
    assert "'tank.n'" in issues[0].message
    assert 'level' in issues[0].message
    assert "`Element('tank', states={'n': 0.0}, constants={'level': 1.0})`" in issues[0].fix
    with pytest.raises(RoleElementError, match=r"'tank.n'.*\[role-element\]"):
        PassCompiler().prepare(system).apply()


class FillInteraction(Interaction):
    """Inflow into the value `S` of its target."""

    def __init__(self, label: str, *, target: str = 'tank') -> None:
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the inflow as the law."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.target}.S'), rate=1.0)]


def test_role_element_fix_names_the_element_and_the_missing_value():
    """Test that the fix of a missing value shows the element with its values and the missing one."""
    issues = _role_issues(System(components=[Element('tank', constants={'level': 1.0}), FillInteraction('fill')]))
    assert len(issues) == 1
    assert 'tank' in issues[0].fix
    assert "`Element('tank', states={'S': 0.0}, constants={'level': 1.0})`" in issues[0].fix


def test_role_element_fix_is_the_same_from_the_census_and_the_requirements():
    """Test that a missing value found by the census of the laws gets the fix the declared requirements give."""
    system = System(components=[Element('tank', constants={'level': 1.0}), FillInteraction('fill')])
    failure = RoleElementError('The laws of fill read tank.S.', element='tank', missing='S')
    fix = PassCompiler._get_failure_fix(failure, PassCompiler().prepare(system).nodes_)
    assert fix == ('role-element', _role_issues(system)[0].fix)


def test_role_element_names_a_variadic_role():
    """Test that a missing state of an element of a variadic role names this role."""

    class ReadingSourcesInteraction(Interaction):
        """Interaction that reads a value of the elements of a variadic role."""

        def __init__(self, label: str, *, target: str, sources: tuple[str, ...]) -> None:
            super().__init__(label)
            self.target = target
            self.sources = sources

        def _prepare(self, context: SimpleNamespace) -> None:
            """Set a rate of the target that reads the value `missing` of its first source."""
            super()._prepare(context)
            self.laws_ = [
                DynamicLaw(
                    target=context.get_value(f'{self.target}.x'),
                    rate=context.get_value(f'{self.sources[0]}.missing'),
                ),
            ]

    system = System(
        components=[
            Element('first', constants={'x': 1.0}),
            TankElement('tank'),
            ReadingSourcesInteraction('read', target='first', sources=('tank',)),
        ],
    )
    issues = _role_issues(system)
    assert len(issues) == 1
    assert "'sources'" in issues[0].message
    assert "'missing'" in issues[0].message


def test_role_element_comes_with_the_other_problems():
    """Test that a role issue is one problem of the report, next to a problem of another component."""
    system = System(
        components=[
            TankElement('tank'),
            _reading(),
            _rule('growth', lambda s: [DynamicLaw(target=s.get_value('tank.n'), rate=1.0)]),
            _rule('unbound', lambda s: [DynamicLaw(target=s.get_value('nowhere.n'), rate=1.0)]),
        ],
    )
    issues = PassCompiler().prepare(system).report_.issues
    assert {issue.path for issue in issues if issue.code == 'role-element'} == {'read', 'growth'}
    assert any(issue.path == 'unbound' and issue.code == 'label' for issue in issues)


def test_role_element_keeps_a_missing_name_of_the_namespace():
    """Test that reading a name the namespace itself lacks is a label error, not a state of a role."""
    wrong = _rule('read', lambda s: [DynamicLaw(target=s.get_value('tank.level'), rate=s.get_value('undeclared'))])
    system = System(components=[TankElement('tank'), wrong])
    (issue,) = PassCompiler().prepare(system).report_.issues
    assert issue.error is LabelError
    assert "'undeclared', which is neither a constant, a label argument" in issue.message


@pytest.mark.parametrize('error', [ValueError('own error'), AttributeError('own error'), KeyError('own error')])
def test_role_element_keeps_the_other_errors_of_a_law(error):
    """Test that an error of a law that is not a missing attribute of a role reaches the user unchanged."""

    def failing(s):
        """Raise the error of the test."""
        raise error

    system = System(components=[TankElement('tank'), _rule('read', failing)])
    with pytest.raises(type(error), match='own error') as caught:
        PassCompiler().prepare(system)
    assert caught.value is error


def test_role_element_leaves_a_valid_binding_alone():
    """Test that an element that carries what a role reads reports no role issue."""
    growth = _rule('growth', lambda s: [DynamicLaw(target=s.get_value('tank.level'), rate=1.0)])
    assert _role_issues(System(components=[TankElement('tank'), growth])) == []


def test_role_element_reports_a_state_that_a_function_reads():
    """Test that a function that sets the laws and reads a missing state gets the same issue."""
    growth = _rule('growth', lambda s: [DynamicLaw(target=s.get_value('tank.level'), rate=s.get_value('tank.missing'))])
    issues = _role_issues(System(components=[TankElement('tank'), growth]))
    assert len(issues) == 1
    assert "'tank.missing'" in issues[0].message


def _hypergraph_variance() -> System:
    """Return nodes whose rate is the variance over the members of their hyperedges, which no hyperedge writes out."""
    space = NetworkSpace(nx.complete_graph(4), hyperedges=[(0, 1, 2), (1, 2, 3)])
    rule = Interaction(
        'spread',
        space=space.get_cells('hyperedges'),
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('nodes.x', at='member'),
                rate=reduction(
                    s.get_value('nodes.x', at='members'),
                    kind='var',
                    over=s.get_value('nodes', at='members'),
                ),
            ),
        ],
    )
    return System(components=[Element('nodes', constants={'x': np.zeros(4)}, space=space), rule])


def test_compiler_reports_the_failure_of_the_probe_in_place_of_the_later_one():
    """Test that a component that fails while its states are inferred is reported with that first failure."""
    report = PassCompiler().prepare(_hypergraph_variance()).report_
    assert [issue.path for issue in report.issues] == ['spread']
    assert 'total, mean, count, maximum, or minimum' in report.issues[0].message


def _pond():
    """Return the algae of Lindenmayer as a system of one word, whose length is a Fibonacci number."""
    return System('pond', components=[WordElement('algae', axiom='A', productions=ALGAE_PRODUCTIONS)])


@pytest.mark.parametrize(
    ('laws', 'expected'),
    [
        (lambda s: [DynamicLaw(target=s.get_value('probe.y'), rate=-s.get_value('probe.y'))], np.exp(-np.arange(5.0))),
        (lambda s: [DynamicLaw(target=s.get_value('probe.y'), update=s.get_value('probe.y') + 1)], np.arange(1.0, 6.0)),
    ],
)
def test_nested_rewriting_system_runs_as_a_partition_of_its_own(laws, expected):
    """Test that a system of words nested beside a continuous or a discrete element keeps its own time and solver."""
    rule = Interaction('change', laws=laws)
    system = System(components=[Element('probe', states={'y': 1.0}), rule, _pond()])
    trajectory = system.prepare().simulate(horizon=np.arange(5.0))
    assert trajectory.get_values('pond/algae.size').tolist() == [1.0, 2.0, 3.0, 5.0, 8.0]
    np.testing.assert_allclose(trajectory.get_values('probe.y'), expected, rtol=1e-5)


def test_pass_compiler_compiles_a_system_of_words_by_the_compiler_its_words_name():
    """Test that the pass compiler hands a system of words to the rewriting compiler and keeps its partitions apart."""
    alone = PassCompiler().prepare(_pond()).apply().problem_
    assert str(alone.form) == 'rewriting system'
    decay = Interaction(
        'decay',
        laws=lambda s: [DynamicLaw(target=s.get_value('probe.y'), rate=-s.get_value('probe.y'))],
    )
    beside = System(components=[Element('probe', states={'y': 1.0}), decay, _pond()])
    problem = PassCompiler().prepare(beside).apply().problem_
    assert problem.form == FormKind.COUPLED
    assert [partition.name for partition in problem.partitions] == ['system', 'pond']
    assert problem.states.names == ['probe.y', 'pond/algae.A', 'pond/algae.B', 'pond/algae.size']


@pytest.mark.parametrize(
    ('laws', 'code', 'path'),
    [
        (
            lambda s: [
                DynamicLaw(target=s.get_value('plant.x'), update=s.get_value('plant.x') + s.get_value('plant.u')),
                StaticLaw(
                    objective=integral(s.get_value('plant.x') ** 2 + s.get_value('plant.u') ** 2),
                    over=[s.get_value('plant.u')],
                ),
            ],
            'run-objective-time',
            'system',
        ),
        (
            lambda s: [
                DynamicLaw(target=s.get_value('plant.x'), rate=s.get_value('plant.u')),
                DynamicLaw(target=s.get_value('plant.u'), rate=-s.get_value('plant.u')),
                StaticLaw(
                    objective=integral(s.get_value('plant.x') ** 2 + s.get_value('plant.u') ** 2),
                    over=[s.get_value('plant.u')],
                ),
            ],
            'run-control-changed',
            'plant.u',
        ),
    ],
)
def test_validation_reports_a_run_objective_in_discrete_time_or_over_a_changed_value(laws, code, path):
    """Test that a run objective needs continuous time and controls that no dynamic law changes."""
    control = Interaction('control', laws=laws)
    system = System(components=[Element('plant', states={'u': 0.0, 'x': 1.0}), control])
    (issue,) = PassCompiler().prepare(system).report_.errors
    assert (issue.code, issue.path) == (code, path)


def test_validation_reports_coupled_objectives_as_a_game():
    """Test that two firms each minimising a cost over their own output that reads the other output form a game."""

    def market(s):
        price = 10 - s.get_value('one.q') - s.get_value('two.q')
        return [
            StaticLaw(objective=-(price - 1) * s.get_value('one.q'), over=[s.get_value('one.q')], label='firm_a'),
            StaticLaw(objective=-(price - 1) * s.get_value('two.q'), over=[s.get_value('two.q')], label='firm_b'),
        ]

    firms = [Element('one', states={'q': 1.0}), Element('two', states={'q': 1.0})]
    system = System(components=[*firms, Interaction('market', laws=market)])
    (issue,) = PassCompiler().prepare(system).report_.errors
    assert issue.code == 'game-unsolved'
    assert 'firm_a, firm_b' in issue.message


def test_uncoupled_objectives_stay_separate_linear_programs():
    """Test that two cells each maximising their own value under their own bound run as two linear programs."""

    def cell(label, bound):
        def laws(s):
            x = s.get_value(f'{label}.x')
            return [
                StaticLaw(objective=-x, over=[x]),
                StaticLaw(constraint=x <= bound, over=[x]),
                StaticLaw(constraint=x >= 0, over=[x]),
            ]

        return laws

    cells = [
        Interaction('first', laws=cell('one', 2)),
        Interaction('second', laws=cell('two', 3)),
    ]
    elements = [Element('one', states={'x': 0.0}), Element('two', states={'x': 0.0})]
    system = System(components=[*elements, *cells])
    assert not PassCompiler().prepare(system).report_.issues
    trajectory = system.prepare().simulate(horizon=1.0)
    assert len(trajectory.problem.programs) == 2
    assert (trajectory.get_values('one.x')[-1], trajectory.get_values('two.x')[-1]) == (2.0, 3.0)
