"""Test the `_base` module of `skcomplex.components.interactions`."""

from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import pytest
from sage.all__sagemath_symbolics import I, function, oo, sqrt, var
from sage.sets.real_set import RealSet

from skcomplex.components import interactions
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.terms import BaseTerm, RateTerm
from skcomplex.components.laws.utils import clip, reduction
from skcomplex.components.spaces import ContinuousSpace, LatticeSpace, Neighborhood
from skcomplex.components.types import AgentViewProtocol, SystemViewProtocol
from skcomplex.engine.backends import NumbaBackend, NumpyBackend
from skcomplex.engine.solvers import RungeKuttaSolver, SymplecticSolver
from skcomplex.errors import ConstantShapeError, LabelError, RoleError, SpaceError, ValidationError
from skcomplex.systems import Element, Interaction, System
from skcomplex.types import Call, Role, WienerProcess

from ...conftest import _horizon
from .conftest import ConversionInteraction, DescentInteraction, VoteInteraction

RENAMED = {
    'vote': (
        VoteInteraction,
        lambda role: {'state': 's', 'options': (0.0, 1.0), 'utility': lambda n, option: option},
        True,
    ),
}
AGENTS = {
    'vote': (
        VoteInteraction,
        {'state': 's', 'options': (0.0, 1.0), 'utility': lambda agent, system, option: option},
    ),
}
AGENT_ALIASES = {
    'vote-intensity': ('vote', 'intensity', 2.0),
    'vote-activity': ('vote', 'activity', 0.5),
}
SYMBOLIC_ALIASES = {
    'vote-intensity': (VoteInteraction, 'intensity', 2.0, RENAMED['vote'][1]('target'), True),
    'vote-activity': (VoteInteraction, 'activity', 0.5, RENAMED['vote'][1]('target'), True),
}
GRID_ONLY = {
    'step': (VoteInteraction('walk', target='agents', step='neighbor'), 'step'),
    'candidates': (VoteInteraction('market', target='agents', candidates='neighbors'), 'candidates'),
}
CUSTOM_VARIANTS = {
    'vote rule': lambda variant: VoteInteraction(
        'vote',
        target='members',
        state='s',
        options=(0, 1),
        utility=lambda s, o: o,
        rule=variant,
    ),
}


class GrowthInteraction(BaseInteraction):
    """Interaction with a role and a constant."""

    def __init__(self, label, target: Role, r: float = 1.0):
        super().__init__(label)
        self.target = target
        self.r = r

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set no laws on a namespace."""
        super()._prepare(context)
        self.laws_: list[BaseTerm] = []


def _get_fixed(interaction):
    """Return a subclass of a general interaction that declares no constant, so it reads its attributes."""

    class FixedInteraction(interaction):
        """Interaction that declares no constant."""

        def __init__(self, label, *, target: Role, **arguments):
            super().__init__(label, target=target, **arguments)

    return FixedInteraction


def _get_aliased(interaction):
    """Return a subclass of a general interaction that reads one constant under the constant `alias`."""

    class AliasInteraction(interaction):
        """Interaction that reads a renamed constant as `alias`."""

        def __init__(
            self,
            label,
            *,
            target: Role,
            renamed: str,
            alias: float,
            **arguments,
        ):
            super().__init__(label, target=target, **arguments)
            self.renamed = renamed
            self.alias = alias

        def _get_constant(self, name):
            """Return `alias` for the renamed constant."""
            return 'alias' if name == self.renamed else name

    return AliasInteraction


def _run_agents(interaction):
    """Return the final values of the state `s` of four agents on a lattice driven by an agent form."""
    values = {'s': np.array([0.0, 1.0, 0.0, 1.0]), 'x': [0, 0, 1, 1], 'y': [0, 1, 0, 1]}
    agents = Element('nodes', states=values, constants={'n_members': 4}, space=LatticeSpace((2, 2)))
    system = System(components=[agents, interaction], random_state=0).prepare()
    return system.simulate(horizon=5).get_agents('nodes', 5).values['s']


def _get_renamed(interaction):
    """Return a subclass of a general interaction that binds its target as `stock` and declares no constant."""

    class StockInteraction(interaction):
        """Interaction that binds its target as `stock`."""

        def __init__(self, label, *, stock: Role, **arguments):
            super().__init__(label, target=stock, **arguments)
            self.stock = stock

        def _get_role(self, role):
            """Return `stock` for the target."""
            return {'target': 'stock'}.get(role, role)

    return StockInteraction


def _run_nodes(interaction):
    """Return the trajectory of the state `s` of four lattice nodes driven by an interaction in discrete time."""
    nodes = Element('nodes', states={'s': np.array([0.0, 1.0, 0.0, 1.0])}, space=LatticeSpace((2, 2)))
    system = System(components=[nodes, interaction], random_state=0).prepare()
    return system.simulate(horizon=np.arange(6.0)).get_values('nodes.s')


def test_interaction_stores_its_roles_and_constants():
    """Test that an interaction stores its arguments, which scikit-learn lists."""
    assert GrowthInteraction('growth', target='rabbits', r=0.5).get_params() == {
        'label': 'growth',
        'r': 0.5,
        'target': 'rabbits',
    }


class CheckedDecayInteraction(Interaction):
    """Decay `x' = -k x` that rejects a negative rate and reads its namespace without testing it."""

    def __init__(self, label: str, *, target: Role = 'ball', k: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.k = k

    def _check(self) -> None:
        """Raise an error for a negative rate."""
        super()._check()
        if self.k < 0:
            error_msg = f'The rate of {self.label!r} is negative.'
            raise ValidationError(error_msg)

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the decay of the target."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.x'),
                rate=-context.get_value('k') * context.get_value(f'{self.target}.x'),
            ),
        ]


def test_prepare_checks_arguments_on_every_context_and_learns_laws_on_a_namespace():
    """Test that `prepare` checks the arguments always and reaches `_prepare` only with a namespace."""
    x = var('x')
    namespace = SimpleNamespace(target=SimpleNamespace(x=x), t=var('t'), k=2.0)
    assert not hasattr(CheckedDecayInteraction('decay')._prepare_in(), 'laws_')
    assert not hasattr(CheckedDecayInteraction('decay')._prepare_in(LatticeSpace((2,))), 'laws_')
    assert [law.rate for law in CheckedDecayInteraction('decay')._prepare_in(namespace).laws_] == [-2.0 * x]
    for context in (None, LatticeSpace((2,)), namespace):
        with pytest.raises(ValidationError, match='negative'):
            CheckedDecayInteraction('decay', k=-1.0)._prepare_in(context)


def test_interaction_prepares_into_itself():
    """Test that a checked interaction has nothing to prepare and sets its laws when prepared on a namespace."""
    growth = GrowthInteraction('growth', target='rabbits')
    assert growth._prepare_in() is growth
    assert growth._prepare_in(SimpleNamespace()).laws_ == []


@pytest.mark.parametrize('name', RENAMED)
def test_get_member_reads_a_renamed_target_in_the_symbolic_form(name):
    """Test that a subclass that binds its target as `stock` and fixes its constants gives the plain trajectory."""
    interaction, arguments, _ = RENAMED[name]
    plain = _run_nodes(interaction(name, target='nodes', **arguments('target')))
    renamed = _run_nodes(_get_renamed(interaction)(name, stock='nodes', **arguments('stock')))
    np.testing.assert_allclose(renamed, plain)


@pytest.mark.parametrize('name', AGENTS)
def test_get_constant_value_reads_the_attributes_of_undeclared_constants(name):
    """Test that the agent form of a subclass that declares no constant runs as the plain interaction."""
    interaction, arguments = AGENTS[name]
    plain = _run_agents(interaction(name, target='nodes', schedule='synchronous', **arguments))
    fixed = _run_agents(_get_fixed(interaction)(name, target='nodes', schedule='synchronous', **arguments))
    np.testing.assert_array_equal(fixed, plain)


@pytest.mark.parametrize('case', AGENT_ALIASES)
def test_get_constant_value_reads_a_renamed_constant_in_the_agent_form(case):
    """Test that the agent form of a subclass that reads a constant as `alias` runs as the plain interaction."""
    name, constant, value = AGENT_ALIASES[case]
    interaction, arguments = AGENTS[name]
    plain = _run_agents(interaction(name, target='nodes', schedule='synchronous', **{**arguments, constant: value}))
    aliased = _get_aliased(interaction)(
        name,
        target='nodes',
        schedule='synchronous',
        renamed=constant,
        alias=value,
        **arguments,
    )
    np.testing.assert_array_equal(_run_agents(aliased), plain)


@pytest.mark.parametrize('case', SYMBOLIC_ALIASES)
def test_get_constant_symbol_reads_a_renamed_constant_in_the_symbolic_form(case):
    """Test that the symbolic form of a subclass that reads a constant as `alias` gives the plain trajectory."""
    interaction, constant, value, arguments, _ = SYMBOLIC_ALIASES[case]
    plain = _run_nodes(interaction(case, target='nodes', **{**arguments, constant: value}))
    aliased = _get_aliased(interaction)(case, target='nodes', renamed=constant, alias=value, **arguments)
    np.testing.assert_allclose(_run_nodes(aliased), plain)


@pytest.mark.parametrize('case', list(GRID_ONLY))
def test_prepare_rejects_grid_variants_in_a_continuous_space(case):
    """Test that a variant of cells or nodes raises an error naming its alternative in a continuous space."""
    interaction, name = GRID_ONLY[case]
    with pytest.raises(SpaceError, match=rf'The {name} .* needs the cells of a grid .* Use '):
        interaction._prepare_in(ContinuousSpace(extent=(5.0, 5.0)))
    interaction._prepare_in(LatticeSpace((5, 5)))


@dataclass(frozen=True)
class FixedVariant:
    """Variant a subclass defines, holding the value its dispatch method returns."""

    value: float = 1.0


@pytest.mark.parametrize('case', list(CUSTOM_VARIANTS))
def test_check_accepts_a_dataclass_for_a_variant_and_rejects_an_unknown_name(case):
    """Test that a variant takes a frozen dataclass a subclass defines, and an unknown name lists the named values."""
    assert CUSTOM_VARIANTS[case](FixedVariant())._prepare_in() is not None
    match = r'Unknown .* Use one of .*, or a frozen dataclass that a subclass handles\.'
    with pytest.raises(ValidationError, match=match):
        CUSTOM_VARIANTS[case]('unknown')._prepare_in()


class FixedVoteInteraction(VoteInteraction):
    """Vote that takes the value of a `FixedVariant` rule, a variant its dispatch method adds."""

    def _draw_agent(self, agent: AgentViewProtocol, system: SystemViewProtocol, intensity: float) -> float:
        """Return the value of a `FixedVariant` rule, or the option the parent draws by its named rule."""
        if isinstance(self.rule, FixedVariant):
            return self.rule.value
        return super()._draw_agent(agent, system, intensity)


def test_dispatch_method_of_a_subclass_runs_its_dataclass_variant():
    """Test that a vote subclass whose dispatch method handles a dataclass rule sets every agent to its value."""
    group = Element('members', states={'s': np.zeros(3)}, constants={'n_members': 3})
    vote = FixedVoteInteraction(
        'vote',
        target='members',
        state='s',
        options=(0, 1, 2),
        utility=print,
        rule=FixedVariant(2.0),
        schedule='synchronous',
    )
    trajectory = System(components=[group, vote], random_state=0).prepare().simulate(horizon=1)
    assert trajectory.get_agents('members', 1).values['s'].tolist() == [2.0, 2.0, 2.0]


def _run_variant(*interactions):
    """Run three members under interactions, on a lattice of three sites."""
    group = Element('nodes', states={'s': np.zeros(3)}, constants={'n_members': 3})
    system = System(components=[group, *list(interactions)], space=LatticeSpace((3,)), random_state=0)
    system.prepare().simulate(horizon=2)


def _vote(schedule: str | None) -> VoteInteraction:
    """Return a vote with an unhandled dataclass rule."""
    utility = (lambda namespace, option: option) if schedule is None else (lambda agent, system, option: option)
    return VoteInteraction(
        'vote',
        target='nodes',
        state='s',
        options=(0, 1),
        utility=utility,
        rule=FixedVariant(),
        schedule=schedule,
    )


UNHANDLED_VARIANTS = {
    'vote agent': (lambda: _run_variant(_vote('synchronous')), '_draw_agent'),
    'vote symbolic': (lambda: _run_variant(_vote(None)), '_draw_symbolic'),
}


@pytest.mark.parametrize('case', list(UNHANDLED_VARIANTS))
def test_dispatch_raises_for_a_dataclass_variant_without_an_override(case):
    """Test that a dataclass variant no subclass handles raises an error naming the method to override."""
    run, method = UNHANDLED_VARIANTS[case]
    with pytest.raises(ValidationError, match=f'method `{method}` runs it'):
        run()


def _interaction_classes() -> list[type[BaseInteraction]]:
    """Return the public interaction classes of the core."""
    named = [getattr(interactions, name) for name in interactions.__all__]
    return [item for item in named if isinstance(item, type) and issubclass(item, BaseInteraction)]


def test_get_requirements_reads_the_names_of_a_tuple_of_states():
    """Test that an argument typed `tuple[str, ...]` names the states its role reads, and a mapping names none."""
    gradient = DescentInteraction('flow', target='a', coordinates=('x', 'y'), potential=lambda s: 0.0)
    assert gradient.get_requirements().roles['target']['states'] == ('x', 'y')
    reaction = ConversionInteraction('r', target='a', reactants={'S': 1, ('b', 'n'): 1}, products={'P': 1})
    assert reaction.get_requirements().roles['target']['states'] == ()


def test_get_requirements_leaves_unknown_the_laws_a_subclass_sets():
    """Test that a subclass that sets its laws in `_prepare` without listing them lists none."""
    needs = PullInteraction('pull').get_requirements()
    assert needs.laws == ()
    assert PullInteraction('pull').get_tags().system_tags.time == frozenset()


def test_get_tags_accepts_any_space_when_a_law_does():
    """Test that an interaction whose laws run in any space states no space."""
    assert ConversionInteraction('decay', target='a', reactants={'x': 1}).get_tags().system_tags.space == frozenset()


def test_every_core_interaction_declares_its_roles():
    """Test that every role of every interaction of the core names the kinds of element it accepts."""
    found = _interaction_classes()
    assert {kind.__name__ for kind in found} == {name for name in interactions.__all__ if name.endswith('Interaction')}
    for kind in found:
        for name, declaration in kind('interaction').get_declarations().items():
            if declaration['kind'] == 'role' and not declaration['noise']:
                assert declaration['elements'], f'{kind.__name__}.{name}'


def test_every_core_interaction_with_laws_lists_them():
    """Test that every interaction of the core lists its laws, except the bases a subclass writes laws for."""
    bases = {BaseInteraction, Interaction}
    for kind in set(_interaction_classes()) - bases:
        assert kind._law_classes, kind.__name__


@pytest.mark.parametrize(
    ('interaction', 'laws', 'randomness'),
    [
        (ConversionInteraction('decay', target='a', reactants={'x': 1}), {'rate'}, 'deterministic'),
        (ConversionInteraction('decay', target='a', reactants={'x': 1}, mode='jump'), {'jump'}, 'stochastic'),
        (
            ConversionInteraction('decay', target='a', reactants={'x': 1}, mode='langevin'),
            {'rate', 'noise'},
            'stochastic',
        ),
    ],
)
def test_interaction_tags_follow_its_arguments(interaction, laws, randomness):
    """Test that the law kinds and the randomness of an interaction follow the arguments that choose its laws."""
    tags = interaction.get_tags().system_tags
    assert (tags.laws, tags.randomness) == (laws, randomness)


def test_interaction_tags_give_the_times_and_structure_of_the_chosen_laws():
    """Test that an interaction gives the times its chosen laws run in, and how they change the structure."""
    assert ConversionInteraction('decay', target='a', reactants={'x': 1}).get_tags().system_tags.time == {'continuous'}
    assert VoteInteraction('vote', target='a').get_tags().system_tags.time == {'discrete'}


def test_interaction_that_sets_unlisted_laws_has_unknown_law_kinds():
    """Test that a subclass that sets its laws without listing them leaves its law kinds and randomness unknown."""
    tags = PullInteraction('pull').get_tags().system_tags
    assert (tags.laws, tags.randomness) == (None, None)
    assert Interaction('free').get_tags().system_tags.laws is None


class PullInteraction(Interaction):
    """Interaction that learns a constant pull on its target when it is prepared."""

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'ball',
        g: float = 9.81,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.g = g

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the pull as the law of the interaction."""
        super()._prepare(context)
        x, t = context.get_value(f'{self.target}.x'), context.get_value('time')
        self.laws_ = [DynamicLaw(target=x.diff(t, 2), rate=-context.get_value('g'))]


def test_prepare_sets_laws_from_a_namespace():
    """Preparing an interaction on a namespace of states as functions of time sets its laws."""
    t, g = var('t g')
    x = function('x')(t)
    pull = PullInteraction('pull')._prepare_in(SimpleNamespace(target=SimpleNamespace(x=x), g=g, t=t))
    assert [(law.target, law.rate) for law in pull.laws_] == [(x.diff(t, 2), -g)]


def test_prepare_keeps_constants_symbolic_in_a_system():
    """The laws a system learns from an interaction read its constants as symbols."""
    system = System(components=[Element('ball', states={'x': 10.0}), PullInteraction('pull')]).prepare()
    assert system.equations_["ball.x'"] == '-pull.g'


def test_prepare_leaves_the_user_interaction_unchanged():
    """The engine prepares a clone of an interaction for every binding, so the object the user gave has no laws."""
    pull = PullInteraction('pull', target='bodies')
    bodies = Element('bodies', states={'x': [1.0, 2.0]}, constants={'n_members': 2})
    System(components=[bodies, pull]).prepare().simulate(horizon=_horizon(1, 0.5))
    assert not hasattr(pull, 'laws_')


class RuleInteraction(Interaction):
    """Interaction whose law is an update of the group of its target with a given value."""

    def __init__(self, label, *, target: Role, rule=None, bound=True):
        super().__init__(label)
        self.target = target
        self.rule = rule
        self.bound = bound

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the update of the bound group, or of a namespace no role binds."""
        super()._prepare(context)
        target = context.get_value(self.target) if self.bound else SimpleNamespace()
        self.laws_ = [DynamicLaw(target=target, update=self.rule, label='move')]


def _shift(agent, system):
    """Add one to the value of an agent."""
    agent.x += 1


@pytest.mark.parametrize('rule', [3.0, 'move'])
def test_rule_that_is_no_function_of_an_agent_and_the_system_raises(rule):
    """Test that the value of an update law of a group must be a function, whose signature goes unread."""
    interaction = RuleInteraction('shift', target='walkers', rule=rule)
    with pytest.raises(ValidationError, match='A rule is a function of one agent and the system'):
        interaction._get_laws_of(SimpleNamespace(target=SimpleNamespace(x=var('x'))))


def test_rule_on_a_namespace_no_role_binds_raises():
    """Test that an update law targets the group of a role, not a namespace of its own."""
    interaction = RuleInteraction('shift', target='walkers', rule=_shift, bound=False)
    with pytest.raises(ValidationError, match='which no role binds'):
        interaction._get_laws_of(SimpleNamespace(target=SimpleNamespace(x=var('x'))))


class DecayInteraction(Interaction):
    """Decay `x' = -k x` at a positive rate."""

    def __init__(self, label, *, target: Role = 'p', k: Annotated[float, RealSet.open(0, oo)] = 1.0):
        super().__init__(label)
        self.target = target
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        x, t = context.get_value(f'{self.target}.x'), context.get_value('time')
        self.laws_ = [DynamicLaw(target=x.diff(t), rate=-context.get_value('k') * x)]


def test_allowed_values_of_an_argument_come_from_annotated():
    """Test that `Annotated[float, RealSet.open(0, oo)]` gives the rate its domain, which a system checks."""
    assert DecayInteraction('decay').get_declarations()['k']['domain'] == RealSet.open(0, oo)
    system = System(components=[Element('p', constants={'x': 1.0}), DecayInteraction('decay', k=-1.0)])
    with pytest.raises(ValidationError, match=r'decay\.k'):
        system.prepare()


class HalvingInteraction(Interaction):
    """Update `x <- f(x)` through a function of the state."""

    def __init__(self, label, *, target: Role = 'p'):
        super().__init__(label)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_ = [DynamicLaw(target=x, update=Call(_halve, (x,)))]


def _halve(t, x):
    """Return half of a value."""
    return x / 2


def test_call_of_a_function_reads_the_states_of_its_arguments():
    """Test that the arguments of a `Call` in a law read the states, as the rest of the law does."""
    system = System(components=[Element('p', states={'x': 8.0}), HalvingInteraction('halve')]).prepare()
    assert system.simulate(horizon=np.arange(3.0)).get_values('p.x').tolist() == [8.0, 4.0, 2.0]


class TrapInteraction(Interaction):
    """Trap `x' = -k x` with one stiffness per axis, written before a label setting and a tuple setting."""

    def __init__(self, label, *, target: Role = 'bead', k=None, name='trap', axes=(0, 1)):
        super().__init__(label)
        self.target = target
        self.k = [1.0, 2.0] if k is None else k
        self.name = name
        self.axes = axes

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        x = context.get_value(f'{self.target}.x')
        self.laws_ = [DynamicLaw(target=x, rate=-context.get_value('k').pairwise_product(x))]


def test_list_argument_is_a_vector_constant_that_a_schedule_drives():
    """Test that a list of numbers is a vector constant of its length, which a schedule changes during a run."""
    declaration = TrapInteraction('trap').get_declarations()['k']
    assert declaration['kind'] == 'constant'
    assert declaration['vector']
    assert declaration['n_dim'] == 2
    bead = Element('bead', states={'x': [1.0, 1.0]})
    system = System(components=[bead, TrapInteraction('trap')]).prepare()
    assert system.constants_ == ('trap.k[0]', 'trap.k[1]')
    final = system.simulate(horizon=_horizon(1, 0.5)).get_values('bead.x')[-1]
    assert final == pytest.approx(np.exp([-1.0, -2.0]), rel=1e-4)
    driven = system.simulate(
        _horizon(1, 0.5),
        data={'trap.k[0]': (np.array([0.0]), np.array([3.0])), 'trap.k[1]': (np.array([0.0]), np.array([0.0]))},
    )
    assert driven.get_values('bead.x')[-1] == pytest.approx(np.exp([-3.0, 0.0]), rel=1e-4)


def test_matrix_argument_is_a_matrix_constant():
    """Test that a square matrix of numbers is a constant that laws read as a matrix."""
    rotation = np.array([[0.0, -1.0], [1.0, 0.0]])
    trap = TrapInteraction('trap', k=rotation)
    assert trap.get_declarations()['k']['tensor'] == 'full'
    assert trap.get_params()['k'] is rotation


class SpringInteraction(Interaction):
    """Spring `x'' = -k (x - a)` whose stiffness comes before its rest position."""

    def __init__(self, label, *, target: Role = 'p', k=1.0, a=0.0):
        super().__init__(label)
        self.target = target
        self.k = k
        self.a = a

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        x, t = context.get_value(f'{self.target}.x'), context.get_value('time')
        self.laws_ = [DynamicLaw(target=x.diff(t, 2), rate=-context.get_value('k') * (x - context.get_value('a')))]


def test_constants_of_an_interaction_keep_the_order_of_its_arguments():
    """Test that the constants come in the order of the arguments, not the alphabetical one."""
    system = System(components=[Element('p', states={'x': 1.0}), SpringInteraction('spring')]).prepare()
    assert system.constants_ == ('spring.k', 'spring.a')


def langevin(noise):
    """Return a damped particle whose velocity `x'` is driven by the given noise law."""

    def laws(s):
        x, t = s.get_value('p.x'), s.get_value('time')
        return [DynamicLaw(target=x.diff(t, 2), rate=-x.diff(t)), noise(x, t)]

    interaction = Interaction('kick', laws=laws)
    return System(components=[Element('p', states={'x': 0.0}), interaction]).prepare()


def test_noise_on_a_derivative_is_written_in_sage():
    """Test that `NoiseTerm(x.diff(t, 2), g)` drives the velocity `x'` as a noise on a velocity state `v` does."""
    sage = (
        langevin(lambda x, t: DynamicLaw(target=x.diff(t, 2), noise=0.5))
        .set_params(random_state=0)
        .prepare()
        .simulate(horizon=_horizon(1, 0.1))
    )

    def laws(s):
        x, v, t = s.get_value('p.x'), s.get_value('p.v'), s.get_value('time')
        return [
            DynamicLaw(target=x.diff(t), rate=v),
            DynamicLaw(target=v.diff(t), rate=-v),
            DynamicLaw(target=v.diff(t), noise=0.5),
        ]

    kick = Interaction('kick', laws=laws)
    first = System(components=[Element('p', states={'x': 0.0, 'v': 0.0}), kick], random_state=0).prepare()
    explicit = first.simulate(horizon=_horizon(1, 0.1))
    assert np.ptp(sage.get_values("p.x'")) > 0
    assert sage.get_values("p.x'") == pytest.approx(explicit.get_values('p.v'))


def test_noise_of_a_lower_order_names_the_derivative_to_write():
    """Test that a noise on `x` of a state of order 2 asks for `x.diff(t, 2)`."""
    with pytest.raises(ValidationError, match=r'x\.diff\(t, 2\)'):
        langevin(lambda x, t: DynamicLaw(target=x, noise=0.5))


class _SharedNoiseInteraction(Interaction):
    """Noise of one value driven by the Wiener processes it is given."""

    def __init__(self, label, *, target: Role, process: WienerProcess | None = None):
        super().__init__(label)
        self.target = target
        self.process = process

    def _prepare(self, context: SimpleNamespace) -> None:
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.x'),
                noise=1.0,
                noise_params={'process': context.get_value('process').dW},
            ),
        ]


def test_an_argument_holding_wiener_processes_binds_them():
    """Two interactions given the same processes share their increments."""
    market = ('market', 1, None)
    system = System(
        components=[
            Element('a', states={'x': 0.0}),
            Element('b', states={'x': 0.0}),
            _SharedNoiseInteraction('first', target='a', process=market),
            _SharedNoiseInteraction('second', target='b', process=market),
        ],
        random_state=0,
    )
    trajectory = system.prepare().simulate(horizon=_horizon(1, 0.1))
    assert np.ptp(trajectory.get_values('a.x')) > 0
    np.testing.assert_allclose(trajectory.get_values('a.x'), trajectory.get_values('b.x'))


def _get_delayed_decay(shift):
    """Return the run of a decay that reads its value a shift of time before."""
    decay = Interaction(
        'decay',
        laws=lambda s: [
            DynamicLaw(
                target=s.get_value('n.x').diff(s.get_value('time')),
                rate=-s.get_value('n.x')(t=s.get_value('time') - shift(s.get_value('n'))),
            ),
            DynamicLaw(target=s.get_value('n.tau').diff(s.get_value('time')), rate=-0.1 * s.get_value('n.tau')),
        ],
    )
    neuron = Element('n', states={'x': 1.0, 'tau': 0.5})
    system = System(components=[neuron, decay], solver=RungeKuttaSolver(dt=0.01)).prepare()
    return system, system.simulate(horizon=2.0).get_values('n.x')


def test_a_delay_that_reads_the_state_is_bounded_by_its_clip():
    """Test that a delay of the state clipped from below compiles, and runs as the fixed delay of its bound."""
    system, clipped = _get_delayed_decay(lambda target: clip(target.tau * target.x, low=0.6))
    assert 'where(n.tau*n.x < 0.6, 0.6, n.tau*n.x)' in system.equations_['n.x']
    _, fixed = _get_delayed_decay(lambda target: 0.6)
    np.testing.assert_allclose(clipped, fixed, rtol=1e-12)


def _get_rotated(target: Callable[[SimpleNamespace], object]) -> object:
    """Return the last value of a complex point whose derivative of an order is `i z`."""
    rotate = Interaction(
        'rotate',
        laws=lambda s: [DynamicLaw(target=target(s), rate=I * s.get_value('point.z'))],
    )
    system = System(components=[Element('point', states={'z': 1.0 + 0.0j}), rotate]).prepare()
    return system.simulate(horizon=1.0).get_values('point.z')[-1]


def test_rate_of_the_derivative_of_a_complex_state_is_its_rate():
    """Test that `RateTerm(z.diff(t), f)` of a complex state turns it as `RateTerm(z, f)` does, by `exp(i t)`."""
    by_derivative = _get_rotated(lambda s: s.get_value('point.z', order=1))
    assert by_derivative == pytest.approx(_get_rotated(lambda s: s.get_value('point.z')))
    assert by_derivative == pytest.approx(np.exp(1j), rel=1e-5)


def test_second_derivative_of_a_complex_state_gives_it_a_second_order():
    """Test that `z'' = i z` from rest at one gives `cosh(sqrt(i) t)` at the end."""
    assert _get_rotated(lambda s: s.get_value('point.z', order=2)) == pytest.approx(np.cosh(np.sqrt(1j)), rel=1e-5)


class HarvestLaw(RateTerm):
    """A rate law of a harvest, a subclass that adds nothing to `RateTerm`."""


def test_subclass_of_a_rate_law_on_a_derivative_moves_the_state():
    """Test that a subclass of `RateTerm` on `x.diff(t)` decays the state as `RateTerm` does."""

    def run(law):
        harvest = Interaction(
            'harvest',
            laws=lambda s: [law(s.get_value('hares.x', order=1), -s.get_value('hares.x'))],
        )
        system = System(components=[Element('hares', states={'x': 1.0}), harvest]).prepare()
        return system.simulate(horizon=_horizon(1, 0.5)).get_values('hares.x')

    np.testing.assert_allclose(run(HarvestLaw), run(RateTerm))
    assert run(HarvestLaw)[-1] == pytest.approx(np.exp(-1.0), rel=1e-4)


class Contraction(Interaction):
    """Decay `x' = -a[0, 0, 0] x` of one element at a rate read from a tensor."""

    def __init__(self, label: str, *, target: Role = 'ball', a: object = None) -> None:
        super().__init__(label)
        self.target = target
        self.a = a

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the decay at the first entry of the tensor."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.x'),
                rate=-context.get_value('a')[0][0][0] * context.get_value(f'{self.target}.x'),
            ),
        ]


def test_array_argument_no_group_shapes_is_an_issue_of_the_shape_of_a_constant():
    """Test that a tensor argument read by the laws of one element is named as an issue, not an attribute error."""
    contraction = Contraction('contraction', a=np.ones((2, 2, 2)))
    system = System(components=[Element('ball', constants={'x': 1.0}), contraction])
    with pytest.raises(
        ConstantShapeError,
        match=r'contraction\.a is an array of shape \(2, 2, 2\).*\[constant-shape\]',
    ):
        system.prepare()


def _distance(s):
    """Return the separation and the distance of the two members of a pair."""
    separation = s.get_value('gas.x', at='first') - s.get_value('gas.x', at='second')
    return separation, sqrt(separation.dot_product(separation))


def _lennard_jones_energy(s):
    """Return the Lennard-Jones energy `4 * (r**-12 - r**-6)` of a pair."""
    _, r = _distance(s)
    return [StaticLaw(objective=4 * (r**-12 - r**-6))]


def _lennard_jones_forces(s, mass=1.0):
    """Return the Lennard-Jones accelerations of a pair of a mass, derived by hand."""
    separation, r = _distance(s)
    force = 24 * (2 * r**-12 - r**-6) / r**2 * separation / mass
    return [
        DynamicLaw(target=s.get_value('gas.x', at='first', order=2), rate=force),
        DynamicLaw(target=s.get_value('gas.x', at='second', order=2), rate=-force),
    ]


def _lennard_jones_gas(laws, backend, masses=None):
    """Return the positions of a run of a Lennard-Jones gas of 16 atoms on a jittered lattice."""
    rng = np.random.default_rng(0)
    grid = np.stack(np.meshgrid(np.arange(4), np.arange(4)), axis=-1).reshape(-1, 2) * 1.2
    space = ContinuousSpace(n_dim=2)
    values = {'x': grid + rng.normal(0, 0.05, (16, 2)), "x'": rng.normal(0, 0.5, (16, 2))}
    gas = Element('gas', states=values, constants={'n_members': 16, **(masses or {})}, space=space)
    pairs = Interaction(
        'lj',
        space=Neighborhood('radius', {'radius': 2.5}),
        laws=laws,
    )
    solver = SymplecticSolver(dt=0.005)
    system = System(components=[gas, pairs], space=space, solver=solver, backend=backend())
    return system.prepare().simulate(horizon=_horizon(0.5, 0.05)).get_values('gas.x')


@pytest.mark.parametrize('backend', [NumpyBackend, pytest.param(NumbaBackend, marks=pytest.mark.slow)])
def test_pair_energy_gives_the_trajectory_of_its_forces(backend):
    """Test that a Lennard-Jones energy of pairs moves a gas as the Lennard-Jones forces derived by hand do."""
    energy = _lennard_jones_gas(_lennard_jones_energy, backend)
    forces = _lennard_jones_gas(_lennard_jones_forces, backend)
    assert np.abs(energy[-1] - energy[0]).max() > 0.1
    assert energy == pytest.approx(forces, abs=1e-9)


def test_pair_energy_divides_the_forces_by_the_mass():
    """Test that atoms of mass 4 under a Lennard-Jones energy move as the forces divided by 4."""
    energy = _lennard_jones_gas(_lennard_jones_energy, NumpyBackend, {'m': 4.0})
    forces = _lennard_jones_gas(lambda s: _lennard_jones_forces(s, 4.0), NumpyBackend)
    assert energy == pytest.approx(forces, abs=1e-9)


def test_pair_energy_with_targets_is_rejected():
    """Test that a pair energy naming targets raises an error, since it acts on the positions of both members."""
    space = ContinuousSpace(n_dim=1)
    gas = Element('gas', constants={'x': np.array([[0.0], [1.0]]), 'n_members': 2}, space=space)
    pairs = Interaction(
        'soft',
        space=Neighborhood('radius', {'radius': 2.0}),
        laws=lambda s: [StaticLaw(objective=_distance(s)[1] ** 2, over=s.get_value('gas.x', at='first')[0])],
    )
    with pytest.raises(ValidationError, match='names values in `over`'):
        System(components=[gas, pairs], space=space).prepare()


class FallInteraction(BaseInteraction):
    """Fall of a ball whose gravity another interaction holds, named by a path."""

    def __init__(self, label: str, *, target: Role, gravity: str = 'field.g') -> None:
        super().__init__(label)
        self.target = target
        self.gravity = gravity

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the ball to minus the gravity the path names."""
        super()._prepare(context)
        acceleration = context.get_value(f'{self.target}.x', order=2)
        self.laws_ = [DynamicLaw(target=acceleration, rate=-self._read_constant(context, self.gravity))]


def _falling(gravity: str = 'field.g') -> System:
    """Return a ball that falls by the gravity of a lawless interaction `field`."""
    ball = Element('ball', states={'x': 10.0, "x'": 0.0})
    field = Interaction('field', constants={'g': 9.81})
    return System(components=[ball, field, FallInteraction('fall', target='ball', gravity=gravity)])


def test_read_constant_reads_the_constant_a_path_names():
    """Test that an interaction reads the constant of another interaction by its path, also after `set_params`."""
    system = _falling()
    fallen = system.prepare().simulate(horizon=np.arange(2.0)).get_values('ball.x')[-1]
    assert fallen == pytest.approx(10.0 - 9.81 / 2, rel=1e-3)
    moon = system.set_params(field__g=1.62).prepare().simulate(horizon=np.arange(2.0)).get_values('ball.x')[-1]
    assert moon == pytest.approx(10.0 - 1.62 / 2, rel=1e-3)


@pytest.mark.parametrize(('gravity', 'message'), [('g', "'<interaction>.<name>'"), ('field.h', "no constant 'h'")])
def test_read_constant_raises_label_error_at_prepare(gravity, message):
    """Test that a path that is no `<interaction>.<name>`, or names no constant, raises a `LabelError`."""
    with pytest.raises(LabelError, match=message):
        _falling(gravity).prepare()


def _fall(system):
    """Return the law of a ball that falls under the constant `g` of gravity."""
    return [DynamicLaw(target=system.get_value('ball.x', order=2), rate=-system.get_value('gravity.g'))]


def test_get_value_reads_the_falling_ball_by_path():
    """Test that a law function reads the values of a ball and a constant by path, and the ball is a participant."""
    gravity = Interaction('gravity', constants={'g': 9.81}, laws=_fall)
    system = System(components=[Element('ball', states={'x': 10.0}), gravity]).prepare()
    assert float(system.simulate(horizon=1.0).get_values('ball.x')[-1]) == pytest.approx(5.095, abs=1e-3)
    assert gravity.participants_ == ('ball',)


def test_get_value_gives_vectors_while_the_laws_are_built():
    """Test that a path to a vector value gives a vector, so the law runs vector algebra and norms."""

    def pull(system):
        gap = system.get_value('b.x') - system.get_value('a.x')
        return [DynamicLaw(target=system.get_value('a.x', order=2), rate=gap / gap.norm() ** 3)]

    a, b = Element('a', states={'x': [0.0, 0.0, 0.0]}), Element('b', constants={'x': [1.0, 0.0, 0.0]})
    run = System(components=[a, b, Interaction('pull', laws=pull)]).prepare().simulate(horizon=0.1)
    assert np.asarray(run.get_values('a.x')[-1]).tolist() == pytest.approx([0.005, 0.0, 0.0], abs=1e-4)


def test_get_value_reads_the_time():
    """Test that the path `time` is the time of the run."""

    def fill(system):
        return [DynamicLaw(target=system.get_value('tank.v', order=1), rate=1 + system.get_value('time'))]

    system = System(components=[Element('tank', states={'v': 0.0}), Interaction('fill', laws=fill)])
    assert float(system.prepare().simulate(horizon=2.0).get_values('tank.v')[-1]) == pytest.approx(4.0)


def test_get_value_reads_values_that_helpers_take():
    """Test that a reduction over a group read by path compiles as the namespace form does."""

    def by_path(system):
        x = system.get_value('gas.x')
        return [DynamicLaw(target=system.get_value('gas.x', order=1), rate=reduction(x, kind='mean') - x)]

    def by_role(s):
        return [
            DynamicLaw(
                target=s.get_value('gas.x').diff(s.get_value('time')),
                rate=reduction(s.get_value('gas.x'), kind='mean') - s.get_value('gas.x'),
            ),
        ]

    runs = [
        System(components=[Element('gas', states={'x': [0.0, 1.0, 2.0, 3.0]}, constants={'n_members': 4}), relax])
        .prepare()
        .simulate(horizon=5.0)
        .get_values('gas.x')[-1]
        for relax in (Interaction('relax', laws=by_path), Interaction('relax', laws=by_role))
    ]
    assert np.asarray(runs[0]).tolist() == pytest.approx(np.asarray(runs[1]).tolist())


def test_get_value_reads_a_member_and_a_member_further_along():
    """Test that `member` reads one member of a group and `offset` the member further along it."""

    def hub(system):
        return [DynamicLaw(target=system.get_value('hub.y', order=1), rate=system.get_value('sites.x', member=3))]

    sites = Element('sites', constants={'x': [0.0, 1.0, 2.0, 3.0, 4.0], 'n_members': 5})
    system = System(components=[sites, Element('hub', states={'y': 0.0}), Interaction('read', laws=hub)])
    assert float(system.prepare().simulate(horizon=1.0).get_values('hub.y')[-1]) == pytest.approx(3.0)

    def ring(system):
        x = system.get_value('chain.x')
        return [DynamicLaw(target=system.get_value('chain.x', order=1), rate=system.get_value('chain.x', offset=1) - x)]

    chain = Element('chain', states={'x': [1.0, 0.0, 0.0, 0.0]}, constants={'n_members': 4})
    run = System(components=[chain, Interaction('ring', laws=ring)]).prepare().simulate(horizon=0.5)
    assert float(run.get_values('chain.x')[-1][3]) > float(run.get_values('chain.x')[-1][1])


def test_get_value_reads_the_nested_system_first_and_then_outwards():
    """Test that a path resolves in the innermost system that holds the law, then in the systems around it."""

    def grow(system):
        return [DynamicLaw(target=system.get_value('rabbits.n', order=1), rate=system.get_value('grass.g'))]

    module = System(
        'module',
        components=[Element('rabbits', states={'n': 1.0}), Interaction('g', laws=grow)],
    )
    outer = System(
        components=[Element('rabbits', constants={'n': 100.0}), Element('grass', constants={'g': 2.0}), module],
    )
    run = outer.prepare().simulate(horizon=1.0)
    assert float(run.get_values('module/rabbits.n')[-1]) == pytest.approx(3.0)
    assert float(run.get_values('rabbits.n')[-1]) == pytest.approx(100.0)


def test_get_value_of_an_unknown_component_raises_a_label_error():
    """Test that a path to no component in reach raises a `LabelError` that names the interaction and the path."""

    def throw(system):
        return [DynamicLaw(target=system.get_value('stone.x', order=2), rate=-1.0)]

    system = System(components=[Element('ball', constants={'x': 1.0}), Interaction('throw', laws=throw)])
    with pytest.raises(LabelError, match=r"throw read the path 'stone\.x'"):
        system.prepare()


def test_get_value_of_a_member_past_the_end_raises_a_role_error():
    """Test that a member past the end of a group raises an error that names the member and the group size."""

    def hub(system):
        return [DynamicLaw(target=system.get_value('hub.y', order=1), rate=system.get_value('sites.x', member=12))]

    sites = Element('sites', constants={'x': [0.0, 1.0, 2.0, 3.0, 4.0], 'n_members': 5})
    system = System(components=[sites, Element('hub', constants={'y': 0.0}), Interaction('read', laws=hub)])
    with pytest.raises(RoleError, match=r"'sites\[12\]'.*holds 5 members"):
        system.prepare()
