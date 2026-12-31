"""Test the `base` module of `skcomplex.components`."""

import inspect
from collections.abc import Mapping
from types import FunctionType, SimpleNamespace
from typing import Annotated

import pytest
from sage.all__sagemath_symbolics import CC, ZZ, var
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet
from sklearn.base import clone

from skcomplex.base import BaseConfig
from skcomplex.components.base import BaseComponent
from skcomplex.components.elements import BaseElement
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.spaces import BaseNeighborhood, BaseSpace
from skcomplex.errors import ValidationError
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import MatrixGroup, PerMember, WienerProcess


def _role(**fields):
    """Return the declaration of a role with the default fields and the given ones."""
    defaults = {'variadic': False, 'noise': False, 'optional': False, 'elements': (), 'states': (), 'domains': ()}
    return {'kind': 'role', **defaults, **fields}


class DoublingComponent(BaseComponent):
    """Component that doubles its factor after counting its preparations."""

    def __init__(self, label, factor=2):
        super().__init__(label)
        self.factor = factor

    def _prepare(self, context=None):
        """Check the factor, then count the preparation and keep the context."""
        super()._prepare(context)
        if not isinstance(self.factor, int | float):
            error_msg = f'The factor {self.factor!r} is not a number.'
            raise ValidationError(error_msg)
        self.prepared_ = getattr(self, 'prepared_', 0) + 1
        self.context_ = context
        self.doubled_ = 2 * self.factor


class AnnotatedComponent(BaseComponent):
    """Component that declares Wiener processes, a value, two labels, and one plain argument."""

    def __init__(
        self,
        label,
        *,
        x: float = 0.0,
        target: str = 'a',
        source: str | None = None,
        plain=None,
        noise: WienerProcess = ('m', 1, None),
    ):
        super().__init__(label)
        self.x = x
        self.target = target
        self.source = source
        self.plain = plain
        self.noise = noise

    def _prepare(self, context=None):
        """Check the label and the declarations, and prepare nothing else."""
        super()._prepare(context)


class ExtendedComponent(AnnotatedComponent):
    """Component that takes the Wiener processes of its base again without annotating them, and adds a label first."""

    def __init__(self, label, other: str = 'b', target='a', noise=('m', 1, None)):
        super().__init__(label, target=target, noise=noise)
        self.other = other


def test_prepare_derives_the_attributes():
    """Test that preparing derives the attributes of the component from a context and returns the component."""
    component = DoublingComponent('doubling', factor=3)
    assert component.prepare('context') is component
    assert (component.prepared_, component.context_, component.doubled_) == (1, 'context', 6)
    assert component.prepare().prepared_ == 2


def test_prepare_checks_the_label_and_the_arguments():
    """Test that preparing rejects a label that is not a string and an argument the component cannot take."""
    with pytest.raises(ValidationError, match='label of DoublingComponent must be a string'):
        DoublingComponent(1).prepare()
    with pytest.raises(ValidationError, match='not a number'):
        DoublingComponent('doubling', factor='two').prepare()


def test_get_declarations_returns_the_annotated_arguments_and_no_plain_string():
    """Test that the declarations of a component are its annotated arguments, and a string with no law is none."""
    declarations = AnnotatedComponent('c').get_declarations()
    assert list(declarations) == ['noise']
    assert declarations['noise'] == _role(noise=True)


def test_get_declarations_keeps_the_declarations_of_the_bases():
    """Test that a subclass keeps the declaration of an argument of its base that it takes again unannotated."""
    declarations = ExtendedComponent('c').get_declarations()
    assert list(declarations) == ['noise']
    assert declarations['noise'] == _role(noise=True)


def test_constructor_only_stores_its_arguments():
    """Test that a component stores its arguments as given, so scikit-learn lists and clones them."""
    component = AnnotatedComponent('a', x=[1.0], plain='plain')
    expected = {'label': 'a', 'noise': ('m', 1, None), 'plain': 'plain', 'source': None, 'target': 'a', 'x': [1.0]}
    assert component.get_params() == expected
    cloned = clone(component)
    assert cloned.get_params() == component.get_params()
    assert cloned is not component


def test_law_params_follow_set_params_and_read_the_arguments_of_the_bases():
    """Test that the constants the laws read follow every `set_params`, with the keywords a subclass passes on."""
    component = ExtendedComponent('c', other='b')
    assert component._get_law_params() == {
        'label': 'c',
        'other': 'b',
        'target': 'a',
        'x': 0.0,
        'source': None,
        'plain': None,
        'noise': ('m', 1, None),
    }
    component.set_params(other='d')
    component.x = 2.0
    assert component._get_law_params()['other'] == 'd'
    assert component._get_law_params()['x'] == 2.0
    assert AnnotatedComponent('a', x=1.0)._get_law_params()['x'] == 1.0


def test_law_param_reads_one_constant_as_law_params_gives_it():
    """Test that one constant the laws read is the entry of all of them, and an unknown name raises a `KeyError`."""
    component = ExtendedComponent('c', other='b')
    component.x = 2.0
    interaction = Interaction('growth', constants={'r': 0.5, 'label': 'entry'})
    for item in (component, interaction):
        assert {name: item._get_law_param(name) for name in item._get_law_params()} == item._get_law_params()
    with pytest.raises(KeyError):
        component._get_law_param('unknown')


def test_components_derive_from_the_component_base():
    """Test that every component of a system is a component, and no component is an engine class."""
    components = (BaseElement, BaseInteraction, System, BaseSpace, BaseNeighborhood)
    assert all(issubclass(component, BaseComponent) for component in components)
    assert not any(issubclass(component, BaseConfig) for component in components)


def _get_public_methods(klass):
    """Return the names of the public methods of a class."""
    return {name for name, value in inspect.getmembers(klass) if not name.startswith('_') and callable(value)}


@pytest.mark.parametrize(
    ('base', 'verbs'),
    [
        (BaseComponent, set()),
        (BaseElement, {'get_states'}),
        (BaseInteraction, {'get_requirements'}),
        (BaseSpace, {'get_cells'}),
        (BaseNeighborhood, set()),
        (BaseSystem, {'simulate'}),
    ],
)
def test_bases_list_their_methods(base, verbs):
    """Test that a component base has the param methods, tags, and `prepare`, and its own verb if any."""
    common = {
        'get_params',
        'set_params',
        'get_metadata_routing',
        'get_tags',
        'prepare',
        'get_declarations',
    }
    assert _get_public_methods(base) == common | verbs


def test_cloning_shares_the_symbolic_values():
    """Test that a clone of a component is a new component with the same params and shared Sage values."""
    x = var('x')
    component = DoublingComponent('doubling', factor=-2 * x)
    cloned = clone(component)
    assert cloned is not component
    assert cloned.get_params() == component.get_params()
    assert cloned.factor is component.factor


class VoteInteraction(Interaction):
    """Vote of a group whose label argument accepts only Boolean values."""

    def __init__(self, label: str, *, voters: Annotated[str, 'boolean'], other: str = 'others') -> None:
        super().__init__(label)
        self.voters = voters
        self.other = other

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the vote of the voters to the state of the others."""
        super()._prepare(context)
        voters = context.get_value(f'{self.voters}.s')
        self.laws_ = [DynamicLaw(target=voters, update=context.get_value(f'{self.other}.s'))]


def test_get_declarations_reads_the_domains_written_after_a_label():
    """Test that `Annotated[str, 'boolean']` is a label that accepts Boolean values, and a plain `str` any value."""
    declarations = VoteInteraction('vote', voters='a').get_declarations()
    assert declarations['voters'] == _role(domains=('boolean',))
    assert declarations['other'] == _role()


class ReactionInteraction(Interaction):
    """Interaction whose label arguments hold one label, one label or none, and several labels."""

    def __init__(
        self,
        label: str,
        *,
        reactants: tuple[str, ...] = (),
        amounts: Mapping[str, float] | None = None,
        catalyst: str | None = None,
        coordinates: tuple[str, ...] = ('x',),
        k: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.reactants = reactants
        self.amounts = amounts
        self.catalyst = catalyst
        self.coordinates = coordinates
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Decay every reactant, at a rate the catalyst scales when one is given."""
        super()._prepare(context)
        scale = 1 if self.catalyst is None else context.get_value(f'{self.catalyst}.x')
        amounts = self.amounts or {}
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{name}.x'),
                rate=-context.get_value('k') * amounts.get(name, 1.0) * scale,
            )
            for name in self.reactants
        ]


def test_get_declarations_finds_the_label_arguments_from_the_paths():
    """Test that a sequence or a mapping of labels the laws read holds several, and an unset label holds none.

    A tuple of strings that the laws do not read, such as `coordinates`, is no label argument.
    """
    reaction = ReactionInteraction('reaction', reactants=('a', 'b'), amounts={'a': 2.0}, catalyst='c')
    declarations = reaction.get_declarations()
    assert declarations['reactants'] == _role(variadic=True)
    assert declarations['amounts'] == _role(variadic=True)
    assert declarations['catalyst'] == _role()
    assert 'coordinates' not in declarations
    assert declarations['k']['kind'] == 'constant'
    assert 'catalyst' not in ReactionInteraction('reaction', reactants=('a',)).get_declarations()


class RegrowthInteraction(Interaction):
    """Regrowth of a state of every agent of a group, as a rule of the system."""

    def __init__(self, label: str, *, target: str, state: str = 'sugar') -> None:
        super().__init__(label)
        self.target = target
        self.state = state

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the regrowth of every agent of the target as a rule."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context, update=self._regrow)]

    def _regrow(self, system: SimpleNamespace) -> None:
        """Grow the state of every agent of the target by one."""
        for agent in system.get_agents(self.target):
            agent.set_value(self.state, agent.get_value(self.state) + 1)


def test_a_state_read_on_an_agent_is_no_label_argument():
    """Test that the group of an agent rule is a label argument, and the name of a state its agents read is not."""
    declarations = RegrowthInteraction('regrowth', target='patches').get_declarations()
    assert declarations['target'] == _role()
    assert 'state' not in declarations


def test_get_declarations_reads_a_class_whose_module_is_unknown():
    """Test that a method without a module, as `exec` defines it, does not stop the search for label arguments."""
    methods = {}
    for name in ('_prepare', '_regrow'):
        method = vars(RegrowthInteraction)[name]
        copy = FunctionType(method.__code__, method.__globals__, name, method.__defaults__, method.__closure__)
        copy.__module__ = None
        methods[name] = copy
    interaction = type('ExecRegrowthInteraction', (RegrowthInteraction,), methods)('regrowth', target='p')
    declarations = interaction.get_declarations()
    assert declarations['target'] == _role()
    assert 'state' not in declarations


class SetTotalInteraction(Interaction):
    """Growth of every element of a set by the total of the set, which reads the set whole."""

    def __init__(self, label: str, *, units: tuple[str, ...] = ()) -> None:
        super().__init__(label)
        self.units = units

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth by the total as the law."""
        super()._prepare(context)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.units}.x'), rate=1.0)]


class SumInteraction(Interaction):
    """Sum of the inputs, which reads them one by one."""

    def __init__(self, label: str, *, inputs: tuple[str, ...] = ()) -> None:
        super().__init__(label)
        self.inputs = inputs

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the sum of the inputs as the rate of the first."""
        super()._prepare(context)
        total = sum(context.get_value(f'{label}.x') for label in self.inputs)
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.inputs[0]}.x'), rate=total)]


def test_a_sequence_read_whole_is_an_element_set_and_one_read_in_a_loop_is_variadic():
    """Test that a sequence the laws read whole names an element set, and one they loop over is variadic."""
    whole = SetTotalInteraction('total', units=('a', 'b')).get_declarations()
    looped = SumInteraction('sum', inputs=('a', 'b')).get_declarations()
    assert whole['units']['variadic'] is False
    assert looped['inputs']['variadic'] is True


class HeldMassInteraction(Interaction):
    """Mass of every member of a target, which no law reads and the forces on the target do."""

    def __init__(self, label: str, *, target: str = '', mass: Annotated[float, PerMember('target')] = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.mass = mass

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set no law."""
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = []


class HeldHomeInteraction(Interaction):
    """Home of every member of a target, given in `constants` per member, which no law reads."""

    def __init__(self, label: str, *, target: str = '', constants: Mapping[str, object] | None = None) -> None:
        super().__init__(label, constants=constants)
        self.target = target

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set no law."""
        super()._prepare(context)
        self.laws_: list[DynamicLaw] = []


class HeldForceInteraction(Interaction):
    """Force on a target divided by the mass that another interaction holds."""

    def __init__(
        self,
        label: str,
        *,
        target: str = '',
        inertia: str = 'inertia',
        state: str = 'x',
        gain: float = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.inertia = inertia
        self.state = state
        self.gain = gain

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate one over the mass of the interaction `inertia`, and read the own label."""
        super()._prepare(context)
        rate = context.get_value(f'{self.label}.gain') / context.get_value(f'{self.inertia}.mass')
        self.laws_ = [DynamicLaw(target=context.get_value(f'{self.target}.{self.state}', order=1), rate=rate)]


def test_an_argument_that_shapes_a_constant_is_a_label_argument():
    """Test that the argument a constant per member names is a label argument, though no law reads it."""
    annotated = HeldMassInteraction('inertia', target='ball').get_declarations()
    given = HeldHomeInteraction('home', target='people', constants={'home': PerMember('target', [1.0])})
    assert annotated['target']['kind'] == 'role'
    assert given.get_declarations()['target']['kind'] == 'role'


def test_an_argument_that_names_another_interaction_or_the_own_label_is_no_label_argument():
    """Test that a law reads the mass of another interaction by an argument, which names no element."""
    force = HeldForceInteraction('force', target='ball', inertia='inertia', state='force')
    ball = Element('ball', states={'force': 0.0})
    system = System(components=[ball, HeldMassInteraction('inertia', target='ball', mass=2.0), force])
    trajectory = system.prepare().simulate(horizon=[0.0, 1.0])
    assert 'inertia' not in force.get_declarations()
    assert 'state' not in force.get_declarations()
    assert trajectory.get_values('ball.force')[-1] == pytest.approx(0.5)


class HeldPathInteraction(Interaction):
    """Growth of a state of a target at the rate of a value that another interaction holds, given by its path."""

    def __init__(self, label: str, *, target: str = '', source: str = '') -> None:
        super().__init__(label)
        self.target = target
        self.source = source

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rate of `x` the value at the path `source`."""
        super()._prepare(context)
        self.laws_ = [
            DynamicLaw(target=context.get_value(f'{self.target}.x', order=1), rate=context.get_value(self.source)),
        ]


def test_an_argument_that_holds_a_path_into_another_interaction_is_no_label_argument():
    """Test that a law reads a value of another interaction by a path an argument holds, such as `inertia.mass`."""
    pull = HeldPathInteraction('pull', target='ball', source='inertia.mass')
    ball = Element('ball', states={'x': 0.0})
    system = System(components=[ball, HeldMassInteraction('inertia', target='ball', mass=2.0), pull])
    trajectory = system.prepare().simulate(horizon=[0.0, 1.0])
    assert 'source' not in pull.get_declarations()
    assert trajectory.get_values('ball.x')[-1] == pytest.approx(2.0)


class FeedInteraction(Interaction):
    """Decay of a stock fed by an optional source."""

    def __init__(self, label: str, *, target: str, source: str | None = None, k: float = 1.0) -> None:
        super().__init__(label)
        self.target = target
        self.source = source
        self.k = k

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the decay, fed by the source when one is bound."""
        super()._prepare(context)
        feed = 0 if self.source is None else context.get_value(f'{self.source}.x')
        self.laws_ = [
            DynamicLaw(
                target=context.get_value(f'{self.target}.x').diff(context.get_value('time')),
                rate=-context.get_value('k') * context.get_value(f'{self.target}.x') + feed,
            ),
        ]


@pytest.mark.parametrize(('source', 'expected'), [(None, '-feed.k*a.x'), ('b', '-feed.k*a.x + b.x')])
def test_a_label_argument_set_to_none_holds_no_label(source, expected):
    """Test that a label argument may be `None`, so the laws read no path through it."""
    assert ('source' in FeedInteraction('feed', target='a', source=source).get_declarations()) is (source is not None)
    elements = [Element('a', states={'x': 1.0}), Element('b', constants={'x': 2.0})]
    system = System(components=[*elements, FeedInteraction('feed', target='a', source=source)]).prepare()
    assert system.equations_['a.x'] == expected


class DeclaringComponent(BaseComponent):
    """Component that declares one variable from data with a given declaration."""

    def __init__(self, label, declaration=None):
        super().__init__(label)
        self.declaration = declaration

    def _get_declared(self):
        """Return the variable `x` with the declaration of the component."""
        return {'x': (0.0, self.declaration)}


def test_prepare_rejects_a_declared_variable_of_no_kind():
    """Test that a variable declared from data is a state, a constant, or a role."""
    with pytest.raises(ValidationError, match='Use one of state, constant, role'):
        DeclaringComponent('c', declaration={'kind': 'spin'}).prepare()
    with pytest.raises(ValidationError, match="unknown field 'speed'"):
        DeclaringComponent('c', declaration={'kind': 'state', 'speed': 1.0}).prepare()


@pytest.mark.parametrize(
    ('declaration', 'message'),
    [
        ({'kind': 'state', 'vector': True, 'tensor': 'symmetric'}, r'vector=True or tensor=.symmetric'),
        ({'kind': 'state', 'tensor': 'skew'}, 'tensor symmetry'),
        ({'kind': 'state', 'algebraic': True, 'order': 2}, 'An algebraic state has order 1 and no lags'),
        ({'kind': 'state', 'algebraic': True, 'lags': 1}, 'An algebraic state has order 1 and no lags'),
        ({'kind': 'state', 'group': MatrixGroup('SU', 3), 'vector': True}, 'holds its matrices alone'),
        ({'kind': 'state', 'group': MatrixGroup('SU', 3), 'tensor': 'full'}, 'holds its matrices alone'),
        ({'kind': 'state', 'group': MatrixGroup('SU', 3), 'order': 2}, 'holds its matrices alone'),
        ({'kind': 'state', 'group': MatrixGroup('SU', 3), 'lags': 1}, 'holds its matrices alone'),
        ({'kind': 'state', 'order': 0}, 'order'),
        ({'kind': 'state', 'order': -0.5}, 'order'),
        ({'kind': 'state', 'order': float('nan')}, 'order'),
        ({'kind': 'state', 'order': 1.5}, 'order'),
        ({'kind': 'state', 'lags': -1}, 'lags'),
        ({'kind': 'state', 'lags': 1.5}, 'lags'),
        ({'kind': 'state', 'order': 2, 'lags': 1}, 'not both'),
        ({'kind': 'state', 'order': 2, 'initial': (0.0, 1.0)}, '2 initial values were given for 1'),
        ({'kind': 'state', 'reference': 'banks', 'vector': True}, 'scalar of order 1'),
        ({'kind': 'state', 'reference': 'banks', 'lags': 1}, 'scalar of order 1'),
        ({'kind': 'state', 'role': 'spin'}, 'The role of a state'),
    ],
)
def test_prepare_rejects_an_invalid_state(declaration, message):
    """Test that preparing rejects a state of a bad order, lags, tensor, matrix group, reference, or role."""
    with pytest.raises(ValidationError, match=message):
        DeclaringComponent('c', declaration=declaration).prepare()


@pytest.mark.parametrize(
    'declaration',
    [
        {'kind': 'state', 'order': 0.6},
        {'kind': 'state', 'order': 2.0},
        {'kind': 'state', 'lags': 2, 'initial': (1.0, 2.0)},
        {'kind': 'state', 'algebraic': True},
    ],
)
def test_prepare_accepts_fractional_orders_and_lags(declaration):
    """Test that a fractional order, an integral order given as a float, lags, and an algebraic state pass."""
    assert DeclaringComponent('c', declaration=declaration).prepare().declaration is declaration


@pytest.mark.parametrize(
    ('declaration', 'message'),
    [
        ({'kind': 'constant', 'per': 'inputs', 'vector': True}, 'per entry'),
        ({'kind': 'constant', 'per': 'inputs', 'control': True}, 'per entry'),
        ({'kind': 'constant', 'bounds': (0, 1)}, 'need a control'),
        ({'kind': 'constant', 'control': True, 'bounds': (1, 0)}, 'lower bound at most the upper one'),
        ({'kind': 'constant', 'shape': ()}, 'nonempty tuple of label arguments'),
        ({'kind': 'constant', 'shape': ('target',), 'vector': True}, 'neither a vector'),
        ({'kind': 'constant', 'shape': ('target',), 'per': 'inputs'}, 'per entry'),
    ],
)
def test_prepare_rejects_an_invalid_constant(declaration, message):
    """Test that a constant per role that is a vector or a control, invalid bounds, and bad shapes are rejected."""
    with pytest.raises(ValidationError, match=message):
        DeclaringComponent('c', declaration=declaration).prepare()


@pytest.mark.parametrize(
    'declaration',
    [
        {'kind': 'constant', 'control': True, 'bounds': (0, 1)},
        {'kind': 'constant', 'shape': ('target',) * 3, 'control': True},
    ],
)
def test_prepare_accepts_bounds_and_shapes_of_constants(declaration):
    """Test that a control takes bounds and a constant takes the roles of its shape."""
    assert DeclaringComponent('c', declaration=declaration).prepare().declaration is declaration


@pytest.mark.parametrize(
    ('fields', 'tag'),
    [
        ({}, 'real'),
        ({'domain': ZZ}, 'integer'),
        ({'domain': FiniteEnumeratedSet([0, 1])}, 'boolean'),
        ({'domain': FiniteEnumeratedSet(['S', 'I'])}, 'categorical'),
        ({'domain': CC}, 'complex'),
        ({'vector': True}, 'vector'),
        ({'group': MatrixGroup('SU', 3)}, 'matrix group'),
        ({'domain': None}, None),
    ],
)
def test_get_declarations_gives_the_domain_tag_of_a_state(fields, tag):
    """Test that the declaration of a state gives the domain tag of its values."""
    declaration = DeclaringComponent('c', declaration={'kind': 'state', **fields}).get_declarations()['x']
    assert declaration['domain_tag'] == tag


def test_prepare_rejects_a_role_that_is_variadic_and_a_noise_role():
    """Test that a role is either variadic or a noise role, not both, and is required by default."""
    with pytest.raises(ValidationError, match='not both'):
        DeclaringComponent('c', declaration={'kind': 'role', 'variadic': True, 'noise': True}).prepare()
    declaration = DeclaringComponent('c', declaration={'kind': 'role'}).get_declarations()['x']
    assert declaration == _role()
