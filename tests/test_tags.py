"""Test the `_tags` module of `skcomplex`, with the common checks of the tags of every part."""

import inspect
import sys
from functools import partial

import numpy as np
import pytest
from sage.all__sagemath_symbolics import CC, RR, ZZ
from sage.sets.finite_enumerated_set import FiniteEnumeratedSet

from skcomplex import (
    AnalysisTags,
    BackendTags,
    ExperimentTags,
    SolverTags,
    SystemTags,
    Tags,
    carry_tags,
    check_compatible,
    get_tags,
)
from skcomplex.analysis._discovery import ANALYSES
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.runtime._simulations import Simulation
from skcomplex.engine.solvers import (
    BaseSolver,
    FractionalEulerMaruyamaSolver,
    IterationSolver,
    LammpsSolver,
    SDESolver,
)
from skcomplex.engine.solvers._defaults import DEFAULT_SOLVERS
from skcomplex.enums import (
    DomainTag,
    FormKind,
    LawTag,
    NoiseKind,
    OrderKind,
    RandomnessTag,
    SpaceTag,
    StructureTag,
    TimeTag,
)
from skcomplex.errors import TagError, ValidationError
from skcomplex.experiments import basin_stability, calibrate, ensemble, orbit_diagram, sensitivity, sweep
from skcomplex.systems import System

from .conftest import _ising, _lotka_volterra, _schelling, _sir

LIFE_SHAPE = (16, 16)
LIFE_RULE = {(0, 3): 1, (1, 2): 1, (1, 3): 1}
MOORE = Neighborhood('radius', {'radius': 1, 'metric': 'chebyshev'})
CELLS = Element(
    'cells',
    values={'alive': np.random.default_rng(0).integers(0, 2, LIFE_SHAPE).astype(float)},
    space=LatticeSpace(LIFE_SHAPE),
)
LIFE = Interaction(
    'life',
    roles={'target': 'cells'},
    laws=lambda s: [
        DynamicLaw(
            target=s.target.alive,
            update=LIFE_RULE,
            update_params={'neighborhood': MOORE, 'rule': 'outer-totalistic'},
        ),
    ],
)
SAMPLE_SYSTEMS = {
    'ode': _lotka_volterra,
    'lattice': partial(System, elements=[CELLS], interactions=[LIFE]),
    'agents': _schelling,
    'sampling': _ising,
}


def _system(**fields):
    """Return the tags of a system with some system tags."""
    return Tags('system', system_tags=SystemTags(**fields))


def test_tags_reject_an_unknown_value():
    """Test that a tag outside the values of its field is refused, with the field and its values named."""
    with pytest.raises(ValidationError, match=r"The space tag 'torus' of SystemTags is unknown\. Use one of 'none'"):
        _system(space=frozenset({'torus'}))._check()


def test_tags_reject_an_unknown_kind():
    """Test that a kind outside the kinds of parts is refused."""
    with pytest.raises(ValidationError, match=r"The kind 'model' of Tags is unknown"):
        Tags('model')._check()


def test_tags_reject_an_unknown_extra():
    """Test that an extra outside the extras of the package is refused, with the extras named."""
    with pytest.raises(ValidationError, match=r"The extras viz of Tags are unknown\. Use some of physics-particles, "):
        Tags('solver', extras=frozenset({'viz'}))._check()


def test_tags_name_the_extras_of_runners():
    """Test that a runner of an extra names it in its tags, and a runner of the core names none."""
    assert get_tags(LammpsSolver()).extras == {'physics-particles'}
    assert get_tags(IterationSolver()).extras == frozenset()


def test_tags_of_a_system_name_the_extras_of_its_backend():
    """Test that a system given a backend of an extra names it, and the same system on the core names none."""
    assert get_tags(_lotka_volterra(backend='jax')).extras == {'learning'}
    assert get_tags(_lotka_volterra()).extras == frozenset()


def test_tags_accept_every_value_of_the_public_vocabularies():
    """Test that the enums of the tags hold the values the system tags accept."""
    tags = _system(
        time=frozenset(TimeTag),
        domains=frozenset(DomainTag),
        space=frozenset(SpaceTag),
        laws=frozenset(LawTag),
        randomness=RandomnessTag.STOCHASTIC,
        structure=frozenset(StructureTag),
    )
    tags._check()
    assert tags.system_tags.time == {'continuous', 'discrete', 'static'}


def test_law_tags_have_seven_kinds():
    """Test that sampling is a form of update laws, not a law kind."""
    assert len(LawTag) == 7
    assert 'sampling' not in set(LawTag)


def test_differentiable_covers_reparameterized_draws():
    """Test that stochastic update laws are differentiable only when their draws are reparameterized."""
    assert not SystemTags(laws=frozenset({'update'}), randomness='stochastic').differentiable
    assert SystemTags(laws=frozenset({'update'}), randomness='stochastic', reparameterized=True).differentiable
    assert not SystemTags(laws=frozenset({'noise'}), randomness='stochastic', reparameterized=True).differentiable


def test_get_tags_reads_objects_tags_and_carried_tags():
    """Test that get_tags reads the tags of an object, of tags themselves, and of a function that carries them."""
    tags = Tags('analysis', analysis_tags=AnalysisTags('series'))

    @carry_tags(tags)
    def mean(source):
        """Return the mean of a source."""
        return sum(source) / len(source)

    assert get_tags(mean) is tags
    assert get_tags(tags) is tags
    assert get_tags(Element('ball', values={'x': 1.0})).kind == 'element'
    with pytest.raises(ValidationError, match='carries no tags'):
        get_tags(object())


def test_check_compatible_names_both_sides_and_what_fits():
    """Test that a solver that does not run a law form raises one error that names both sides and its law forms."""
    with pytest.raises(
        TagError,
        match=r"The solver IterationSolver does not fit the law forms rate of the system",
    ):
        check_compatible(IterationSolver(), _system(law_forms=frozenset({'rate'})))
    check_compatible(IterationSolver(), _system(law_forms=frozenset({'map'})))


def test_check_compatible_tells_fractional_noise_apart():
    """Test that fractional noise needs a solver that draws correlated increments."""
    fractional = _system(law_forms=frozenset({'noise'}), noise=frozenset({'fractional'}))
    with pytest.raises(TagError, match='noise fractional'):
        check_compatible(SDESolver(), fractional)
    check_compatible(FractionalEulerMaruyamaSolver(), fractional)


def test_check_compatible_checks_the_form_once_known():
    """Test that a solver of another form is refused once the form of the system is known."""
    with pytest.raises(TagError, match='form'):
        check_compatible(IterationSolver(), _system(form='ordinary differential equations'))


def test_check_compatible_skips_unknown_fields():
    """Test that unknown law forms and randomness of a system are not checked."""
    check_compatible(IterationSolver(), _system(laws=None, law_forms=None, randomness=None))
    needs = Tags('experiment', experiment_tags=ExperimentTags(randomness='stochastic'))
    check_compatible(needs, _system(randomness=None))
    with pytest.raises(TagError, match='randomness deterministic'):
        check_compatible(needs, _system())


def test_check_compatible_reads_backends_analyses_and_joins():
    """Test that backends, analyses, and two components of one system are checked by their tags."""
    backend = Tags('backend', backend_tags=BackendTags(space=frozenset({'none'})))
    with pytest.raises(TagError, match='space lattice'):
        check_compatible(backend, _system(space=frozenset({'lattice'})))
    analysis = Tags('analysis', analysis_tags=AnalysisTags('system', time=frozenset({'continuous'})))
    with pytest.raises(TagError, match='time discrete'):
        check_compatible(analysis, _system(time=frozenset({'discrete'})))
    first, second = _system(time=frozenset({'discrete'})), _system(time=frozenset({'continuous'}))
    with pytest.raises(TagError, match='disagree on the time'):
        check_compatible(first, second)


def test_analysis_tags_give_the_data_of_a_kind():
    """Test that the analysis tags give the data each kind reads.

    The kinds that read other data name it, and the others read the data of the analysis.
    """
    tags = AnalysisTags('system', kinds={'largest': 'series'})
    assert (tags.get_data('largest'), tags.get_data('flow'), tags.get_data()) == ('series', 'system', 'system')
    with pytest.raises(ValidationError, match="data tag 'table'"):
        AnalysisTags('table')._check()


def test_solver_tags_hold_the_form_and_what_it_runs():
    """Test that a solver of maps runs discrete time and the map form of update laws."""
    tags = IterationSolver().get_tags().solver_tags
    assert isinstance(tags, SolverTags)
    assert (tags.form, tags.time, tags.stepwise) == ('discrete map', {'discrete'}, True)
    assert 'map' in tags.law_forms
    assert 'lattice' not in tags.law_forms


def _concrete(root):
    """Return the concrete classes below a base, the base included, that the library defines."""
    found, stack = set(), [root]
    while stack:
        klass = stack.pop()
        stack += klass.__subclasses__()
        if not inspect.isabstract(klass) and klass.__module__.startswith('skcomplex.'):
            found.add(klass)
    return sorted(found, key=lambda klass: klass.__qualname__)


LAWS = [klass for klass in _concrete(BaseTerm) if klass is not BaseTerm]


def _builds(klass):
    """Return whether a class builds with its defaults."""
    try:
        klass().get_tags()
    except (TypeError, NotImplementedError):
        return False
    return True


BACKENDS = [klass for klass in _concrete(BaseBackend) if _builds(klass)]


def _variants(klass):
    """Return a solver class built with its defaults, once per method of a solver with methods."""
    return [klass(method=method) for method in klass._methods] if klass._methods else [klass()]


SOLVERS = [solver for klass in _concrete(BaseSolver) if _builds(klass) for solver in _variants(klass)]


def _name(solver):
    """Return the name of a solver, with its method for a solver with methods."""
    name = type(solver).__name__
    return f'{name}-{solver.method}' if type(solver)._methods else name


@pytest.mark.parametrize('solver', SOLVERS, ids=_name)
def test_check_tags_of_every_solver(solver):
    """Test that every solver, with every method it takes, states its form and what it runs as known values."""
    tags = solver.get_tags()
    held = tags.solver_tags
    assert (tags.kind, isinstance(held, SolverTags)) == ('solver', True)
    assert held.time <= set(TimeTag)
    assert held.space <= set(SpaceTag)
    assert held.noise <= set(NoiseKind)
    assert held.orders <= set(OrderKind)
    assert held.form


@pytest.mark.parametrize('form', list(DEFAULT_SOLVERS), ids=str)
def test_check_tags_of_every_default_solver_name_its_form(form):
    """Test that the default solver of every form states that form, so `'auto'` picks it from the tags."""
    held = DEFAULT_SOLVERS[form]().get_tags().solver_tags
    assert form in {held.form, *held.other_forms}
    assert held.form in set(FormKind)


@pytest.mark.parametrize('backend', BACKENDS, ids=lambda klass: klass.__name__)
def test_check_tags_of_every_backend(backend):
    """Test that every backend states what it runs and that only JAX differentiates."""
    tags = backend().get_tags()
    held = tags.backend_tags
    assert (tags.kind, isinstance(held, BackendTags)) == ('backend', True)
    assert held.law_forms
    assert held.time <= set(TimeTag)
    assert held.differentiable == (backend._get_name() == 'jax')


@pytest.mark.parametrize('law', LAWS, ids=lambda klass: klass.__name__)
def test_check_tags_of_every_law(law):
    """Test that every law states one of the seven kinds, a form, and known times and spaces."""
    tags = law.get_tags()
    held = tags.law_tags
    assert tags.kind == 'law'
    assert held.kind in set(LawTag)
    assert held.form
    assert held.time <= set(TimeTag)
    assert held.space <= set(SpaceTag)


@pytest.mark.parametrize('analysis', ANALYSES, ids=lambda function: function.__name__)
def test_check_tags_of_every_analysis(analysis):
    """Test that every analysis carries valid tags, with tags of kinds only for kinds of its family."""
    tags = get_tags(analysis)
    tags._check()
    assert tags.kind == 'analysis'
    family = getattr(sys.modules[analysis.__module__], 'KINDS', ())
    assert set(tags.analysis_tags.kinds) <= set(family)


@pytest.mark.parametrize(
    'experiment',
    [ensemble, calibrate, basin_stability, orbit_diagram, sweep, sensitivity],
    ids=lambda function: function.__name__,
)
def test_check_tags_of_every_experiment(experiment):
    """Test that every experiment carries its experiment tags."""
    tags = get_tags(experiment)
    assert (tags.kind, isinstance(tags.experiment_tags, ExperimentTags)) == ('experiment', True)


@pytest.mark.parametrize('name', list(SAMPLE_SYSTEMS))
def test_check_tags_of_systems_against_the_compiled_problem(name):
    """Test that declared tags agree with the compiled problem, and that `'auto'` picks a solver whose tags fit."""
    system = SAMPLE_SYSTEMS[name]()
    declared = system.get_tags().system_tags
    learned = system.prepare().get_tags().system_tags
    assert system.get_tags().kind == 'system'
    assert learned.form == system.system_._problem.form
    assert declared.laws is None or declared.laws == learned.laws
    assert declared.randomness is None or declared.randomness == learned.randomness
    check_compatible(system.solver_, system)
    assert isinstance(system.solver_, type(Simulation._get_default_solver(system.get_tags())))


def test_check_tags_of_a_stochastic_system_choose_its_solver():
    """Test that a stochastic system of jumps is stochastic before and after it is prepared, and runs on Gillespie."""
    system = _sir(mode='jump')
    assert system.get_tags().system_tags.randomness in {None, 'stochastic'}
    learned = system.prepare().get_tags().system_tags
    assert (learned.randomness, learned.form, type(system.solver_).__name__) == (
        'stochastic',
        'jump process',
        'GillespieSolver',
    )


class DomainElement(Element):
    """Element that declares the state `x` from data, in a given domain."""

    def __init__(self, label, domain=None):
        super().__init__(label)
        self.domain = domain

    def _get_declared(self):
        """Return the state `x` in the domain of the element."""
        return {'x': (0.0, {'kind': 'state', 'domain': self.domain})}


@pytest.mark.parametrize(
    ('domain', 'kind'),
    [
        (RR, 'real'),
        (ZZ, 'integer'),
        (FiniteEnumeratedSet([0, 1]), 'boolean'),
        (FiniteEnumeratedSet([-1, 1]), 'integer'),
        (FiniteEnumeratedSet(['S', 'I']), 'categorical'),
        (CC, 'complex'),
    ],
)
def test_domain_tag_names_the_kind_of_a_sage_set(domain, kind):
    """Test that the domain tag of a state is real, integer, boolean, categorical, or complex by its Sage set."""
    assert DomainElement('cell', domain=domain).get_declarations()['x']['domain_tag'] == kind
