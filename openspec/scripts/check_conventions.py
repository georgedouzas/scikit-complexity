"""Check the conventions of the repository: the package, its tests, and its documentation hide no finding.

Run it from the root of the repository, in the environment of the project, with `pdm run python
openspec/scripts/check_conventions.py`. It prints every finding as `file:line: message` and exits with 1 when it finds
one. It first checks its own readers on planted files, so a reader that stops finding what it should is a finding too.
"""

import ast
import dataclasses
import doctest
import enum
import importlib
import inspect
import multiprocessing
import pkgutil
import re
import sys
import tempfile
import textwrap
import tokenize
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, cast, is_typeddict

SCRIPT = Path('openspec') / 'scripts' / 'check_conventions.py'
FOLDERS = ('src', 'tests', 'docs')
SOURCE = Path('src') / 'skcomplex'
COMPONENT_RECEIVERS = frozenset({'interaction', 'element', 'component', 'system'})
COMPONENT_BASE = re.compile(
    r'(Interaction|Element|Space|System|Law|Solver|Backend|Component|Config|Observer)(\[.*\])?$',
)
COMPUTED_READ_FOLDERS = ('core', 'systems')
TESTS = Path('tests')
README = 'README.md'
USER_GUIDE = Path('docs') / 'overview' / 'user_guide'
PYTHON_BLOCK = re.compile(r'^```python[^\n]*\n(.*?)^```$', re.MULTILINE | re.DOTALL)
SYSTEMS = 'skcomplex.systems'
CATALOG_FUNCTIONS = ('all_systems',)
GENERAL = f'{SYSTEMS}.general'
SUBFIELD_PACKAGE = re.compile(rf'{re.escape(SYSTEMS)}\.[a-z]\w*\.[a-z]\w*')
FAMILY_PACKAGE = re.compile(rf'{re.escape(SYSTEMS)}\.[a-z]\w*\.common\.[a-z]\w*')
SYSTEMS_PATH = re.compile(rf'{re.escape(SYSTEMS)}\.[\w<>.]*[\w>]')
SUBFIELD_PLACEHOLDER = f'{SYSTEMS}.<field>.<subfield>'
CONCEPT_PLACEHOLDER = f'{GENERAL}.<concept>'
GENERATED = Path('docs') / 'generated'
FORBIDDEN = (
    'TYPE' + '_CHECKING',
    'no' + 'qa',
    'type' + ': ignore',
    'no' + 'sec',
)
CONSTANT_NAME = re.compile(r'_*[A-Z][A-Z0-9_]*')
IMPORTS = (ast.Import, ast.ImportFrom)
PROPERTIES = ('property', 'cached_property')
PACKAGE = 'skcomplex'
DUNDER = re.compile(r'__\w+__')
LIBRARY_HOOK = re.compile(r'_[a-z][a-z0-9_]*[a-z0-9]_')
FACTORY_KEYWORD = re.compile(r'\w+_func|latex_name')
UTILS_MODULE = re.compile(r'\._utils$|\.utils\.')
FENCE = re.compile(r'^\s*(```|~~~)')
INLINE_CODE = re.compile('`[^`\n]*`')
CORE_COMPONENTS = USER_GUIDE / 'core_components'
FAMILY_PAGES = {
    'elements.md': 'skcomplex.core.components.elements',
    'interactions.md': 'skcomplex.core.components.interactions',
    'laws.md': 'skcomplex.core.components.laws',
    'spaces.md': 'skcomplex.core.components.spaces',
    'systems.md': 'skcomplex.core.systems',
}
GALLERY = Path('docs') / 'examples'
API_LINK = re.compile(r'\]\[(skcomplex(?:\.\w+)+)\]')
OWN_RECEIVERS = ('self', 'cls', 'super()')
DOCTESTS = doctest.DocTestParser()
LAYOUT_PACKAGES = ('skcomplex.core.',)
LAYOUT_HEAD = ('summary', 'paragraph', 'user guide')
LAYOUT_SECTIONS = ('Args:', 'Attributes:', 'Returns:', 'Raises:', 'Warns:', 'See Also:', 'Examples:')
REQUIRED_SECTIONS = ('See Also:', 'Examples:')
USER_GUIDE_LINE = re.compile(r'Read more in the user guide, under [A-Z][\w ,]*\.')
EXAMPLE_LINES = range(3, 7)
CLASS_PACKAGES = (
    'skcomplex.core.components',
    'skcomplex.core.engine',
    'skcomplex.core.experiments',
    'skcomplex.core.analysis',
)
FIELD_TERMS = (
    'Ant',
    'Ask',
    'Bank',
    'Bid',
    'Bird',
    'Budget',
    'Climate',
    'Contagion',
    'Cow',
    'Credit',
    'Disease',
    'Energy',
    'Epidemic',
    'Firm',
    'Force',
    'Gene',
    'Grass',
    'Heading',
    'Infection',
    'Institution',
    'Market',
    'Neuron',
    'Opinion',
    'Pasture',
    'Predator',
    'Prey',
    'Price',
    'Protein',
    'Quantum',
    'Sheep',
    'Species',
    'Synapse',
    'Temperature',
    'Trade',
    'Traffic',
    'Voter',
    'Wolf',
    'Worker',
)
RUN_SETTINGS = ('until', 'dt', 'observables', 'invariants')
HORIZON_SETTINGS = ('until', 'dt')
MOLECULAR_TERMS = ('rna', 'protein', 'genotype', 'hydrophobicity', 'residue', 'nucleotide')
ALLOWED_MAGIC_READS = frozenset(
    [
        '__init__',
        '__name__',
        '__qualname__',
        '__doc__',
        '__module__',
        '__mro__',
        '__version__',
        '__subclasses__',
    ],
)
SUMMARY_LENGTH = 80
SUFFIXES = (
    'Element',
    'Interaction',
    'Law',
    'Space',
    'System',
    'Solver',
    'Backend',
    'Observer',
    'Result',
    'Pass',
    'Error',
)
KINDS = {suffix: suffix.lower() for suffix in SUFFIXES} | {'Neighborhood': 'neighbourhood'}
COMPONENT_PACKAGES = (
    *(f'skcomplex.core.components.{family}' for family in ('elements', 'interactions', 'laws', 'spaces')),
    'skcomplex.core.systems',
)
SYSTEM_PACKAGES = ('skcomplex.core.systems', SYSTEMS)
SYSTEM_VERBS = ('prepare', 'simulate')
CONCEPT_ROOTS = {
    Path('core') / 'components' / 'laws': ('BaseLaw',),
    Path('core') / 'components' / 'interactions': ('BaseInteraction',),
    Path('core') / 'components' / 'elements': ('BaseElement',),
    Path('core') / 'components' / 'spaces': ('BaseSpace', 'BaseNeighborhood'),
}
CONCEPT_EXCEPTIONS = (Path('core') / 'components' / 'laws' / 'utils',)
SOLVERS = Path('core') / 'engine' / 'solvers'
GUARDED_PACKAGES = ('skcomplex.core', 'skcomplex.systems')
CORE_DEPTH = 3
HOOK_PACKAGES = ('skcomplex.core.components', 'skcomplex.core.systems')
CLOCK_READS = frozenset({'perf_counter', 'perf_counter_ns', 'time', 'time_ns', 'monotonic', 'monotonic_ns'})
TIMED_MARKERS = frozenset({'slow', 'benchmark'})
COLLECTING_METHODS = frozenset({'append', 'extend', 'add'})
GETATTR_ARGUMENTS = 2
HOOK = 'hook'
CORE = 'skcomplex.core'
SOLVER_ROOTS = ('BaseSolver', 'AgentView', 'SystemView')
COMPONENTS_ROOT = Path('core') / 'components'
COMPONENTS_TYPES = 'types.py'
DECLARATION_RECORDS = ('_State', '_Parameter', '_RoleBinding')
COMPONENT_HOOKS = ('apply', '_get_laws')
GENERATED_CLASSES_ALLOWED = {'core/engine/solvers/_mesa.py': 2}
FIELDS = (
    'biology',
    'chemistry',
    'computer_science',
    'economics',
    'engineering',
    'mathematics',
    'physics',
    'social',
)
MOVED_CLASSES = re.compile(
    r'\b(?:HamiltonianInteraction|EulerLagrangeInteraction|GradientInteraction|ExtremalLaw|SimplexSpace|CascadeLaw'
    r'|GeneratorLaw|DissipatorLaw|HilbertSpec|QuantumCompiler|ProductionLaw|SubstitutionLaw|WordElement|PatchElement'
    r'|RewritingCompiler|MatchLaw|GradientStepLaw|FluxLaw|CayleySpace|CayleyVisual|MemoryNeighborhood'
    r'|StateTranslationNeighborhood)\b',
)
TYPE_ARGUMENTS = 3
SERVED_FIELDS = 2
PART_WORD = re.compile(r'(?<![\w`-])parts?(?![\w`-])', re.IGNORECASE)
NAME_WORD = re.compile(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+')
PART_CONTEXT = 120
KEPT_PART_NAMES = frozenset(
    [
        'PARTS',
        'PART_NAMES',
        'Part',
        'PartElement',
        'PartView',
        'Parts',
        'PartsElement',
        'SECOND_PARTS',
        'TOPOLOGY_PARTS',
        '_compile_part',
        '_count_parts',
        '_get_delay_parts',
        '_get_dumbbell_parts',
        '_get_linear_parts',
        '_get_parts',
        '_parts',
        '_split_part',
        'antisymmetric_part',
        'delay_parts',
        'imag_part',
        'n_parts',
        'normal_part',
        'part',
        'parts',
        'real_part',
        'symmetric_part',
        'test_complex_component_is_located_by_its_part',
        'test_complex_equation_and_event_split_into_parts',
        'test_complex_functions_split_into_parts',
        'test_complex_ginzburg_landau_seeds_both_parts',
        'test_complex_value_of_real_state_names_its_imaginary_part',
        'test_group_on_parts_without_a_space_raises_error',
        'test_group_sizes_itself_from_the_parts_of_its_space',
        'test_parts_of_a_random_flow_are_orthogonal_and_sum_to_it',
        'test_point_fit_searches_the_central_part_of_a_scipy_prior',
        'test_prepare_rejects_an_inner_solver_that_lacks_its_part',
        'test_real_state_accepts_complex_value_with_zero_imaginary_part',
        'test_simulation_extend_runs_in_two_parts',
        'test_space_without_sites_has_no_parts',
        'test_split_solver_linear_part_matches_linear_rates',
        'test_symmetric_and_antisymmetric_parts_split_the_velocity_gradient',
        'test_unknown_part_is_rejected',
    ],
)
PART_QUALIFIERS = (
    r'(real|imaginary|complex|symmetric|antisymmetric|traceless|normal|linear|nonlinear|stiff|deterministic|random'
    r'|reversible|irreversible|divergence-free|gradient|curl|cyclic|harmonic|odd|even|positive|negative|integer'
    r'|fractional|constant|periodic|planetary|reciprocal|nonreciprocal|brownian|angular|exchange|transport|collision'
    r'|unique|shared|redundant|synergistic|independent|reader|other|training|validation|test|proliferating|irradiated'
    r'|outer|kept|first|last|adhesion|machine|field|general)'
)
KEPT_PART_PHRASES = tuple(
    re.compile(phrase, re.IGNORECASE)
    for phrase in (
        rf'\b{PART_QUALIFIERS}((,|\s)+(and|or|the|its|{PART_QUALIFIERS}))*\s+parts?\b',
        r'\b(the|has)\s+(two|three|four)\s+parts\b',
        r'\bthe\s+part\s+code\b',
        r'\bby\s+parts\b',
        r'\bin\s+part\b',
        r'\b(take|takes)\s+(no\s+)?part\b',
        r'\bplays?\s+(its\s+own\s+|no\s+)part\b',
        r'\b(is|are|be|not|no|itself|only|one)\s+part\s+(of|in)\b',
        r'\b(a\s+)?part\s+of\s+(it|them|the\s+(data|resource|gross\s+energy|library|market|swarm))\b',
        r'\bmore\s+than\s+its\s+parts\b',
        r'\bparts?:(\s|$)',
        r'\bspace\s+whose\s+parts\b',
        (
            r'\bparts?\s+of\s+(the\s+|a\s+|an\s+|its\s+(own\s+)?|every\s+|each\s+|that\s+|these\s+)?'
            r'(space|lattice|network|complex|cell|surface|face|frame)\b'
        ),
        r'\b(on|off)\s+(the\s+)?parts\b',
        r'\b(space\s+or|tied\s+to\s+no|have\s+the)\s+part\b',
        r'\bpart\s+other\s+than\s+the\s+sites\b',
        r'\bparts?\s+(its|whose)\s+group\b',
        r'\bnumber\s+of\s+(these\s+)?parts\b',
        (
            r'\bparts?\s+of\s+(the\s+|a\s+|an\s+|its\s+|every\s+|each\s+|their\s+)?(word|patch|structure|string|symbol\s+name'
            r'|identifier|path|dotted\s+label|value|matrix|tensor|vector|price|rates?|drift|amplitude|wave\s+function'
            r'|cross-diffusion|evolution|weighted\s+terms?|information|series|interval|program|problem|co-simulation'
            r'|step|trace|convolution|density|initial\s+density|sum|difference|relative\s+displacement|range'
            r'|compilation|engine|watch|technology)\b'
        ),
        r'\bparts\s+or\s+subassemblies\b',
        r'\bwatches\s+of\s+code\s+parts\b',
        r'\b[0-9]+\s+parts\b',
        r'(imaginary|modulus|absolute\s+values?|synerg\w*|redundan\w*)\W(.|\n){0,240}',
        r'(.|\n){0,240}\W(imaginary|modulus|absolute\s+values?|synerg\w*|redundan\w*)\b',
    )
)
BANNED_PHRASES = (
    'in summary',
    'in conclusion',
    'to summarize',
    'it is worth noting',
    "it's worth noting",
    'note that',
    "let's dive",
    'dive into',
    'delve',
    'leverage',
    'seamless',
    'seamlessly',
    'robust',
    'powerful',
    'cutting-edge',
    'unlock',
    'harness',
    'empower',
    'plethora',
    'myriad',
    'a wide range of',
    "in today's",
    'simply',
    'just',
    'easily',
    'magic',
)
VERBS = frozenset(
    [
        'accelerate',
        'accept',
        'accepts',
        'account',
        'accumulate',
        'act',
        'activate',
        'add',
        'adjust',
        'adopt',
        'adopts',
        'advance',
        'align',
        'allocate',
        'append',
        'apply',
        'appraise',
        'arrange',
        'arrive',
        'assemble',
        'assign',
        'attach',
        'average',
        'avoid',
        'balance',
        'barter',
        'bear',
        'begin',
        'bind',
        'binds',
        'borrow',
        'breaks',
        'breed',
        'broadcast',
        'build',
        'burn',
        'buy',
        'call',
        'carries',
        'carry',
        'catch',
        'change',
        'changes',
        'charge',
        'check',
        'choose',
        'claim',
        'clear',
        'climb',
        'close',
        'coerce',
        'collect',
        'collide',
        'combine',
        'combines',
        'commute',
        'compete',
        'compile',
        'compiles',
        'compute',
        'contains',
        'continues',
        'contract',
        'controls',
        'convert',
        'convolve',
        'copy',
        'count',
        'create',
        'cut',
        'decide',
        'declare',
        'declares',
        'decode',
        'defer',
        'deposit',
        'derive',
        'descend',
        'describe',
        'destine',
        'destroy',
        'die',
        'dies',
        'diffuse',
        'digest',
        'dispatch',
        'display',
        'disrupt',
        'divide',
        'draw',
        'drive',
        'drop',
        'duplicate',
        'eat',
        'embed',
        'emit',
        'encode',
        'enter',
        'enumerate',
        'evaluate',
        'evolve',
        'exchange',
        'excludes',
        'execute',
        'expand',
        'expect',
        'extend',
        'feed',
        'feel',
        'feels',
        'fight',
        'fill',
        'filter',
        'find',
        'finish',
        'fire',
        'fit',
        'fits',
        'fix',
        'flatten',
        'flip',
        'fly',
        'follow',
        'forecast',
        'forget',
        'fork',
        'format',
        'gain',
        'gather',
        'get',
        'give',
        'go',
        'graze',
        'grow',
        'handle',
        'happens',
        'harvest',
        'has',
        'herd',
        'hire',
        'hoist',
        'hold',
        'holds',
        'hop',
        'imitate',
        'incubate',
        'increment',
        'infect',
        'infer',
        'influence',
        'initialize',
        'integrate',
        'intensify',
        'interact',
        'interpret',
        'invade',
        'invent',
        'invest',
        'is',
        'iterate',
        'join',
        'jump',
        'jumps',
        'kick',
        'land',
        'lays',
        'learn',
        'leave',
        'lend',
        'ligate',
        'link',
        'live',
        'load',
        'locate',
        'log',
        'lower',
        'make',
        'map',
        'mark',
        'mask',
        'match',
        'measure',
        'merge',
        'mirror',
        'move',
        'moves',
        'multiplies',
        'multiply',
        'mutate',
        'need',
        'negate',
        'nests',
        'note',
        'observe',
        'offer',
        'open',
        'operate',
        'pad',
        'parse',
        'partition',
        'pay',
        'pick',
        'place',
        'plan',
        'play',
        'pluck',
        'populate',
        'predict',
        'prepare',
        'print',
        'produce',
        'project',
        'proliferate',
        'propagate',
        'propose',
        'pull',
        'push',
        'quote',
        'raise',
        'rank',
        'react',
        'read',
        'reads',
        'rebuild',
        'record',
        'recount',
        'recover',
        'redesign',
        'redraw',
        'reduce',
        'regrow',
        'reject',
        'relax',
        'release',
        'remember',
        'remove',
        'rename',
        'renew',
        'repay',
        'replace',
        'replay',
        'replicate',
        'report',
        'reprice',
        'request',
        'reset',
        'resize',
        'resolve',
        'respond',
        'restart',
        'restock',
        'retarget',
        'returns',
        'rewire',
        'rewrite',
        'rotate',
        'run',
        'runs',
        'sample',
        'scale',
        'scatter',
        'schedule',
        'score',
        'scroll',
        'search',
        'searches',
        'secrete',
        'secretes',
        'seed',
        'select',
        'sell',
        'separate',
        'serve',
        'set',
        'settle',
        'shift',
        'shop',
        'simulate',
        'smooth',
        'solve',
        'split',
        'spread',
        'spreads',
        'stalls',
        'start',
        'starves',
        'stay',
        'steer',
        'step',
        'stops',
        'strips',
        'substitute',
        'subtract',
        'sum',
        'sums',
        'supply',
        'support',
        'supports',
        'sweep',
        'swim',
        'swing',
        'switches',
        'tag',
        'take',
        # `to_dataset` converts a result, as `to_numpy` of NumPy and pandas does.
        'to',
        'trade',
        'transfer',
        'translate',
        'transport',
        'travel',
        'triangulates',
        'truncate',
        'tune',
        'turn',
        'type',
        'unpack',
        'unroll',
        'update',
        'visit',
        'vote',
        'wait',
        'waits',
        'walk',
        'walks',
        'wander',
        'wane',
        'warm',
        'warn',
        'wire',
        'work',
        'wrap',
        'write',
    ],
)


def _locate(value: object, root: Path) -> str:
    """Return where a class or a function of the library is defined, as `file:line`, or its module file."""
    try:
        path = Path(str(inspect.getsourcefile(cast(type, value))))
        line = inspect.getsourcelines(cast(type, value))[1]
    except (TypeError, OSError):
        module = importlib.import_module(getattr(value, '__module__', None) or PACKAGE)
        return f'{_relative(Path(str(module.__file__)), root)}:1'
    return f'{_relative(path, root)}:{line}'


def _relative(path: Path, root: Path) -> Path:
    """Return a path relative to the root, or the path itself when it lies outside the root."""
    resolved = path.resolve()
    return resolved.relative_to(root.resolve()) if resolved.is_relative_to(root.resolve()) else path


def _sources(root: Path) -> list[Path]:
    """Return the Python files of the package, its tests, and its documentation, without the generated pages."""
    return [
        path
        for folder in FOLDERS
        for path in sorted((root / folder).rglob('*.py'))
        if not path.relative_to(root).is_relative_to(GENERATED)
    ]


def check_no_source_hides_a_finding(root: Path) -> list[str]:
    """Return every line that imports for type checking only or suppresses a finding of a linter or a type checker."""
    return [
        f'{path.relative_to(root)}:{number}: {word} appears'
        for word in FORBIDDEN
        for path in _sources(root)
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1)
        if word in line
    ]


def _documents(root: Path) -> list[Path]:
    """Return the README and the pages of the user guide, relative to the root."""
    return [Path(README), *sorted(path.relative_to(root) for path in (root / USER_GUIDE).rglob('*.md'))]


def _python_blocks(path: Path) -> list[tuple[int, str]]:
    """Return the Python blocks of a Markdown file, each with the line of the file before its first line."""
    text = path.read_text(encoding='utf-8')
    return [(text.count('\n', 0, match.start(1)), match.group(1)) for match in PYTHON_BLOCK.finditer(text)]


def _imported_names(code: str) -> list[tuple[int, str, str]]:
    """Return what a block of code imports, each as its line in the block, its module, and its name."""
    found: list[tuple[int, str, str]] = []
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom) and node.module:
            found += [(node.lineno, node.module, alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            found += [(node.lineno, alias.name, '') for alias in node.names]
    return found


def _is_allowed_import(module: str, name: str) -> bool:
    """Return whether an import takes a catalog function, a system class from its subfield, or a general realization.

    An analysis of one field and its result may also come from the family package of that field.
    """
    if module == SYSTEMS:
        return name in CATALOG_FUNCTIONS
    if module.startswith(f'{GENERAL}.'):
        return SUBFIELD_PACKAGE.fullmatch(module) is not None
    if FAMILY_PACKAGE.fullmatch(module) is not None:
        return name.islower() or name.endswith('Result')
    if module.startswith(f'{SYSTEMS}.'):
        return SUBFIELD_PACKAGE.fullmatch(module) is not None and name.endswith('System')
    return not (module == 'skcomplex' and name == 'systems')


def check_documents_import_systems_from_their_subfield(root: Path) -> list[str]:
    """Return every import of the README and the user guide beyond the system classes of a subfield."""
    return [
        f'{document}:{start + line}: imports {module} {name} beyond the system classes of a subfield'
        for document in _documents(root)
        for start, code in _python_blocks(root / document)
        for line, module, name in _imported_names(code)
        if not _is_allowed_import(module, name)
    ]


def _is_allowed_path(path: str) -> bool:
    """Return whether a dotted path below the systems names a subfield, a family of a field, or the general package."""
    if path in (SUBFIELD_PLACEHOLDER, GENERAL, CONCEPT_PLACEHOLDER):
        return True
    return SUBFIELD_PACKAGE.fullmatch(path) is not None or FAMILY_PACKAGE.fullmatch(path) is not None


def check_documents_name_only_subfield_packages(root: Path) -> list[str]:
    """Return every line of the README and the user guide that names a path below the systems but a subfield."""
    return [
        f'{document}:{number}: names a path below the systems other than a subfield: {line.strip()}'
        for document in _documents(root)
        for number, line in enumerate((root / document).read_text(encoding='utf-8').splitlines(), start=1)
        if not all(_is_allowed_path(path) for path in SYSTEMS_PATH.findall(line))
    ]


def check_readme_custom_system_runs_from_the_core_alone(root: Path) -> list[str]:
    """Return a finding when the first custom system of the README fails to simulate without the catalog."""
    text = (root / README).read_text(encoding='utf-8')
    start = text.index('### Build a custom system')
    match = PYTHON_BLOCK.search(text, start)
    if match is None:
        return [f'{README}:{text.count(chr(10), 0, start) + 1}: the custom system has no Python block']
    line = text.count('\n', 0, match.start(1))
    code = match.group(1)
    if 'simulate(' not in code:
        return [f'{README}:{line}: the custom system does not call `simulate`']
    check = f"""
import sys
{code}
loaded = [name for name in sys.modules if name == {SYSTEMS!r} or name.startswith({SYSTEMS + '.'!r})]
assert loaded == [], loaded
"""
    process = multiprocessing.get_context('spawn').Process(target=exec, args=(check, {'__name__': '__main__'}))
    process.start()
    process.join()
    if process.exitcode != 0:
        return [f'{README}:{line}: the custom system fails or loads the catalog in a fresh interpreter']
    return []


def _prose_faults(line: str) -> list[str]:
    """Return the semicolons, dashes used as punctuation, and banned phrases of a prose line without inline code."""
    faults = []
    if ';' in line:
        faults.append('semicolon')
    if re.search('[\u2013\u2014]', line) or ' - ' in line.strip()[1:]:
        faults.append('dash')
    lowered = line.lower()
    faults += [phrase for phrase in BANNED_PHRASES if re.search(rf'(?<![\w-]){re.escape(phrase)}(?![\w-])', lowered)]
    return faults


def _markdown_prose(text: str) -> list[tuple[int, str]]:
    """Return the prose lines of a Markdown text with their numbers, leaving out fenced blocks and inline code."""
    lines = []
    in_fence = False
    for number, line in enumerate(text.splitlines(), start=1):
        if FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            lines.append((number, INLINE_CODE.sub('', line)))
    return lines


def _example_prose(text: str) -> list[tuple[int, str]]:
    """Return the prose lines of a gallery example with their numbers: its docstring and its comments."""
    docstring = ast.get_docstring(ast.parse(text), clean=False) or ''
    lines = [(number + 1, line) for number, line in _markdown_prose(docstring)]
    first = len(docstring.splitlines()) + 2
    for number, line in enumerate(text.splitlines()[first:], start=first + 1):
        if line.lstrip().startswith('#') and not line.lstrip().startswith('# %%'):
            lines.append((number, INLINE_CODE.sub('', line.lstrip()[1:])))
    return lines


def _unnatural_lines(root: Path, documents: tuple[str, ...]) -> list[str]:
    """Return every prose line of the documents with a semicolon, a dash, or a banned phrase, as `file:line: faults`."""
    found = []
    for document in documents:
        text = (root / document).read_text(encoding='utf-8')
        prose = _example_prose(text) if document.endswith('.py') else _markdown_prose(text)
        found += [
            f'{document}:{number}: {", ".join(faults)}: {line.strip()}'
            for number, line in prose
            if (faults := _prose_faults(line))
        ]
    return found


def check_documents_read_naturally(root: Path) -> list[str]:
    """Return every prose line of the README, the guide, and the gallery with a semicolon, dash, or banned phrase."""
    gallery = sorted(str(path.relative_to(root)) for path in (root / GALLERY).rglob('*.py'))
    documents = (*(str(path) for path in _documents(root)), 'CONTRIBUTING.md', *gallery)
    return _unnatural_lines(root, documents)


def check_core_components_pages_cover_every_class(root: Path) -> list[str]:
    """Return every public class without a section in its family page, and every import of the catalog there."""
    found = []
    for page, package in FAMILY_PAGES.items():
        path = root / CORE_COMPONENTS / page
        headings = set(re.findall(r'^## (\w+)$', path.read_text(encoding='utf-8'), flags=re.MULTILINE))
        module = importlib.import_module(package)
        classes = [getattr(module, name) for name in module.__all__]
        found += [
            f'{path.relative_to(root)}:1: no section for {item.__name__}'
            for item in classes
            if isinstance(item, type)
            and not inspect.isabstract(item)
            and item.__name__ not in headings
            and not (dataclasses.is_dataclass(item) and item.__bases__ == (object,))
        ]
        for start, block in _python_blocks(path):
            found += [
                f'{path.relative_to(root)}:{start + line}: imports {module_name}'
                for line, module_name, _ in _imported_names(block)
                if module_name == SYSTEMS or module_name.startswith(f'{SYSTEMS}.')
            ]
    general = root / CORE_COMPONENTS / 'general.md'
    headings = set(re.findall(r'^## (\w+)$', general.read_text(encoding='utf-8'), flags=re.MULTILINE))
    for concept in pkgutil.iter_modules(importlib.import_module(GENERAL).__path__):
        module = importlib.import_module(f'{GENERAL}.{concept.name}')
        found += [
            f'{general.relative_to(root)}:1: no section for {name}' for name in module.__all__ if name not in headings
        ]
    return found


def check_troubleshooting_covers_every_error(root: Path) -> list[str]:
    """Return every public error class of the core without a section in the troubleshooting page."""
    page = root / USER_GUIDE / 'troubleshooting.md'
    headings = set(re.findall(r'^## (\w+)$', page.read_text(encoding='utf-8'), flags=re.MULTILINE))
    module = importlib.import_module('skcomplex.core.errors')
    errors = [
        name
        for name, item in vars(module).items()
        if isinstance(item, type)
        and issubclass(item, Exception)
        and not issubclass(item, Warning)
        and item.__module__ == module.__name__
        and not name.startswith('_')
    ]
    if not errors:
        return [f'{page.relative_to(root)}:1: the core defines no error class']
    return [f'{page.relative_to(root)}:1: no section for {name}' for name in errors if name not in headings]


def _is_private(name: str) -> bool:
    """Return whether a name is private, leaving out dunder names and the throwaway name `_`."""
    return name.startswith('_') and name != '_' and DUNDER.fullmatch(name) is None


def _private_uses(code: str) -> list[tuple[int, str]]:
    """Return every call or attribute read of a private name in a block of code, as its line and its expression.

    A name that the block defines itself, such as a hook of a subclass or its own helper, may be read through `self`,
    `cls`, or `super()`, and a function it defines may be called.
    """
    tree = ast.parse(code)
    defined = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)}
    nodes = list(ast.walk(tree))
    attributes = [
        (node.lineno, ast.unparse(node))
        for node in nodes
        if isinstance(node, ast.Attribute)
        and _is_private(node.attr)
        and not (node.attr in defined and ast.unparse(node.value) in OWN_RECEIVERS)
    ]
    calls = [
        (node.lineno, node.func.id)
        for node in nodes
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and _is_private(node.func.id)
        and node.func.id not in defined
    ]
    return sorted(attributes + calls)


def _docstring_examples(path: Path) -> list[tuple[int, str]]:
    """Return the doctest examples of the docstrings of a module, each with the line of the file before it."""
    examples = []
    for node in ast.walk(_read_tree(path)):
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        docstring = ast.get_docstring(node, clean=False)
        if docstring and '>>>' in docstring:
            start = node.body[0].lineno - 1
            examples += [(start + example.lineno, example.source) for example in DOCTESTS.get_examples(docstring)]
    return examples


def check_documents_show_only_public_names(root: Path) -> list[str]:
    """Return every private name that a docstring example, a document, or a gallery example calls or reads."""
    samples = [(path, *sample) for path in sorted((root / 'src').rglob('*.py')) for sample in _docstring_examples(path)]
    samples += [(root / document, *block) for document in _documents(root) for block in _python_blocks(root / document)]
    samples += [(path, 0, path.read_text(encoding='utf-8')) for path in sorted((root / GALLERY).rglob('*.py'))]
    return [
        f'{path.relative_to(root)}:{start + line}: uses the private name {name}'
        for path, start, code in samples
        for line, name in _private_uses(code)
    ]


def _imported_modules(path: Path, package: str) -> list[tuple[int, str]]:
    """Return the absolute names of the modules that a source file of a package imports, each with its line."""
    found: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, alias.name) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package.split('.')[: len(package.split('.')) - node.level + 1] if node.level else []
            module = '.'.join([*base, *([node.module] if node.module else [])])
            found += [(node.lineno, module)] + [(node.lineno, f'{module}.{alias.name}') for alias in node.names]
    return found


def check_api_reference_matches_public_names(root: Path) -> list[str]:
    """Return every public module without an `__all__`, export it does not bind, and API link to no public name.

    The API reference documents exactly the `__all__` of each public module, so a module without one, or a link of a
    page or a docstring to a name that no `__all__` exports, would let the reference and the public surface drift.
    """
    source = root / 'src'
    exports = _public_exports(source)
    found = [
        f'{path.relative_to(root)}:1: {fault}' for path in _public_modules(source) for fault in _export_faults(path)
    ]
    pages = [*sorted((root / 'docs').rglob('*.md')), (root / README), *sorted(source.rglob('*.py'))]
    for page in pages:
        for line, target in _api_links(page.read_text(encoding='utf-8')):
            if not _is_public_target(target, exports):
                found.append(f'{page.relative_to(root)}:{line}: links {target}, which no __all__ exports')
    return found


def _public_modules(source: Path) -> list[Path]:
    """Return the modules of the sources that the API reference documents, those with no private part in their path."""
    return [
        path
        for path in sorted(source.rglob('*.py'))
        if not any(part.startswith('_') for part in path.relative_to(source).parts[:-1])
        and (path.name == '__init__.py' or not path.name.startswith('_'))
    ]


def _module_name(path: Path, source: Path) -> str:
    """Return the dotted name of a module of the sources."""
    parts = path.relative_to(source).with_suffix('').parts
    return '.'.join(parts[:-1] if parts[-1] == '__init__' else parts)


def _read_exports(tree: ast.Module) -> list[str] | None:
    """Return the names that the `__all__` of a module lists, or `None` when it has none."""
    for node in tree.body:
        if isinstance(node, ast.AnnAssign | ast.Assign) and node.value is not None:
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            if any(isinstance(target, ast.Name) and target.id == '__all__' for target in targets):
                return list(ast.literal_eval(node.value))
    return None


def _bound_names(tree: ast.Module) -> set[str]:
    """Return the names that the top level of a module binds, by definition, assignment, or import."""
    names = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.TypeAlias):
            names.add(ast.unparse(node.name))
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            names.update(name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name))
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names.update((alias.asname or alias.name).split('.')[0] for alias in node.names)
    return names


def _export_faults(path: Path) -> list[str]:
    """Return the faults of the `__all__` of a public module: a missing `__all__`, or an export it does not bind."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    exported = _read_exports(tree)
    if exported is None:
        return ['a public module without an __all__']
    bound = _bound_names(tree)
    return [f'exports {name}, which it does not bind' for name in exported if name not in bound]


def _public_exports(source: Path) -> dict[str, set[str]]:
    """Return the names that the `__all__` of every public module of the sources lists, by dotted module name."""
    return {
        _module_name(path, source): set(_read_exports(ast.parse(path.read_text(encoding='utf-8'))) or [])
        for path in _public_modules(source)
    }


def _api_links(text: str) -> list[tuple[int, str]]:
    """Return every link of a text to an object of the library, such as `[stability][skcomplex.core.analysis.x]`."""
    return [(text.count('\n', 0, match.start()) + 1, match.group(1)) for match in API_LINK.finditer(text)]


def _is_public_target(target: str, exports: dict[str, set[str]]) -> bool:
    """Return whether a dotted name is a public module, or a name its `__all__` exports with public attributes."""
    parts = target.split('.')
    for end in range(len(parts), 0, -1):
        module = '.'.join(parts[:end])
        if module in exports:
            rest = parts[end:]
            return not rest or (rest[0] in exports[module] and not any(part.startswith('_') for part in rest[1:]))
    return False


def check_core_never_imports_the_systems(root: Path) -> list[str]:
    """Return every import of `skcomplex.systems` by a module under `src/skcomplex/core`."""
    source = root / 'src'
    return [
        f'{path.relative_to(root)}:{line}: imports {module}'
        for path in sorted((source / 'skcomplex' / 'core').rglob('*.py'))
        for line, module in _imported_modules(path, '.'.join(path.relative_to(source).parent.parts))
        if module == SYSTEMS or module.startswith(f'{SYSTEMS}.')
    ]


def _foreign_private_imports(source: Path, packages: tuple[str, ...]) -> list[tuple[Path, int, str]]:
    """Return every private name a module of the packages imports from another package of the core.

    A package of the core is a subpackage of `skcomplex.core` with its own subpackages, such as the engine. The root
    modules of the core, such as its types, are shared by every package. A module of `skcomplex.systems` belongs to no
    package of the core, so every private name it imports from one is foreign.
    """
    found = []
    for package in packages:
        for path in sorted((source / package.replace('.', '/')).rglob('*.py')):
            parts = path.relative_to(source).parent.parts
            own = parts[:CORE_DEPTH]
            for line, module in _imported_modules(path, '.'.join(parts)):
                pieces = module.split('.')
                if (
                    len(pieces) <= CORE_DEPTH
                    or tuple(pieces[:CORE_DEPTH]) == own
                    or pieces[:2] != ['skcomplex', 'core']
                ):
                    continue
                if not (source / '/'.join(pieces[:CORE_DEPTH])).is_dir():
                    continue
                if _is_private(pieces[-1]) and not (source / '/'.join(pieces)).with_suffix('.py').is_file():
                    found.append((path, line, module))
    return found


def check_no_package_imports_a_private_name_of_another(root: Path) -> list[str]:
    """Return every private name a module of the core or of the systems imports from another package of the core."""
    source = root / 'src'
    return [
        f'{path.relative_to(root)}:{line}: imports the private name {module}'
        for path, line, module in _foreign_private_imports(source, GUARDED_PACKAGES)
    ]


def _package_of(module: str, source: Path) -> str:
    """Return the package of the library that a dotted name belongs to.

    It is the package of the core that holds it, such as `skcomplex.core.engine`, the core itself for its root modules,
    `skcomplex.systems` for every module of the systems, and the name itself outside the library.
    """
    pieces = module.split('.')
    if pieces[:2] == ['skcomplex', 'systems']:
        return SYSTEMS
    if pieces[:2] != ['skcomplex', 'core']:
        return module
    if len(pieces) > CORE_DEPTH - 1 and (source / '/'.join(pieces[:CORE_DEPTH])).is_dir():
        return '.'.join(pieces[:CORE_DEPTH])
    return CORE


def _class_definitions(tree: ast.Module) -> Iterator[tuple[str, list[str], set[str]]]:
    """Return every class of a module with the names of its bases and the private names it defines.

    The private names are its methods, its class attributes, and the attributes its methods set on `self`. A protocol
    describes objects of other libraries, such as the nodes of a reservoir, so it defines none.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or 'Protocol' in map(_base_name, node.bases):
            continue
        names = set()
        for item in node.body:
            if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                names.add(item.name)
                names.update(
                    target.attr
                    for target in ast.walk(item)
                    if isinstance(target, ast.Attribute)
                    and isinstance(target.ctx, ast.Store)
                    and ast.unparse(target.value) == 'self'
                )
            elif isinstance(item, ast.Assign | ast.AnnAssign):
                targets = item.targets if isinstance(item, ast.Assign) else [item.target]
                names.update(target.id for target in targets if isinstance(target, ast.Name))
        yield node.name, [_base_name(base) for base in node.bases], {name for name in names if _is_private(name)}


def _hook_classes(classes: dict[str, tuple[str, list[str]]]) -> set[str]:
    """Return the classes whose private names are hooks: those of the hook packages and every class derived from one.

    The root modules of the core hold the shared bases of every class, so their private names are hooks, but a class
    derived from them is not a hook class for that.
    """
    hooks = {name for name, (package, _) in classes.items() if package in HOOK_PACKAGES}
    grown = True
    while grown:
        added = {name for name, (_, bases) in classes.items() if name not in hooks and hooks.intersection(bases)}
        hooks |= added
        grown = bool(added)
    return hooks


def _receiver_name(node: ast.expr) -> str | None:
    """Return the name a receiver is read from, such as `Layout` of `Layout` and `PassCompiler` of `PassCompiler()`."""
    if isinstance(node, ast.Call):
        node = node.func
    return node.id if isinstance(node, ast.Name) else None


def _private_owners(
    modules: list[tuple[Path, str, ast.Module]],
    source: Path,
) -> tuple[dict[str, str], dict[str, set[str]]]:
    """Return the package of every class, `HOOK` for a hook class, and the owners of every private name of a class.

    The private names of the classes users extend, the components and the systems of the core with every class derived
    from them wherever it lives, and the bases of the root modules of the core, are the hooks through which the library
    drives what users write, so their owner is `HOOK`.
    """
    classes: dict[str, tuple[str, list[str]]] = {}
    definitions: list[tuple[str, str, set[str]]] = []
    for _, module, tree in modules:
        for name, bases, names in _class_definitions(tree):
            classes[name] = (_package_of(module, source), bases)
            definitions.append((name, _package_of(module, source), names))
    hooks = _hook_classes(classes) | {name for name, (package, _) in classes.items() if package == CORE}
    defined: dict[str, set[str]] = {}
    for name, package, names in definitions:
        for item in names:
            defined.setdefault(item, set()).add(HOOK if name in hooks else package)
    return {name: HOOK if name in hooks else package for name, (package, _) in classes.items()}, defined


def _foreign_private_reads(source: Path, packages: tuple[str, ...]) -> list[tuple[Path, int, str]]:
    """Return every private attribute a module of the packages reads on a class of another package.

    Hooks may be read by every package, and any other private name of the engine, the analysis, the experiments or the
    systems only inside its package. A receiver that names an imported class belongs to that class. Any other receiver
    belongs to the classes that define the name, and is foreign only when none of them is a hook class or a class of
    the reader's package, so the check reports no read of a name it cannot place.
    """
    modules = [
        (path, _module_name(path, source), _read_tree(path))
        for package in packages
        for path in sorted((source / package.replace('.', '/')).rglob('*.py'))
    ]
    classes, defined = _private_owners(modules, source)
    found = []
    for path, module, tree in modules:
        own = _package_of(module, source)
        bindings = _imported_bindings(tree, module, path.name == '__init__.py')
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute) or not _is_private(node.attr):
                continue
            if ast.unparse(node.value) in (*OWN_RECEIVERS, 'type(self)'):
                continue
            receiver = _receiver_name(node.value)
            bound = receiver is not None and receiver in bindings and receiver in classes
            owners = {classes[receiver]} if bound and receiver is not None else defined.get(node.attr, set())
            if owners and HOOK not in owners and own not in owners:
                found.append((path, node.lineno, f'{ast.unparse(node.value)}.{node.attr}'))
    return found


def check_no_package_reads_a_private_attribute_of_another(root: Path) -> list[str]:
    """Return every private method or attribute a module reads on a class of another package of the library."""
    return [
        f'{path.relative_to(root)}:{line}: reads the private attribute {name} of another package'
        for path, line, name in _foreign_private_reads(root / 'src', GUARDED_PACKAGES)
    ]


def _learned_defaults(path: Path) -> list[tuple[int, str]]:
    """Return every class attribute of a module that gives a learned attribute, one ending in `_`, a default value.

    An annotation alone declares the type of what `_prepare` sets and is no default.
    """
    found = []
    for node in ast.walk(_read_tree(path)):
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, ast.Assign):
                targets = item.targets
            elif isinstance(item, ast.AnnAssign) and item.value is not None:
                targets = [item.target]
            else:
                continue
            found += [
                (item.lineno, f'{node.name}.{target.id}')
                for target in targets
                if isinstance(target, ast.Name) and target.id.endswith('_') and target.id.strip('_')
                if DUNDER.fullmatch(target.id) is None
            ]
    return found


def _computed_reads(path: Path) -> list[tuple[int, str]]:
    """Return every `getattr` of a module that reads a component of the library by a computed name.

    The receiver is `self` in a class derived from a component, a law, or an engine class, named by its suffix, or a
    variable named for a component, `interaction`, `element`, `component`, or `system`. A literal name, such as
    `getattr(problem, 'states', None)`, is no computed read, and a view of the agents of a run is no component.
    """
    found = []
    for owner in ast.walk(_read_tree(path)):
        if not isinstance(owner, ast.Module | ast.ClassDef):
            continue
        bases = [ast.unparse(base) for base in owner.bases] if isinstance(owner, ast.ClassDef) else []
        component = any(COMPONENT_BASE.search(base) for base in bases)
        nested = [item for item in owner.body if isinstance(item, ast.ClassDef)]
        calls = [
            node
            for item in owner.body
            if item not in nested
            for node in ast.walk(item)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'getattr'
        ]
        for node in calls:
            if (
                len(node.args) < GETATTR_ARGUMENTS
                or isinstance(node.args[1], ast.Constant)
                or not isinstance(node.args[0], ast.Name)
            ):
                continue
            receiver = node.args[0].id
            if receiver in COMPONENT_RECEIVERS or (receiver == 'self' and component):
                found.append((node.lineno, f'{receiver}.{ast.unparse(node.args[1])}'))
    return found


def check_no_component_parameter_is_read_by_a_computed_name(root: Path) -> list[str]:
    """Return every read of a component of the core or the general systems by a computed attribute name.

    The library reads the parameters of a component through `get_params` or `_get_law_params`, as scikit-learn reads
    an estimator, never through `getattr` by a name it computes.
    """
    return [
        f'{path.relative_to(root)}:{line}: reads {name} by a computed name, read it through get_params instead'
        for folder in COMPUTED_READ_FOLDERS
        for path in sorted((root / SOURCE / folder).rglob('*.py'))
        for line, name in _computed_reads(path)
    ]


def check_no_class_gives_a_learned_attribute_a_default(root: Path) -> list[str]:
    """Return every class of the library that gives a learned attribute a default, so it exists before `prepare`."""
    return [
        f'{path.relative_to(root)}:{line}: {name} has a class default, but only `_prepare` sets a learned attribute'
        for path in sorted((root / SOURCE).rglob('*.py'))
        for line, name in _learned_defaults(path)
    ]


def check_shared_packages_hold_only_subpackages(root: Path) -> list[str]:
    """Return every loose module at the root of `systems/general` or of a field `common`."""
    systems = root / SOURCE / 'systems'
    roots = [systems / 'general', *sorted(path.parent for path in systems.glob('*/common/__init__.py'))]
    return [
        f'{path.relative_to(root)}:1: loose module at the root of a shared package'
        for package in roots
        for path in sorted(package.glob('*.py'))
        if path.name != '__init__.py'
    ]


def _public_classes() -> list[type]:
    """Return the public classes of the component packages of the core, without typed dictionaries."""
    found: dict[str, type] = {}
    for package in COMPONENT_PACKAGES:
        module = importlib.import_module(package)
        for item in module.__all__:
            value = getattr(module, item)
            if isinstance(value, type) and not is_typeddict(value):
                found[item] = value
    return list(found.values())


def _named_classes(path: Path) -> tuple[set[str], set[str]]:
    """Return the names a core module uses in its code, and the names of the bases of the classes it defines."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    bases = {
        base.id
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        for base in node.bases
        if isinstance(base, ast.Name)
    }
    return names, bases


def _is_structural_base(klass: type, classes: list[type]) -> bool:
    """Return whether a class is a base, by its name or because another public class of the core subclasses it."""
    return klass.__name__.startswith('Base') or any(
        other is not klass and issubclass(other, klass) for other in classes
    )


def _is_handled_by_type(klass: type, modules: dict[Path, tuple[set[str], set[str]]]) -> bool:
    """Return whether a core module other than its own and those of its subclasses names a class in its code."""
    own = Path(str(importlib.import_module(klass.__module__).__file__))
    return any(
        klass.__name__ in names and klass.__name__ not in bases
        for path, (names, bases) in modules.items()
        if path.resolve() != own.resolve()
    )


def check_core_components_obey_the_placement_rule(root: Path) -> list[str]:
    """Return every public class of the core components that is neither a base nor a class the engine names.

    The core holds bases, primitives the engine handles by their type, and the operators the engine generates. A recipe
    goes to `skcomplex.systems.general`, to the common package of its field, or to the module of its system.
    """
    core = root / SOURCE / 'core'
    modules = {path: _named_classes(path) for path in sorted(core.rglob('*.py'))}
    classes = _public_classes()
    return [
        f'{_locate(klass, root)}: {klass.__name__} is a recipe, not a core class'
        for klass in sorted(classes, key=lambda klass: klass.__name__)
        if not (_is_structural_base(klass, classes) or _is_handled_by_type(klass, modules))
    ]


def _read_tree(path: Path) -> ast.Module:
    """Return the syntax tree of a Python file."""
    return ast.parse(path.read_text(encoding='utf-8'))


def _assigned_name(node: ast.stmt) -> str | None:
    """Return the one name a module assignment binds, or nothing for another statement."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _constant_name(node: ast.stmt) -> str | None:
    """Return the name a module constant binds, or nothing for another statement."""
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Tuple):
        names = [item.id if isinstance(item, ast.Name) else '' for item in node.targets[0].elts]
        return ', '.join(names) if all(CONSTANT_NAME.fullmatch(name) for name in names) else None
    name = _assigned_name(node)
    return name if name is not None and CONSTANT_NAME.fullmatch(name) else None


def _read_names(node: ast.AST) -> set[str]:
    """Return the plain names an expression or a statement reads."""
    return {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}


def _is_docstring(node: ast.stmt) -> bool:
    """Return whether a statement is a bare string, as a docstring is."""
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _derived_indices(body: list[ast.stmt]) -> dict[int, int]:
    """Return the module assignments whose value reads a definition of the module, with the last statement they read.

    A derived value reads a class or a function of its module, or another derived value, so it cannot sit above it.
    """
    defined: dict[str, int] = {}
    derived: dict[int, int] = {}
    for index, node in enumerate(body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined[node.name] = index
            continue
        name = _assigned_name(node)
        value = getattr(node, 'value', None)
        read = [defined[read] for read in _read_names(value) if read in defined] if value is not None else []
        if name is not None and read:
            derived[index] = max(read)
            defined[name] = index
    return derived


def _misplaced_constants(path: Path) -> list[str]:
    """Return every module constant of a file that is private or does not lead its module, as `file:line: name`."""
    body = _read_tree(path).body
    last_import = max((index for index, node in enumerate(body) if isinstance(node, IMPORTS)), default=-1)
    derived = _derived_indices(body)
    found: list[str] = []
    for index, node in enumerate(body):
        name = _constant_name(node)
        if name is None:
            continue
        if name.startswith('_'):
            found.append(f'{path}:{node.lineno}: {name} is private')
        if index in derived:
            above = [other for other in range(derived[index] + 1, index) if other not in derived]
        else:
            above = [
                other
                for other in range(index)
                if not (
                    (other == 0 and _is_docstring(body[other]))
                    or other <= last_import
                    or (_constant_name(body[other]) is not None and other not in derived)
                )
            ]
        if above:
            found.append(f'{path}:{node.lineno}: {name} sits below line {body[above[0]].lineno}')
    return found


def _blank_and_comment_lines(path: Path) -> tuple[set[int], set[int]]:
    """Return the blank lines and the lines holding a comment of a Python file, read from its tokens."""
    blank: set[int] = set()
    comments: set[int] = set()
    with tokenize.open(path) as stream:
        previous = 0
        for token in tokenize.generate_tokens(stream.readline):
            if token.type == tokenize.COMMENT:
                comments.add(token.start[0])
            elif token.type == tokenize.NL and token.start[0] != previous:
                blank.add(token.start[0])
            if token.type not in (tokenize.NL, tokenize.INDENT, tokenize.DEDENT):
                previous = token.end[0]
    return blank, comments


def _constant_gaps(path: Path) -> list[str]:
    """Return every gap of a block of module constants, as `file:line: what`."""
    body = _read_tree(path).body
    blank, comments = _blank_and_comment_lines(path)
    found: list[str] = []
    for index, node in enumerate(body):
        name = _constant_name(node)
        if name is None:
            continue
        follows = index > 0 and _constant_name(body[index - 1]) is not None
        start = (body[index - 1].end_lineno or node.lineno) + 1 if follows else node.lineno
        lines = range(start, (node.end_lineno or node.lineno) + 1)
        found += [f'{path}:{line}: blank line in the block of {name}' for line in lines if line in blank]
        found += [f'{path}:{line}: comment in the block of {name}' for line in lines if line in comments]
        if not follows and node.lineno - 1 in comments:
            found.append(f'{path}:{node.lineno - 1}: comment above the block of {name}')
        if index + 1 < len(body) and _is_docstring(body[index + 1]):
            found.append(f'{path}:{body[index + 1].lineno}: attribute docstring of {name}')
    return found


def _imported_bindings(tree: ast.Module, module: str, is_package: bool) -> dict[str, str]:
    """Return the names a module binds by its imports, each with the dotted name it binds."""
    package = module if is_package else module.rpartition('.')[0]
    bindings: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bindings[alias.asname or alias.name.partition('.')[0]] = (
                    alias.name if alias.asname else alias.name.partition('.')[0]
                )
        elif isinstance(node, ast.ImportFrom):
            base = package.split('.')[: len(package.split('.')) - node.level + 1] if node.level else []
            source = '.'.join([*base, *([node.module] if node.module else [])])
            for alias in node.names:
                bindings[alias.asname or alias.name] = f'{source}.{alias.name}'
    return bindings


def _is_compiled(node: ast.FunctionDef, bindings: dict[str, str]) -> bool:
    """Return whether a function carries a decorator of Numba, in any import form."""
    for decorator in node.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        while isinstance(target, ast.Attribute):
            target = target.value
        if isinstance(target, ast.Name) and bindings.get(target.id, '').split('.')[0] == 'numba':
            return True
    return False


def _read_targets(node: ast.AST, bindings: dict[str, str], module: str, local: set[str]) -> set[str]:
    """Return the dotted names of the module functions a statement reads, of its own module or imported."""
    found: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            if child.id in local:
                found.add(f'{module}.{child.id}')
            elif child.id in bindings:
                found.add(bindings[child.id])
        elif isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name) and child.value.id in bindings:
            found.add(f'{bindings[child.value.id]}.{child.attr}')
    return found


def _function_readers(source: Path) -> tuple[dict[str, set[str]], dict[str, ast.FunctionDef], set[str], set[str]]:
    """Return the readers of every module function of the sources, its definition, the compiled ones, and `__all__`.

    A reader is named `module.Name` for a class or a function, and `module:line` for another module statement.
    """
    readers: dict[str, set[str]] = {}
    functions: dict[str, ast.FunctionDef] = {}
    compiled: set[str] = set()
    exported: set[str] = set()
    for path in sorted(source.rglob('*.py')):
        module = _module_name(path, source)
        tree = _read_tree(path)
        bindings = _imported_bindings(tree, module, path.name == '__init__.py')
        local = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                functions[f'{module}.{node.name}'] = node
                if _is_compiled(node, bindings):
                    compiled.add(f'{module}.{node.name}')
            if _assigned_name(node) == '__all__':
                exported |= {
                    item.value
                    for item in ast.walk(node)
                    if isinstance(item, ast.Constant) and isinstance(item.value, str)
                }
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for part, reader in _reading_parts(node, module):
                for target in _read_targets(part, bindings, module, local):
                    if target != reader:
                        readers.setdefault(target, set()).add(reader)
    return readers, functions, compiled, exported


def _reading_parts(node: ast.stmt, module: str) -> list[tuple[ast.AST, str]]:
    """Return the parts of a module statement that read names, each with the reader it stands for.

    The methods of a class read as the class. Its other statements run when the class is built, so they read as a value,
    `module:line`, as a module statement does, and so do the defaults of the arguments of its methods, such as the
    default observables of a system, which hold their functions as a class attribute did.
    """
    if isinstance(node, ast.FunctionDef):
        return [(node, f'{module}.{node.name}')]
    if not isinstance(node, ast.ClassDef):
        return [(node, f'{module}:{node.lineno}')]
    parts: list[tuple[ast.AST, str]] = []
    for child in node.body:
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
            defaults = [default for default in [*child.args.defaults, *child.args.kw_defaults] if default is not None]
            parts += [(default, f'{module}:{default.lineno}') for default in defaults]
            parts += [(statement, f'{module}.{node.name}') for statement in [*child.decorator_list, *child.body]]
        else:
            parts.append((child, f'{module}:{child.lineno}'))
    return parts


def _class_readers(name: str, readers: dict[str, set[str]], functions: dict[str, ast.FunctionDef]) -> set[str]:
    """Return the classes that read a module function, directly or through other private module functions."""
    found: set[str] = set()
    seen = {name}
    pending = [name]
    while pending:
        for reader in readers.get(pending.pop(), set()):
            if reader in seen or ':' in reader:
                continue
            seen.add(reader)
            if reader not in functions:
                found.add(reader)
            elif reader.rpartition('.')[2].startswith('_'):
                pending.append(reader)
    return found


def _is_value_read(name: str, readers: dict[str, set[str]], functions: dict[str, ast.FunctionDef]) -> bool:
    """Return whether a module value reads a module function, directly or through other private module functions."""
    seen = {name}
    pending = [name]
    while pending:
        for reader in readers.get(pending.pop(), set()):
            if ':' in reader:
                return True
            if reader in functions and reader not in seen and reader.rpartition('.')[2].startswith('_'):
                seen.add(reader)
                pending.append(reader)
    return False


def _unowned_functions(source: Path, packages: tuple[str, ...]) -> list[str]:
    """Return every module function of the packages that a class should own, or that no package re-exports."""
    readers, functions, compiled, exported = _function_readers(source)
    found: list[str] = []
    for name, node in functions.items():
        module, _, function = name.rpartition('.')
        if not module.startswith(packages) or name in compiled:
            continue
        if function.startswith('_'):
            classes = _class_readers(name, readers, functions)
            derived = _is_value_read(name, readers, functions)
            if classes and not derived:
                found.append(f'{module}:{node.lineno}: {function} is read by {", ".join(sorted(classes))}')
        elif '._' in f'.{module}' and function not in exported and not UTILS_MODULE.search(module):
            found.append(f'{module}:{node.lineno}: {function} is public in a private module and not re-exported')
    return found


def _is_property(node: ast.FunctionDef) -> bool:
    """Return whether a method is a property, or its setter or deleter."""
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Name) and decorator.id in PROPERTIES:
            return True
        if isinstance(decorator, ast.Attribute) and decorator.attr in ('setter', 'getter', 'deleter', *PROPERTIES):
            return True
    return False


def _foreign_names(module: str, qualname: str) -> set[str]:
    """Return the names that the bases of a class from another library define."""
    value: object = importlib.import_module(module)
    for part in qualname.split('.'):
        value = getattr(value, part, None)
    if not isinstance(value, type):
        return set()
    return {name for base in value.__mro__[1:] if not base.__module__.startswith(PACKAGE) for name in vars(base)}


def _methods(tree: ast.Module) -> list[tuple[str, ast.FunctionDef]]:
    """Return every method of a module, each with the qualified name of its class."""
    found: list[tuple[str, ast.FunctionDef]] = []
    pending: list[tuple[str, ast.stmt]] = [('', node) for node in tree.body]
    while pending:
        prefix, node = pending.pop(0)
        if isinstance(node, ast.ClassDef):
            qualname = f'{prefix}{node.name}'
            for child in node.body:
                if isinstance(child, ast.FunctionDef):
                    found.append((qualname, child))
                elif isinstance(child, ast.ClassDef):
                    pending.append((f'{qualname}.', child))
    return found


def _is_exempt_method(name: str) -> bool:
    """Return whether a method name is a magic method or a hook a library calls by a fixed name, as `_eval_`."""
    return bool(DUNDER.fullmatch(name) or LIBRARY_HOOK.fullmatch(name))


def _nonverb_methods(path: Path, module: str) -> list[str]:
    """Return every method of a module whose name does not begin with a verb, as `file:line: Class.method`."""
    found: list[str] = []
    foreign: dict[str, set[str]] = {}
    for qualname, node in _methods(_read_tree(path)):
        if _is_exempt_method(node.name) or _is_property(node) or node.name.strip('_').split('_')[0] in VERBS:
            continue
        if qualname not in foreign:
            foreign[qualname] = _foreign_names(module, qualname)
        if node.name not in foreign[qualname]:
            found.append(f'{path}:{node.lineno}: {qualname}.{node.name}')
    return found


def _sage_function_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Return the names that bind Sage's function factory, and the names that bind a Sage module."""
    factories: set[str] = set()
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or '').startswith('sage'):
            factories |= {alias.asname or alias.name for alias in node.names if alias.name == 'function'}
        elif isinstance(node, ast.Import):
            modules |= {alias.asname or alias.name for alias in node.names if alias.name.startswith('sage')}
    return factories, modules


def _factory_calls(path: Path) -> list[str]:
    """Return every call of Sage's function factory that defines a library function, as `file:line`."""
    tree = _read_tree(path)
    factories, modules = _sage_function_names(tree)
    found: list[str] = []
    for statement in tree.body:
        top = not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for node in ast.walk(statement):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            is_factory = (isinstance(target, ast.Name) and target.id in factories) or (
                isinstance(target, ast.Attribute)
                and target.attr == 'function'
                and isinstance(target.value, ast.Name)
                and target.value.id in modules
            )
            hooks = [keyword.arg for keyword in node.keywords if keyword.arg and FACTORY_KEYWORD.fullmatch(keyword.arg)]
            if is_factory and (top or hooks):
                found.append(f'{path}:{node.lineno}: function factory {"at module level" if top else ", ".join(hooks)}')
    return found


def _python_files(folders: tuple[str, ...], root: Path) -> list[Path]:
    """Return the Python files of the checked folders, without the generated pages."""
    return [
        path
        for folder in folders
        for path in sorted((root / folder).rglob('*.py'))
        if not path.relative_to(root).is_relative_to(GENERATED)
    ]


def _checked_modules(packages: tuple[str, ...], root: Path) -> list[tuple[Path, str]]:
    """Return the modules of the checked packages, each with its dotted name."""
    source = root / 'src'
    folders = tuple(str(Path('src', *package.split('.'))) for package in packages)
    return [(path, _module_name(path, source)) for path in _python_files(folders, root)]


def check_module_constants_lead_their_module(root: Path) -> list[str]:
    """Return every module constant that is private or sits outside the block after the imports or what it reads."""
    return [line for path in _python_files(FOLDERS, root) for line in _misplaced_constants(path.relative_to(root))]


def check_constant_blocks_hold_no_gap(root: Path) -> list[str]:
    """Return every blank line, comment, or attribute docstring in or right above a block of constants."""
    return [line for path in _python_files(FOLDERS, root) for line in _constant_gaps(path.relative_to(root))]


def check_classes_own_the_functions_they_read(root: Path) -> list[str]:
    """Return every module function a class reads that is no method, apart from kernels and helpers of functions."""
    found = []
    for line in _unowned_functions(root / 'src', (PACKAGE,)):
        module, _, rest = line.partition(':')
        path = Path('src', *module.split('.'))
        found.append(f'{path / "__init__.py" if (root / path).is_dir() else path.with_suffix(".py")}:{rest}')
    return found


def check_methods_begin_with_a_verb(root: Path) -> list[str]:
    """Return every method that does not begin with a verb, apart from magic methods, library hooks, and properties."""
    modules = _checked_modules((PACKAGE,), root)
    return [line for path, module in modules for line in _nonverb_methods(path.relative_to(root), module)]


def check_symbolic_functions_are_builtin_subclasses(root: Path) -> list[str]:
    """Return every call of Sage's function factory but one that declares an unknown function inside a function."""
    modules = _checked_modules((PACKAGE,), root)
    return [line for path, _ in modules for line in _factory_calls(path.relative_to(root))]


def _library_modules(packages: tuple[str, ...]) -> Iterator[ModuleType]:
    """Return every module of the packages, the packages themselves first."""
    for name in packages:
        package = importlib.import_module(name)
        yield package
        for info in pkgutil.walk_packages(package.__path__, f'{name}.'):
            yield importlib.import_module(info.name)


def _reserved_values(module: ModuleType) -> list[str]:
    """Return the element classes of a module whose constructors take a reserved name as a value of their own."""
    element = importlib.import_module('skcomplex.core.components.elements').Element
    found = []
    for klass in vars(module).values():
        if not (isinstance(klass, type) and issubclass(klass, element) and klass.__module__ == module.__name__):
            continue
        if '__init__' not in vars(klass):
            continue
        parameters = inspect.signature(klass).parameters
        for name in ('n_members', 'space', 'values'):
            if name in parameters and parameters[name].default is not None:
                found.append(f'{module.__name__}.{klass.__name__} takes {name} as a value of its own')
    return found


def check_elements_keep_reserved_names_for_settings(root: Path) -> list[str]:
    """Return every element class of the systems whose constructor takes `n_members`, `space`, or `values`."""
    del root
    return [line for module in _library_modules(('skcomplex.systems',)) for line in _reserved_values(module)]


def _own_classes(module: ModuleType) -> Iterator[tuple[str, type]]:
    """Return the name and the class of every class a module defines itself."""
    for name, value in vars(module).items():
        if inspect.isclass(value) and value.__module__ == module.__name__:
            yield name, value


def check_components_prepare_and_never_apply(root: Path) -> list[str]:
    """Return every component class that has a public `apply` or the old hook `_get_laws`.

    A component, such as an element or an interaction, only prepares. Engine classes, such as solvers, also apply.
    """
    component = importlib.import_module('skcomplex.core.components.base').BaseComponent
    return [
        f'{_locate(value, root)}: {module.__name__}.{name} has {hook}'
        for module in _library_modules((*CLASS_PACKAGES, *SYSTEM_PACKAGES))
        for name, value in _own_classes(module)
        if issubclass(value, component)
        for hook in COMPONENT_HOOKS
        if hasattr(value, hook)
    ]


def check_systems_prepare_and_simulate(root: Path) -> list[str]:
    """Return every public system class that lacks `prepare` or `simulate`."""
    return [
        f'{_locate(value, root)}: {module.__name__}.{name} lacks {verb}'
        for module in _library_modules(SYSTEM_PACKAGES)
        for name, value in _own_classes(module)
        if name.endswith('System') and not name.startswith('_')
        for verb in SYSTEM_VERBS
        if not callable(getattr(value, verb, None))
    ]


def _importable_modules(package: str, skipped: Callable[[str], bool]) -> Iterator[ModuleType]:
    """Return every module of a package that imports, leaving out the names the predicate skips."""
    loaded = importlib.import_module(package)
    names = [loaded.__name__] + [info.name for info in pkgutil.walk_packages(loaded.__path__, f'{package}.')]
    for name in names:
        if skipped(name):
            continue
        try:
            yield importlib.import_module(name)
        except ImportError:
            continue


def _hand_written(cls: type) -> list[str]:
    """Return the magic methods a class defines itself in source code, leaving out those Python generates.

    Dataclasses generate methods, and from Python 3.14 the annotations of a class compile to `__annotate_func__`.
    """
    source = str(Path(str(importlib.import_module(PACKAGE).__file__)).parent)
    names = []
    for name, value in vars(cls).items():
        if not (name.startswith('__') and name.endswith('__')) or not callable(value) or name == '__annotate_func__':
            continue
        code = getattr(value, '__code__', None)
        if code is not None and code.co_filename.startswith(source):
            names.append(name)
    return names


def check_core_names_carry_no_field_term(root: Path) -> list[str]:
    """Return every public name of a package of `skcomplex.core.components` that contains a term of a field."""
    found = []
    for module in _library_modules(CLASS_PACKAGES):
        if not module.__name__.startswith('skcomplex.core.components'):
            continue
        for name in getattr(module, '__all__', []):
            terms = sorted(set(re.findall('[A-Z][a-z]*', name)) & set(FIELD_TERMS))
            if terms:
                found.append(f'{_locate(getattr(module, name), root)}: {module.__name__}.{name} holds {terms}')
    return found


def check_no_package_exports_a_molecular_name(root: Path) -> list[str]:
    """Return every name of RNA, proteins, or hydrophobicity that the core, the engine, or the analysis exports."""
    prefixes = ('skcomplex.core.components', 'skcomplex.core.engine', 'skcomplex.core.analysis')
    return [
        f'{_locate(getattr(module, name), root)}: {module.__name__}.{name} is a molecular name'
        for module in _library_modules(CLASS_PACKAGES)
        if module.__name__.startswith(prefixes)
        for name in getattr(module, '__all__', [])
        if any(
            term in re.sub(r'[^a-z]', ' ', re.sub(r'([A-Z])', r' \1', name).lower()).split() for term in MOLECULAR_TERMS
        )
    ]


def check_no_class_defines_magic_methods(root: Path) -> list[str]:
    """Return every class of the library that defines a magic method but `__init__`."""
    found = []
    for module in _library_modules(CLASS_PACKAGES):
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__:
                continue
            extra = set(_hand_written(cls)) - {'__init__'}
            if extra:
                found.append(f'{_locate(cls, root)}: {cls.__qualname__} defines {sorted(extra)}')
    return found


def check_no_module_calls_a_magic_method(root: Path) -> list[str]:
    """Return every read of a magic method such as `__new__` or `__getitem__` of an object by the library."""
    return [
        f'{path.relative_to(root)}:{number}: reads {name}'
        for path in sorted((root / SOURCE).rglob('*.py'))
        for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), start=1)
        for name in re.findall(r'\.(__[a-z_]+__)\b', line)
        if name not in ALLOWED_MAGIC_READS
    ]


def _core_modules(root: Path) -> Iterator[tuple[Path, str, ast.Module]]:
    """Return the path, the dotted name, and the syntax tree of every module of the core and the shared recipes."""
    source = root / SOURCE
    for path in sorted([*(source / 'core').rglob('*.py'), *(source / 'systems' / 'general').rglob('*.py')]):
        yield path.relative_to(root), _module_name(path, source.parent), _read_tree(path)


def _docstrings(root: Path) -> Iterator[tuple[str, str, str, bool]]:
    """Return the place, the dotted name, the docstring, and the publicity of every docstring of `skcomplex.core`.

    The walk descends into classes, not into functions.
    """
    for path, module, tree in _core_modules(root):
        yield from _walk_docstrings(tree, path, module, public=True)


def _walk_docstrings(node: ast.AST, path: Path, name: str, *, public: bool) -> Iterator[tuple[str, str, str, bool]]:
    """Return the place, the dotted name, the docstring, and the publicity of a node and of the definitions in it."""
    docstring = ast.get_docstring(node) if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef) else None
    if docstring:
        line = node.lineno if isinstance(node, ast.ClassDef | ast.FunctionDef) else 1
        yield f'{path}:{line}', name, docstring, public
    if isinstance(node, ast.Module | ast.ClassDef):
        for child in node.body:
            if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                is_public = public and not child.name.startswith('_')
                yield from _walk_docstrings(child, path, f'{name}.{child.name}', public=is_public)


def _public_definitions(root: Path, kind: type[ast.stmt]) -> Iterator[tuple[str, str, str, str]]:
    """Return the place, the dotted name, the name, and the docstring of every top-level public class or function."""
    for path, module, tree in _core_modules(root):
        for node in tree.body:
            if not isinstance(node, kind) or not isinstance(node, ast.ClassDef | ast.FunctionDef):
                continue
            docstring = ast.get_docstring(node)
            if docstring and not node.name.startswith('_'):
                yield f'{path}:{node.lineno}', f'{module}.{node.name}', node.name, docstring


def _prose_lines(docstring: str) -> list[str]:
    """Return the prose lines of a docstring, stripped, with doctest code and inline code removed.

    A doctest block runs from a line that starts with `>>>` to the next blank line, so its outputs are exempt too.
    """
    lines = []
    in_code = False
    for line in docstring.splitlines():
        stripped = line.strip()
        if stripped.startswith(('>>>', '...')):
            in_code = True
        elif not stripped:
            in_code = False
        lines.append('' if in_code else stripped)
    text = re.sub('`[^`]*`', lambda match: '\n' * match.group().count('\n'), '\n'.join(lines))
    return text.splitlines()


def check_docstring_summaries_are_short(root: Path) -> list[str]:
    """Return every docstring of `skcomplex.core` whose summary line is longer than 80 characters."""
    return [
        f'{place}: the summary of {name} is {len(docstring.splitlines()[0])} characters long'
        for place, name, docstring, _ in _docstrings(root)
        if len(docstring.splitlines()[0]) > SUMMARY_LENGTH
    ]


def check_docstrings_read_naturally(root: Path) -> list[str]:
    """Return every docstring of the core with a semicolon, and every public one with a dash or a banned phrase."""
    found = []
    for place, name, docstring, public in _docstrings(root):
        for line in _prose_lines(docstring):
            faults = _prose_faults(line) if public else ['semicolon'] * (';' in line)
            if faults:
                found.append(f'{place}: {name}: {", ".join(faults)}: {line}')
    return found


def check_class_summaries_name_their_kind(root: Path) -> list[str]:
    """Return every public class that names no kind after an article, and every summary that holds a field term."""
    found = []
    for place, name, short, docstring in _public_definitions(root, ast.ClassDef):
        summary = docstring.splitlines()[0]
        kind = next((word for suffix, word in KINDS.items() if short.endswith(suffix)), None)
        if not summary.startswith(('A ', 'An ')) or (kind is not None and kind not in summary.lower()):
            found.append(f'{place}: {name}: {summary}')
    definitions = [*_public_definitions(root, ast.ClassDef), *_public_definitions(root, ast.FunctionDef)]
    for place, name, _, docstring in definitions:
        words = {word.lower() for word in re.findall('[A-Za-z]+', docstring.splitlines()[0])}
        terms = sorted(term for term in FIELD_TERMS if term.lower() in words)
        if terms:
            found.append(f'{place}: {name} holds {terms}')
    return found


def check_docstrings_say_main_public_methods(root: Path) -> list[str]:
    """Return every docstring that calls the main public methods verbs."""
    return [
        f'{place}: {name} says verbs'
        for place, name, docstring, _ in _docstrings(root)
        if re.search(r'\bverbs?\b', docstring, flags=re.IGNORECASE)
    ]


def _layout_faults(docstring: str) -> list[str]:
    """Return what the docstring of a public class or function lacks of the layout of the core."""
    lines = docstring.splitlines()
    headers = [line for line in lines if line in LAYOUT_SECTIONS]
    head = '\n'.join(lines[: lines.index(headers[0])] if headers else lines)
    blocks = [block.strip() for block in head.split('\n\n') if block.strip()]
    faults = []
    if len(blocks) != len(LAYOUT_HEAD) or '\n' in blocks[0]:
        faults.append('no summary line, one paragraph, and a link to the user guide')
    if not USER_GUIDE_LINE.fullmatch(blocks[-1]):
        faults.append('no link to the user guide')
    if headers != sorted(set(headers), key=LAYOUT_SECTIONS.index):
        faults.append('sections out of order')
    faults += [f'no {section.removesuffix(":")}' for section in REQUIRED_SECTIONS if section not in headers]
    return faults


def _example_faults(docstring: str) -> list[str]:
    """Return what makes the Examples section of a docstring long or built on a class of its own."""
    _, found, examples = docstring.partition('\nExamples:\n')
    lines = [line.strip() for line in examples.splitlines() if line.strip()]
    faults = []
    if found and len(lines) not in EXAMPLE_LINES:
        faults.append(f'an example of {len(lines)} lines')
    if any(re.match(r'(>>>|\.\.\.) +class ', line) for line in lines):
        faults.append('an example that defines a class')
    return faults


def _layout_definitions(root: Path) -> Iterator[tuple[str, str, str, str]]:
    """Return every public class and function of the packages that follow the layout of the core."""
    for definition in [*_public_definitions(root, ast.ClassDef), *_public_definitions(root, ast.FunctionDef)]:
        if definition[1].startswith(LAYOUT_PACKAGES):
            yield definition


def check_docstrings_follow_the_layout(root: Path) -> list[str]:
    """Return every public class or function of the layout packages whose docstring breaks the layout."""
    return [
        f'{place}: {name}: {", ".join(faults)}'
        for place, name, _, docstring in _layout_definitions(root)
        if (faults := _layout_faults(docstring))
    ]


def check_examples_are_short(root: Path) -> list[str]:
    """Return every public class or function of the layout packages with a long example or one built on a class."""
    return [
        f'{place}: {name}: {", ".join(faults)}'
        for place, name, _, docstring in _layout_definitions(root)
        if (faults := _example_faults(docstring))
    ]


def check_every_error_is_raised_in_the_library(root: Path) -> list[str]:
    """Return every error class that the library never builds, nor a subclass of it, where it reports a failure."""
    errors = importlib.import_module('skcomplex.core.errors')
    paths = (root / SOURCE).rglob('*.py')
    source = '\n'.join(path.read_text(encoding='utf-8') for path in paths if path.name != 'errors.py')
    base = errors.SkcomplexError
    return [
        f'{_locate(item, root)}: {name} is never raised'
        for name, item in vars(errors).items()
        if isinstance(item, type)
        and issubclass(item, base)
        and not item.__subclasses__()
        and not re.search(rf'(?<!class )\b{name}\(|\berror={name}\b', source)
    ]


def check_every_dataclass_is_frozen(root: Path) -> list[str]:
    """Return every dataclass of the core that is not frozen, and every result that derives from a base."""
    found = []
    for module in _importable_modules('skcomplex.core', lambda _: False):
        for value in vars(module).values():
            own = isinstance(value, type) and value.__module__ == module.__name__
            if not own or not isinstance(value, type) or not dataclasses.is_dataclass(value):
                continue
            based = value.__name__.endswith('Result') and value.__bases__ != (object,)
            if based or not cast(Any, value).__dataclass_params__.frozen:
                found.append(f'{_locate(value, root)}: {module.__name__}.{value.__qualname__}')
    return found


def _record_faults(value: type) -> list[str]:
    """Return how a private dataclass breaks the rule of private records, as words.

    A private record derives from nothing, has no `_check`, and no `Spec` suffix. A private subclass of a base
    implements the contract of that base, so it may have a `_check`.
    """
    faults = []
    if value.__bases__ == (object,) and '_check' in vars(value):
        faults.append('has a _check')
    if value.__name__.endswith('Spec'):
        faults.append('has the Spec suffix')
    return faults


def check_private_records_are_plain(root: Path) -> list[str]:
    """Return every private dataclass of the library with a `_check` of its own or the suffix `Spec`."""
    return [
        f'{_locate(value, root)}: {module.__name__}.{value.__qualname__} {", ".join(faults)}'
        for module in _importable_modules(PACKAGE, lambda _: False)
        for value in vars(module).values()
        if isinstance(value, type)
        and value.__module__ == module.__name__
        and value.__name__.startswith('_')
        and dataclasses.is_dataclass(value)
        and (faults := _record_faults(value))
    ]


def check_no_spec_exists(root: Path) -> list[str]:
    """Return every class or type alias of the library named with the suffix `Spec`, and a `BaseSpec` in the base.

    The library has no spec. A value is a plain frozen dataclass named for what it is, as in scikit-learn.
    """
    found = []
    for path in sorted((root / SOURCE).rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            name = node.name if isinstance(node, ast.ClassDef) else None
            if isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
                name = node.name.id
            if name is not None and name.endswith('Spec'):
                found.append(f'{path.relative_to(root)}:{cast(ast.stmt, node).lineno}: {name} has the suffix Spec')
    if hasattr(importlib.import_module('skcomplex.core.base'), 'BaseSpec'):
        found.append(f'{SOURCE / "core" / "base.py"}:1: BaseSpec exists')
    return found


def check_enums_and_protocols_live_in_their_modules(root: Path) -> list[str]:
    """Return every enum outside an `enums` module and every protocol outside a `types` module, public or private."""

    def skipped(name: str) -> bool:
        """Return whether a module is a system module."""
        return name.startswith('skcomplex.systems')

    def misplaced(value: type, module: str) -> bool:
        """Return whether an enum or a protocol is defined outside the module of its kind."""
        if issubclass(value, enum.Enum):
            return not module.endswith(('.enums', '._enums'))
        return getattr(value, '_is_protocol', False) and not module.endswith(('.types', '._types'))

    return [
        f'{_locate(value, root)}: {module.__name__}.{value.__qualname__}'
        for module in _importable_modules(PACKAGE, skipped)
        for value in vars(module).values()
        if inspect.isclass(value) and value.__module__ == module.__name__ and misplaced(value, module.__name__)
    ]


def check_every_base_derives_from_the_root(root: Path) -> list[str]:
    """Return every class named `Base*` outside the systems that derives from neither root of the core.

    The roots are `_BaseEstimator`, the root of `BaseConfig` and `BaseComponent`, and the frozen dataclasses, such as
    `BaseLaw` and `BaseProblem`, which derive from no base.
    """
    estimator = importlib.import_module('skcomplex.core.base')._BaseEstimator
    return [
        f'{_locate(value, root)}: {module.__name__}.{name}'
        for module in _importable_modules(PACKAGE, lambda name: name.startswith('skcomplex.systems'))
        for name, value in vars(module).items()
        if inspect.isclass(value)
        and value.__module__ == module.__name__
        and name.lstrip('_').startswith('Base')
        and not issubclass(value, estimator | BaseException)
        and not (dataclasses.is_dataclass(value) and cast(Any, value).__dataclass_params__.frozen)
    ]


def _generated_classes(root: Path) -> dict[str, list[int]]:
    """Return the `__signature__` assignments and the calls of `type` with three arguments of a source tree."""
    found: dict[str, list[int]] = {}
    for path in sorted(root.rglob('*.py')):
        lines = []
        for node in ast.walk(ast.parse(path.read_text())):
            is_call = isinstance(node, ast.Call) and getattr(node.func, 'id', None) == 'type'
            is_type = is_call and len(cast(ast.Call, node).args) == TYPE_ARGUMENTS
            is_signature = '__signature__' in {getattr(node, 'attr', None), getattr(node, 'value', None)}
            if is_type or is_signature:
                lines.append(cast(ast.expr, node).lineno)
        if lines:
            found[path.relative_to(root).as_posix()] = sorted(lines)
    return found


def check_library_generates_no_classes_of_components(root: Path) -> list[str]:
    """Return every `__signature__` assignment and every class built with `type` but the agents of Mesa."""
    found = _generated_classes(root / SOURCE)
    return [
        f'{SOURCE / path}:{lines[0]}: {len(lines)} generated classes or signatures'
        for path, lines in found.items()
        if len(lines) != GENERATED_CLASSES_ALLOWED.get(path)
    ] + [
        f'{SOURCE / path}:1: expected {count} generated classes of Mesa agents'
        for path, count in GENERATED_CLASSES_ALLOWED.items()
        if path not in found
    ]


def _part_words(text: str, first: int) -> Iterator[tuple[int, str]]:
    """Return the line and the text of every use of part in a text that no kept phrase covers.

    The text starts at the line `first`. A kept phrase may run over the end of a line, since prose wraps.
    """
    flat = text.replace('\n', ' ')
    for match in PART_WORD.finditer(flat):
        start, end = match.span()
        window = (max(0, start - PART_CONTEXT), end + PART_CONTEXT)
        kept = any(
            found.start() <= start and found.end() >= end
            for phrase in KEPT_PART_PHRASES
            for found in phrase.finditer(flat, *window)
        )
        if not kept:
            line = first + text.count('\n', 0, start)
            yield line, text.splitlines()[line - first].strip()


def _part_names(path: Path) -> Iterator[tuple[int, str]]:
    """Return the line and the name of every class, function, argument, or assigned name with the word part."""
    for node in ast.walk(_read_tree(path)):
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            name = node.name
        elif isinstance(node, ast.arg):
            name = node.arg
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            name = node.id
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            name = node.attr
        else:
            continue
        words = {word.lower() for word in NAME_WORD.findall(name)}
        if words & {'part', 'parts'} and name not in KEPT_PART_NAMES:
            yield node.lineno, name


def _code_free(line: str) -> str:
    """Return a line of prose with its inline code replaced by the word `code`."""
    return INLINE_CODE.sub('code', line)


def _docstring_prose(path: Path) -> Iterator[tuple[int, str]]:
    """Return every docstring of a module with the line of its first line, its doctests and inline code removed."""
    for node in ast.walk(_read_tree(path)):
        body = getattr(node, 'body', None)
        if not isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) or not body:
            continue
        if not _is_docstring(body[0]):
            continue
        constant = cast(ast.Constant, cast(ast.Expr, body[0]).value)
        lines = []
        in_code = False
        for line in str(constant.value).splitlines():
            stripped = line.strip()
            in_code = stripped.startswith(('>>>', '...')) or (in_code and bool(stripped))
            lines.append('' if in_code else _code_free(line))
        yield constant.lineno, '\n'.join(lines)


def _comment_prose(path: Path) -> Iterator[tuple[int, str]]:
    """Return every comment of a module with its line and inline code removed."""
    with path.open('rb') as file:
        for token in tokenize.tokenize(file.readline):
            if token.type == tokenize.COMMENT:
                yield token.start[0], _code_free(token.string)


def _page_prose(path: Path) -> str:
    """Return the prose of a Markdown page, line for line, with fenced blocks blanked and inline code replaced."""
    return '\n'.join(_code_free(line) for _, line in _markdown_prose_lines(path.read_text(encoding='utf-8')))


def _markdown_prose_lines(text: str) -> list[tuple[int, str]]:
    """Return every line of a Markdown text with its number, with the lines of fenced blocks blank."""
    lines = []
    in_fence = False
    for number, line in enumerate(text.splitlines(), start=1):
        if FENCE.match(line):
            in_fence = not in_fence
            lines.append((number, ''))
        else:
            lines.append((number, '' if in_fence else line))
    return lines


def _parts_of(root: Path, sources: list[Path], tests: list[Path], pages: list[Path]) -> list[str]:
    """Return every use of part for a component in names, docstrings, comments, and pages, as `file:line: text`."""
    found = []
    for path in [*sources, *tests]:
        named = _part_names(path)
        found += [f'{path.relative_to(root)}:{line}: part names a component: {item}' for line, item in named]
    for path in sources:
        prose = [*_docstring_prose(path), *_comment_prose(path)]
        found += [
            f'{path.relative_to(root)}:{line}: part names a component: {text}'
            for first, block in prose
            for line, text in _part_words(block, first)
        ]
    for path in pages:
        found += [
            f'{path.relative_to(root)}:{line}: part names a component: {text}'
            for line, text in _part_words(_page_prose(path), 1)
        ]
    return found


def check_components_are_not_called_parts(root: Path) -> list[str]:
    """Return every name, docstring, comment, or page line that calls a building block of a system a part."""
    sources = sorted((root / SOURCE).rglob('*.py'))
    tests = sorted((root / TESTS).rglob('*.py'))
    pages = [root / README, root / 'CONTRIBUTING.md', *sorted((root / 'docs' / 'overview').rglob('*.md'))]
    return _parts_of(root, sources, tests, pages)


def _relative_imports(path: Path) -> set[Path]:
    """Return the modules that a module imports relatively, through a package's re-exports too."""
    found = set()
    for node in ast.parse(path.read_text()).body:
        if not isinstance(node, ast.ImportFrom) or node.level == 0:
            continue
        target = path.parents[node.level - 1].joinpath(*(node.module or '').split('.'))
        modules = {target / f'{alias.name}.py' for alias in node.names} if node.module is None else set()
        found |= {module for module in modules if module.is_file()}
        if target.with_suffix('.py').is_file():
            found.add(target.with_suffix('.py'))
        elif (target / '__init__.py').is_file():
            names = {alias.name for alias in node.names}
            for item in ast.parse((target / '__init__.py').read_text()).body:
                if isinstance(item, ast.ImportFrom) and item.level == 1 and names & {a.name for a in item.names}:
                    found.add(target.joinpath(*str(item.module).split('.')).with_suffix('.py'))
    return found


def _field_imports(path: Path, field: Path) -> set[Path]:
    """Return the modules of a field that a module imports relatively, through a package's re-exports too."""
    return {module for module in _relative_imports(path) if module.is_relative_to(field) and module != path}


def _defines_topics(node: ast.ClassDef) -> bool:
    """Return whether a class body gives the class variable `_topics`, which makes the class a system class."""
    return any(
        isinstance(item, ast.Assign) and any(getattr(target, 'id', None) == '_topics' for target in item.targets)
        for item in node.body
    )


def _run_setting_attributes(path: Path) -> list[tuple[int, str, str]]:
    """Return every run setting that a system class of a module gives as a class attribute, with its line and class."""
    found = []
    for node in _read_tree(path).body:
        if not isinstance(node, ast.ClassDef) or not node.name.endswith('System'):
            continue
        for item in node.body:
            if isinstance(item, ast.Assign):
                targets = item.targets
            elif isinstance(item, ast.AnnAssign) and item.value is not None:
                targets = [item.target]
            else:
                continue
            found += [
                (item.lineno, node.name, target.id)
                for target in targets
                if isinstance(target, ast.Name) and target.id in RUN_SETTINGS
            ]
    return found


def check_systems_take_run_settings_as_parameters(root: Path) -> list[str]:
    """Return every run setting that a ready-made system gives as a class attribute, not a constructor parameter."""
    return [
        f'{path.relative_to(root)}:{line}: {name} gives the run setting {setting} as a class attribute'
        for path in sorted((root / SOURCE / 'systems').rglob('*.py'))
        for line, name, setting in _run_setting_attributes(path)
    ]


def _horizon_faults(path: Path) -> list[tuple[int, str, str]]:
    """Return every system class of a module that takes a run setting or leaves its default horizon unstated.

    A system takes no `until` or `dt` in its constructor, since `simulate` takes the horizon, and a system that sets
    the class attribute `_horizon` states it in a sentence of its docstring that names `simulate()`.
    """
    found = []
    for node in _read_tree(path).body:
        if not isinstance(node, ast.ClassDef) or not node.name.endswith('System'):
            continue
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name == '__init__':
                arguments = [*item.args.args, *item.args.kwonlyargs]
                found += [
                    (item.lineno, node.name, f'takes the run setting {argument.arg}')
                    for argument in arguments
                    if argument.arg in HORIZON_SETTINGS
                ]
        horizons = [
            item
            for item in node.body
            if isinstance(item, ast.Assign)
            and any(getattr(target, 'id', None) == '_horizon' for target in item.targets)
        ]
        if horizons and '`simulate()`' not in (ast.get_docstring(node) or ''):
            found.append((horizons[0].lineno, node.name, 'sets _horizon without stating it with `simulate()`'))
    return found


def check_systems_state_default_horizon(root: Path) -> list[str]:
    """Return every ready-made system that takes `until` or `dt`, or sets `_horizon` without stating it."""
    return [
        f'{path.relative_to(root)}:{line}: {name} {fault}'
        for path in sorted((root / SOURCE / 'systems').rglob('*.py'))
        for line, name, fault in _horizon_faults(path)
    ]


def _chain_class(node: ast.expr, classes: dict[str, str]) -> str | None:
    """Return the class that a chain of calls such as `LorenzSystem().prepare()` starts from, through bound names."""
    while isinstance(node, ast.Call | ast.Attribute):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return node.func.id
        node = node.func if isinstance(node, ast.Call) else node.value
    return classes.get(node.id) if isinstance(node, ast.Name) else None


def _bare_horizons(path: Path) -> list[tuple[int, str, float]]:
    """Return every `simulate` call of an example that gives a bare number horizon, with its line, class, and end."""
    tree = _read_tree(path)
    numbers = _module_numbers(tree)
    statements = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Assign) and len(node.targets) == 1),
        key=lambda node: node.lineno,
    )
    calls = sorted(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'simulate'
        ),
        key=lambda node: node.lineno,
    )
    found = []
    for call in calls:
        classes: dict[str, str] = {}
        for statement in statements:
            target = statement.targets[0]
            if statement.lineno <= call.lineno and isinstance(target, ast.Name):
                bound = _chain_class(statement.value, classes)
                if bound is not None:
                    classes[target.id] = bound
        keywords = {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg}
        horizon = keywords.get('horizon', call.args[0] if call.args else None)
        end = None if horizon is None else _number(horizon, numbers)
        name = _chain_class(call.func.value, classes) if isinstance(call.func, ast.Attribute) else None
        if end is not None and name is not None:
            found.append((call.lineno, name, end))
    return found


def _module_numbers(tree: ast.Module) -> dict[str, float]:
    """Return the numbers that the module level of an example binds to names, single or unpacked from a tuple."""
    numbers: dict[str, float] = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        target, value = node.targets[0], node.value
        pairs = (
            list(zip(target.elts, value.elts, strict=True))
            if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple) and len(target.elts) == len(value.elts)
            else [(target, value)]
        )
        for name, item in pairs:
            number = _number(item, numbers)
            if isinstance(name, ast.Name) and number is not None:
                numbers[name.id] = number
    return numbers


def _number(node: ast.expr, numbers: dict[str, float]) -> float | None:
    """Return the value of a number, a bound name, or arithmetic of them, or `None` for any other expression."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name):
        return numbers.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = _number(node.operand, numbers)
        return None if operand is None else -operand
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub | ast.Mult | ast.Div):
        left, right = _number(node.left, numbers), _number(node.right, numbers)
        if left is None or right is None or (isinstance(node.op, ast.Div) and right == 0):
            return None
        operations = {ast.Add: left + right, ast.Sub: left - right, ast.Mult: left * right}
        return operations.get(type(node.op), left / right if right else None)
    return None


def _default_horizons(path: Path) -> list[tuple[int, str]]:
    """Return the line and the name of every class of a module that sets `_horizon`."""
    return [
        (item.lineno, node.name)
        for node in ast.walk(_read_tree(path))
        if isinstance(node, ast.ClassDef)
        for item in node.body
        if (isinstance(item, ast.Assign) and any(getattr(target, 'id', None) == '_horizon' for target in item.targets))
        or (isinstance(item, ast.AnnAssign) and getattr(item.target, 'id', None) == '_horizon')
    ]


def check_systems_keep_no_default_horizon(root: Path) -> list[str]:
    """Return every class of the source or the gallery that keeps a default horizon in `_horizon`."""
    return [
        f'{path.relative_to(root)}:{line}: {name} keeps a default horizon in `_horizon`, so a run would end at a time '
        'its call does not state; the call passes `horizon`'
        for folder in (SOURCE, GALLERY)
        for path in sorted((root / folder).rglob('*.py'))
        for line, name in _default_horizons(path)
    ]


def _system_builds(path: Path) -> list[tuple[int, str, str]]:
    """Return every system class of a module that defines `prepare` or sets `system_`, with its line and the fault.

    A system class returns the `System` it builds from `_build_system`, which `BaseSystem._prepare` prepares and keeps
    as `system_`, so it neither writes `prepare` nor sets `system_` itself.
    """
    found = []
    for node in _read_tree(path).body:
        if not isinstance(node, ast.ClassDef) or not node.name.endswith('System'):
            continue
        for item in node.body:
            if not isinstance(item, ast.FunctionDef):
                continue
            if item.name == 'prepare':
                found.append((item.lineno, node.name, 'defines prepare'))
            found += [
                (target.lineno, node.name, f'sets system_ in {item.name}')
                for statement in ast.walk(item)
                if isinstance(statement, ast.Assign | ast.AnnAssign | ast.AugAssign)
                for target in (statement.targets if isinstance(statement, ast.Assign) else [statement.target])
                if isinstance(target, ast.Attribute)
                and target.attr == 'system_'
                and isinstance(target.value, ast.Name)
                and target.value.id == 'self'
            ]
    return found


def check_systems_build_only_in_build_system(root: Path) -> list[str]:
    """Return every system class outside the core that defines `prepare` or sets `system_` instead of returning it.

    A ready-made system returns its `System` from `_build_system`, as the class rules of the systems say.
    """
    core = root / SOURCE / 'core'
    paths = [path for folder in FOLDERS for path in sorted((root / folder).rglob('*.py'))]
    return [
        f'{path.relative_to(root)}:{line}: {name} {fault}, but a system returns its System from _build_system'
        for path in paths
        if not path.is_relative_to(core) and not path.is_relative_to(root / GENERATED)
        for line, name, fault in _system_builds(path)
    ]


def _defines_system(path: Path) -> bool:
    """Return whether a module defines a system class."""
    return any(isinstance(node, ast.ClassDef) and _defines_topics(node) for node in ast.parse(path.read_text()).body)


def _owners(field: Path) -> dict[Path, set[Path]]:
    """Return the system modules that reach every other private module of a field, through modules defining none.

    Public modules, such as the `types` module of a subfield, are part of the interface and serve no single system. A
    module of `common` that another module of `common` imports belongs to a shared family, such as the force tables of
    an external engine, and serves no single system either.
    """
    modules = [path for path in sorted(field.rglob('_*.py')) if path.name != '__init__.py']
    imports = {path: _field_imports(path, field) for path in modules}
    systems = {path for path in modules if _defines_system(path)}
    common = field / 'common'
    family = {
        module
        for path in modules
        if path.is_relative_to(common)
        for module in imports[path]
        if module.is_relative_to(common)
    }
    owners: dict[Path, set[Path]] = {path: set() for path in modules if path not in systems | family}
    for system in systems:
        stack, seen = list(imports[system]), set()
        while stack:
            module = stack.pop()
            if module in seen or module in systems or module not in imports:
                continue
            seen.add(module)
            if module in owners:
                owners[module].add(system)
            stack.extend(imports[module])
    return owners


def check_no_module_serves_one_system(root: Path) -> list[str]:
    """Return every module of a field that defines no system and serves only one system, which should hold it."""
    found = []
    for field in FIELDS:
        folder = root / SOURCE / 'systems' / field
        found += [
            f'{module.relative_to(root)}:1: serves only {next(iter(systems)).relative_to(root)}'
            for module, systems in _owners(folder).items()
            if len(systems) == 1
        ]
    return found


def check_no_system_module_imports_another(root: Path) -> list[str]:
    """Return every module defining systems that imports another module defining systems of its subfield."""
    found = []
    for field in FIELDS:
        folder = root / SOURCE / 'systems' / field
        systems = [path for path in sorted(folder.rglob('_*.py')) if _defines_system(path)]
        found += [
            f'{path.relative_to(root)}:1: imports {module.relative_to(root)}'
            for path in systems
            for module in sorted(_field_imports(path, folder))
            if module.parent == path.parent and _defines_system(module)
        ]
    return found


def _general_users(systems: Path) -> dict[Path, set[str]]:
    """Return the fields that reach every module of `systems/general`, directly or through other general modules."""
    general = systems / 'general'
    modules = [path for path in sorted(general.rglob('_*.py')) if path.name != '__init__.py']
    importers: dict[Path, set[Path]] = {path: set() for path in modules}
    for path in sorted(systems.rglob('*.py')):
        for module in _relative_imports(path):
            if module in importers and module != path:
                importers[module].add(path)
    users: dict[Path, set[str]] = {}
    for module in modules:
        stack, seen, fields = [module], set(), set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            for importer in importers.get(current, set()):
                if importer.is_relative_to(general):
                    stack.append(importer)
                else:
                    fields.add(importer.relative_to(systems).parts[0])
        users[module] = fields
    return users


def check_every_general_module_serves_two_fields(root: Path) -> list[str]:
    """Return every module of `systems/general` that has importers in fewer than two fields."""
    return [
        f'{module.relative_to(root)}:1: serves only {sorted(fields)}'
        for module, fields in _general_users(root / SOURCE / 'systems').items()
        if len(fields & set(FIELDS)) < SERVED_FIELDS
    ]


def check_core_names_no_moved_class(root: Path) -> list[str]:
    """Return every line of the core that names a class moved from the core to the systems.

    A private name that ends like one, such as `_FluxLaw`, is not a moved class.
    """
    return [
        f'{path.relative_to(root)}:{number}: names the moved class {match.group(0)}'
        for path in sorted((root / SOURCE / 'core').rglob('*.py'))
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        for match in MOVED_CLASSES.finditer(line)
    ]


def _mirrored_module(path: Path) -> Path | None:
    """Return the module a test file tests, or nothing when no module of the package carries its name."""
    name = path.stem.removeprefix('test_')
    folder = SOURCE / path.relative_to(TESTS).parent
    return next((module for module in (folder / f'_{name}.py', folder / f'{name}.py') if module.is_file()), None)


def _base_name(node: ast.expr) -> str:
    """Return the name of a base of a class, without its module or its type arguments."""
    if isinstance(node, ast.Subscript):
        return _base_name(node.value)
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ''


def _foreign_concept_classes(paths: list[Path], roots: tuple[str, ...]) -> list[tuple[Path, int, str]]:
    """Return every class of the modules that is neither a root nor derived from a root through classes they define.

    A class counts as derived when one of its bases is a root or a class of the modules that derives from a root.
    """
    classes = [(path, node) for path in paths for node in ast.walk(_read_tree(path)) if isinstance(node, ast.ClassDef)]
    allowed = set(roots)
    grown = True
    while grown:
        known = len(allowed)
        allowed |= {node.name for _, node in classes if any(_base_name(base) in allowed for base in node.bases)}
        grown = len(allowed) > known
    return [(path, node.lineno, node.name) for path, node in classes if node.name not in allowed]


def _concept_findings(source: Path) -> list[tuple[Path, int, str]]:
    """Return every class of a concept package of the components, or of their root, that is not its concept.

    A concept package holds its bases and their subclasses alone, private classes included, and `laws/utils` holds the
    functions laws are written with. The root of the components holds its bases, the declaration records its base
    module builds, and its module of types. The solvers hold their base, its solvers, and the views of the Mesa solver,
    with private helpers in the solver modules aside.
    """
    found = []
    for package, roots in CONCEPT_ROOTS.items():
        paths = [
            path
            for path in sorted((source / package).rglob('*.py'))
            if not any(path.is_relative_to(source / folder) for folder in CONCEPT_EXCEPTIONS)
        ]
        found += _foreign_concept_classes(paths, roots)
    for path in sorted((source / COMPONENTS_ROOT).glob('*.py')):
        if path.name == COMPONENTS_TYPES:
            continue
        found += [
            (path, node.lineno, node.name)
            for node in ast.walk(_read_tree(path))
            if isinstance(node, ast.ClassDef)
            and not node.name.startswith('Base')
            and not (path.name == 'base.py' and node.name in DECLARATION_RECORDS)
        ]
    solvers = _foreign_concept_classes(sorted((source / SOLVERS).glob('*.py')), SOLVER_ROOTS)
    found += [(path, line, name) for path, line, name in solvers if not name.startswith('_')]
    return found


def check_concept_packages_hold_only_their_concept(root: Path) -> list[str]:
    """Return every class of a concept package of the components that is not its concept.

    The laws hold `BaseLaw` and its laws, the interactions `BaseInteraction` and its interactions, the elements
    `BaseElement` and its elements, the spaces their bases with the spaces and neighbourhoods, the root of the
    components its bases, and the solvers `BaseSolver`, its solvers, and the views of the Mesa solver.
    """
    source = root / SOURCE
    return [
        f'{path.relative_to(root)}:{line}: {name} is not the concept of its package'
        for path, line, name in _concept_findings(source)
    ]


def _reads_own_random_state(node: ast.ClassDef) -> bool:
    """Return whether the code of a class reads `self.random_state`."""
    return any(
        isinstance(item, ast.Attribute)
        and item.attr == 'random_state'
        and isinstance(item.value, ast.Name)
        and item.value.id == 'self'
        for item in ast.walk(node)
    )


def _drawing_systems(systems: Path) -> set[str]:
    """Return the names of the ready-made system classes that draw from their `random_state`, or derive from one."""
    classes = {
        node.name: node
        for path in sorted(systems.rglob('*.py'))
        for node in _read_tree(path).body
        if isinstance(node, ast.ClassDef) and node.name.endswith('System')
    }
    drawing = {name for name, node in classes.items() if _reads_own_random_state(node)}
    grown = True
    while grown:
        derived = {name for name, node in classes.items() if {_base_name(base) for base in node.bases} & drawing}
        grown = not derived <= drawing
        drawing |= derived
    return drawing


def _is_simulating(node: ast.FunctionDef) -> bool:
    """Return whether a function calls `simulate`, or a run helper of the tests, whose name begins with `_run`."""
    return any(
        isinstance(item, ast.Call)
        and (
            (isinstance(item.func, ast.Attribute) and item.func.attr == 'simulate')
            or (isinstance(item.func, ast.Name) and item.func.id.startswith('_run'))
        )
        for item in ast.walk(node)
    )


def _seeding_dicts(function: ast.FunctionDef) -> set[str]:
    """Return the names that a function binds to a dict display with the key `random_state`."""
    return {
        target.id
        for statement in ast.walk(function)
        if isinstance(statement, ast.Assign)
        and isinstance(statement.value, ast.Dict)
        and any(isinstance(key, ast.Constant) and key.value == 'random_state' for key in statement.value.keys)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }


def _names_seed(call: ast.Call, dicts: set[str]) -> bool:
    """Return whether a call names the keyword `random_state`, or unpacks a dict of a seed by its name."""
    return any(
        keyword.arg == 'random_state'
        or (keyword.arg is None and isinstance(keyword.value, ast.Name) and keyword.value.id in dicts)
        for keyword in call.keywords
    )


def _seeded_arguments(function: ast.FunctionDef) -> set[int]:
    """Return the ids of the calls that a function passes to a call naming `random_state`, which seeds them."""
    return {
        id(argument)
        for call in ast.walk(function)
        if isinstance(call, ast.Call) and _names_seed(call, set())
        for argument in [*call.args, *(keyword.value for keyword in call.keywords)]
    }


def _unseeded_simulations(path: Path, drawing: set[str]) -> list[tuple[int, str, str]]:
    """Return every system that draws and that a simulating function of a test module builds without a seed.

    A function simulates when it calls `simulate` or a run helper. A system is seeded when its call names the keyword
    `random_state`, when it unpacks a dict of the function that holds the key `random_state`, or when it is passed to
    a call that names it, as `calibrate` seeds the system it takes. Each finding holds the line of the call, the
    function, and the system.
    """
    tree = _read_tree(path)
    bodies: list[list[ast.stmt]] = [tree.body, *(node.body for node in tree.body if isinstance(node, ast.ClassDef))]
    functions = [node for body in bodies for node in body if isinstance(node, ast.FunctionDef)]
    return [
        (call.lineno, function.name, name)
        for function in functions
        if _is_simulating(function)
        for seeded, dicts in [(_seeded_arguments(function), _seeding_dicts(function))]
        for call in ast.walk(function)
        if isinstance(call, ast.Call)
        and (name := _base_name(call.func)) in drawing
        and not _names_seed(call, dicts)
        and id(call) not in seeded
    ]


def check_tests_seed_the_systems_they_simulate(root: Path) -> list[str]:
    """Return every test that simulates a ready-made system that draws from its `random_state`, with no seed."""
    drawing = _drawing_systems(root / SOURCE / 'systems')
    return [
        f'{path.relative_to(root)}:{line}: {function} simulates {name} without a random_state'
        for path in sorted((root / TESTS).rglob('*.py'))
        for line, function, name in _unseeded_simulations(path, drawing)
    ]


def _reads_clock(node: ast.AST, names: set[str], helpers: set[str]) -> bool:
    """Check whether an expression reads the wall clock, a name that holds a reading, or a helper that returns one."""
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) and child.id in names:
            return True
        if not isinstance(child, ast.Call):
            continue
        function = child.func
        if isinstance(function, ast.Name) and (function.id in helpers or function.id in CLOCK_READS - {'time'}):
            return True
        if (
            isinstance(function, ast.Attribute)
            and isinstance(function.value, ast.Name)
            and function.value.id == 'time'
            and function.attr in CLOCK_READS
        ):
            return True
    return False


def _clock_targets(node: ast.AST, names: set[str], helpers: set[str]) -> list[ast.expr]:
    """Return the targets that a statement or call stores a reading of the wall clock in."""
    if isinstance(node, ast.Assign) and _reads_clock(node.value, names, helpers):
        return list(node.targets)
    if isinstance(node, ast.AugAssign | ast.AnnAssign) and node.value and _reads_clock(node.value, names, helpers):
        return [node.target]
    if isinstance(node, ast.For) and _reads_clock(node.iter, names, helpers):
        return [node.target]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in COLLECTING_METHODS
        and any(_reads_clock(argument, names, helpers) for argument in node.args)
    ):
        return [node.func.value]
    return []


def _clock_names(function: ast.FunctionDef, helpers: set[str]) -> set[str]:
    """Return the names of a function that hold a reading of the wall clock, directly or through other names."""
    names: set[str] = set()
    while True:
        found = {
            name.id
            for node in ast.walk(function)
            for target in _clock_targets(node, names, helpers)
            for name in ast.walk(target)
            if isinstance(name, ast.Name)
        }
        if found <= names:
            return names
        names |= found


def _clock_helpers(tree: ast.Module) -> set[str]:
    """Return the functions of a module that return a reading of the wall clock, such as an elapsed time."""
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    helpers: set[str] = set()
    while True:
        found = {
            function.name
            for function in functions
            for names in [_clock_names(function, helpers)]
            if any(
                isinstance(node, ast.Return) and node.value and _reads_clock(node.value, names, helpers)
                for node in ast.walk(function)
            )
        }
        if found <= helpers:
            return helpers
        helpers |= found


def _marker_names(nodes: list[ast.expr]) -> set[str]:
    """Return the names of the pytest markers among decorators or the values of `pytestmark`."""
    names = set()
    for node in nodes:
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Attribute)
                and isinstance(child.value, ast.Attribute)
                and child.value.attr == 'mark'
            ):
                names.add(child.attr)
    return names


def _timed_assertions(path: Path) -> list[tuple[int, str]]:
    """Return the line and the name of every test without the slow or benchmark marker that asserts on wall time.

    A test asserts on wall time when an assertion reads the clock, a name that holds a reading, or a helper of the
    module that returns one, such as an elapsed time.
    """
    tree = _read_tree(path)
    helpers = _clock_helpers(tree)
    module_markers = _marker_names(
        [
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign) and any(_base_name(target) == 'pytestmark' for target in node.targets)
        ],
    )
    bodies: list[list[ast.stmt]] = [tree.body, *(node.body for node in tree.body if isinstance(node, ast.ClassDef))]
    tests = [
        node for body in bodies for node in body if isinstance(node, ast.FunctionDef) and node.name.startswith('test')
    ]
    found = []
    for test in tests:
        if (module_markers | _marker_names(test.decorator_list)) & TIMED_MARKERS:
            continue
        names = _clock_names(test, helpers)
        lines = [
            node.lineno
            for node in ast.walk(test)
            if isinstance(node, ast.Assert) and _reads_clock(node.test, names, helpers)
        ]
        if lines:
            found.append((min(lines), test.name))
    return found


def check_tests_assert_wall_time_only_when_marked(root: Path) -> list[str]:
    """Return every test without the slow or benchmark marker that asserts on wall time."""
    return [
        f'{path.relative_to(root)}:{line}: {name} asserts on wall time, so mark it benchmark or drop the limit'
        for path in sorted((root / TESTS).rglob('*.py'))
        for line, name in _timed_assertions(path)
    ]


def check_tests_mirror_the_sources(root: Path) -> list[str]:
    """Return every test file that mirrors no module, as `tests/<package>/test_<module>.py` does `_<module>.py`."""
    return [
        f'{path.relative_to(root)}:1: mirrors no module of {SOURCE / path.relative_to(root / TESTS).parent}'
        for path in sorted((root / TESTS).rglob('test_*.py'))
        if _mirrored_module(path.relative_to(root)) is None
    ]


def _write_module(folder: Path, name: str, code: str) -> Path:
    """Write a module of code to a folder and return its path."""
    path = folder / f'{name}.py'
    path.write_text(textwrap.dedent(code), encoding='utf-8')
    return path


def _expected(name: str, found: object, expected: object) -> list[str]:
    """Return a finding of the script itself when a reader found something other than what it should."""
    return [] if found == expected else [f'{SCRIPT}:1: the reader {name} found {found!r}, not {expected!r}']


def check_misplaced_constants_are_named(folder: Path) -> list[str]:
    """Return a finding unless a private constant and a constant below a function are named, and a derived value not."""
    path = _write_module(
        folder,
        'constants',
        """
        import re
        LIMIT = 3
        def double(value):
            return 2 * value
        TWICE = double(LIMIT)
        _HIDDEN = 1
        """,
    )
    expected = [f'{path}:7: _HIDDEN is private', f'{path}:7: _HIDDEN sits below line 4']
    return _expected('_misplaced_constants', _misplaced_constants(path), expected)


def check_constant_gaps_are_named(folder: Path) -> list[str]:
    """Return a finding unless a blank line, a comment, and an attribute docstring of a block are named."""
    path = _write_module(
        folder,
        'gaps',
        """
        LIMIT = 3

        # The size.
        SIZE = 4
        \"\"\"The size.\"\"\"
        """,
    )
    tight = _write_module(folder, 'tight', 'LIMIT = 3\nSIZE = (\n    4,\n)\n')
    expected = [
        f'{path}:3: blank line in the block of SIZE',
        f'{path}:4: comment in the block of SIZE',
        f'{path}:6: attribute docstring of SIZE',
    ]
    return _expected('_constant_gaps', _constant_gaps(path), expected) + _expected(
        '_constant_gaps',
        _constant_gaps(tight),
        [],
    )


def check_unowned_functions_are_named(folder: Path) -> list[str]:
    """Return a finding unless a helper of a class and an unexported public function are named, and kernels are not."""
    package = folder / 'pack'
    package.mkdir()
    _write_module(package, '__init__', "__all__ = ['run']")
    _write_module(
        package,
        '_module',
        """
        from numba import njit
        @njit
        def _kernel(value):
            return value
        def _helper(value):
            return _kernel(value)
        def _of_run(value):
            return value
        def _of_table(value):
            return value
        TABLE = {'one': _of_table}
        def run(value):
            return _of_run(value)
        def spare(value):
            return value
        class Model:
            def fit(self, value):
                return _helper(value) + TABLE['one'](value)
        def _of_default(value):
            return value
        class Defaulted:
            def __init__(self, *, reductions=(_of_default,)):
                self.reductions = reductions
        """,
    )
    expected = [
        'pack._module:6: _helper is read by pack._module.Model',
        'pack._module:15: spare is public in a private module and not re-exported',
    ]
    return _expected('_unowned_functions', _unowned_functions(folder, ('pack',)), expected)


def check_nonverb_methods_are_named(folder: Path) -> list[str]:
    """Return a finding unless a method that begins with a noun is named, and verbs, hooks, and properties are not."""
    path = _write_module(
        folder,
        'methods',
        """
        class Model:
            def __init__(self):
                self.size = 1
            def _eval_(self):
                return 0
            @property
            def total(self):
                return 0
            def get_total(self):
                return 0
            def _noise(self):
                return 0
        """,
    )
    sys.path.insert(0, str(folder))
    try:
        found = _nonverb_methods(path, 'methods')
    finally:
        sys.path.remove(str(folder))
        sys.modules.pop('methods', None)
    return _expected('_nonverb_methods', found, [f'{path}:12: Model._noise'])


def check_record_faults_are_named(folder: Path) -> list[str]:
    """Return a finding unless records with a check or the suffix `Spec` are named, and implementations not."""
    _write_module(
        folder,
        'records',
        """
        from dataclasses import dataclass
        from skcomplex.core.components.laws import BaseLaw
        @dataclass(frozen=True)
        class _Checked:
            size: int
            def _check(self):
                return self
        @dataclass(frozen=True)
        class _SuffixSpec:
            size: int
        @dataclass(frozen=True)
        class _Plain:
            size: int
        @dataclass(frozen=True)
        class _Implemented(BaseLaw):
            def _check(self):
                return self
        """,
    )
    sys.path.insert(0, str(folder))
    try:
        module = importlib.import_module('records')
        found = {
            name: _record_faults(value)
            for name, value in vars(module).items()
            if isinstance(value, type) and value.__module__ == 'records'
        }
    finally:
        sys.path.remove(str(folder))
        sys.modules.pop('records', None)
    expected = {
        '_Checked': ['has a _check'],
        '_SuffixSpec': ['has the Spec suffix'],
        '_Plain': [],
        '_Implemented': [],
    }
    return _expected('_record_faults', found, expected)


def check_factory_calls_are_named(folder: Path) -> list[str]:
    """Return a finding unless a factory call at module level or with a hook is named, and an unknown is not."""
    path = _write_module(
        folder,
        'factories',
        """
        from sage.all__sagemath_symbolics import function as make
        LAG = make('lag', nargs=2)
        def build():
            return make('lead', print_func=str), make('a')
        """,
    )
    expected = [f'{path}:3: function factory at module level', f'{path}:5: function factory print_func']
    return _expected('_factory_calls', _factory_calls(path), expected)


def check_unnatural_lines_are_named(folder: Path) -> list[str]:
    """Return a finding unless a dash, a semicolon, and a banned phrase in prose are named, and code is not."""
    (folder / 'page.md').write_text(
        textwrap.dedent(
            """
            # Page

            - A list item stays allowed, and so does `a - b` in inline code.
            The text runs on — and on.
            It is a test - nothing more; it is robust.

            ```python
            total = 1 - 2  # a dash in code
            ```
            """,
        ),
        encoding='utf-8',
    )
    example = '"""\n# Example\n\nThe text runs on - and on.\n"""\n\n# %%\n# Note that it ends.\n'
    _write_module(folder, 'plot_example', example)
    expected = [
        'page.md:5: dash: The text runs on — and on.',
        'page.md:6: semicolon, dash, robust: It is a test - nothing more; it is robust.',
        'plot_example.py:5: dash: The text runs on - and on.',
        'plot_example.py:8: note that: Note that it ends.',
    ]
    return _expected('_unnatural_lines', _unnatural_lines(folder, ('page.md', 'plot_example.py')), expected)


def check_private_names_are_named(folder: Path) -> list[str]:
    """Return a finding unless a call of a private hook is named, and a subclass that extends the hook is not."""
    code = textwrap.dedent(
        """
        class QuietElement(Element):
            def _get_laws(self, namespace):
                return [*super()._get_laws(namespace), *self._get_extra(namespace)]

            def _get_extra(self, namespace):
                return []


        system._get_laws(namespace)
        system._parts
        """,
    )
    return _expected('_private_uses', _private_uses(code), [(10, 'system._get_laws'), (11, 'system._parts')])


def check_generated_classes_finds_a_planted_signature(folder: Path) -> list[str]:
    """Return a finding unless the reader finds a planted `__signature__` and a planted class built with `type`."""
    (folder / 'planted.py').write_text(
        "vars(f)['__signature__'] = 1\nf.__signature__ = 2\nC = type('C', (object,), {})\nd = type(object())\n",
    )
    return _expected('_generated_classes', _generated_classes(folder), {'planted.py': [1, 2, 3]})


def check_concept_faults_are_named(folder: Path) -> list[str]:
    """Return a finding unless a planted record in a concept package and in the components root are named."""
    laws = folder / 'core' / 'components' / 'laws'
    (laws / 'utils').mkdir(parents=True)
    _write_module(
        laws,
        '_rate',
        """
        class RateLaw(BaseLaw):
            pass


        class _OrderedRateLaw(RateLaw):
            pass


        class _Draw:
            pass
        """,
    )
    _write_module(laws / 'utils', '_draws', 'class _DrawFunction:\n    pass\n')
    _write_module(laws.parent, 'base', 'class BaseComponent:\n    pass\n\n\nclass _State:\n    pass\n')
    _write_module(laws.parent, '_entry', 'class Entry:\n    pass\n')
    for package in ('interactions', 'elements', 'spaces'):
        (laws.parent / package).mkdir()
    found = [(path.relative_to(folder).as_posix(), line, name) for path, line, name in _concept_findings(folder)]
    expected = [('core/components/laws/_rate.py', 10, '_Draw'), ('core/components/_entry.py', 1, 'Entry')]
    return _expected('_concept_findings', found, expected)


def check_foreign_private_imports_are_named(folder: Path) -> list[str]:
    """Return a finding unless a private name imported from another package is named, and one of its own package not."""
    engine = folder / 'skcomplex' / 'core' / 'engine'
    laws = folder / 'skcomplex' / 'core' / 'components' / 'laws'
    engine.mkdir(parents=True)
    laws.mkdir(parents=True)
    _write_module(laws, '_draws', 'class _DrawFunction:\n    pass\n')
    path = _write_module(
        engine,
        '_mesa',
        """
        from ..components.laws._draws import _DrawFunction
        from ._utils import _helper
        from ..types import Array
        """,
    )
    expected = [(path, 2, 'skcomplex.core.components.laws._draws._DrawFunction')]
    return _expected('_foreign_private_imports', _foreign_private_imports(folder, ('skcomplex.core.engine',)), expected)


def check_foreign_private_reads_are_named(folder: Path) -> list[str]:
    """Return a finding unless a private method of another package is named, and hooks and own names are not."""
    core = folder / 'skcomplex' / 'core'
    for package in ('engine', 'components', 'analysis'):
        (core / package).mkdir(parents=True)
    _write_module(core / 'components', '_laws', 'class BaseLaw:\n    def _get_targets(self):\n        pass\n')
    _write_module(
        core / 'engine',
        '_layout',
        """
        from ..components._laws import BaseLaw


        class Layout:
            def _get_name(self):
                pass


        class RuleLaw(BaseLaw):
            def _get_rule(self):
                pass
        """,
    )
    path = _write_module(
        core / 'analysis',
        '_rules',
        """
        from ..engine._layout import Layout, RuleLaw


        class Reader:
            def _get_own(self, law):
                return Layout()._get_name(), law._get_targets(), RuleLaw._get_rule(law), self._get_own(law)
        """,
    )
    expected = [(path, 7, 'Layout()._get_name')]
    return _expected('_foreign_private_reads', _foreign_private_reads(folder, ('skcomplex.core',)), expected)


def check_computed_reads_are_named(folder: Path) -> list[str]:
    """Return a finding unless a read of a component by a computed name is named, and a literal name not."""
    path = _write_module(
        folder,
        '_interaction',
        """
        class Decay(BaseInteraction):
            def get_rate(self, name, interaction):
                rate = getattr(self, name)
                other = getattr(interaction, name, None)
                return rate, other, getattr(self, 'k', 1.0), getattr(name, name)


        class AgentView:
            def get_value(self, name):
                return getattr(self, name)
        """,
    )
    return _expected('_computed_reads', _computed_reads(path), [(4, 'self.name'), (5, 'interaction.name')])


def check_learned_defaults_are_named(folder: Path) -> list[str]:
    """Return a finding unless a learned attribute with a class default is named, and an annotation alone not."""
    path = _write_module(
        folder,
        '_kernel',
        """
        class Kernel:
            values_: list[float]
            paths_: tuple[int, ...] | None = None
            _cache = None
        """,
    )
    return _expected('_learned_defaults', _learned_defaults(path), [(4, 'Kernel.paths_')])


def check_run_setting_attributes_are_named(folder: Path) -> list[str]:
    """Return a finding unless the run settings a system class gives as class attributes are named, and no other."""
    path = _write_module(
        folder,
        'planted',
        """
        class PendulumSystem:
            _topics = ('pendulum',)
            until = 10.0
            dt: float = 0.1

            def __init__(self, observables=()):
                self.observables = observables


        class PendulumElement:
            until = 1.0
        """,
    )
    expected = [(4, 'PendulumSystem', 'until'), (5, 'PendulumSystem', 'dt')]
    return _expected('_run_setting_attributes', _run_setting_attributes(path), expected)


def check_default_horizons_are_named(folder: Path) -> list[str]:
    """Return a finding unless a class that sets `_horizon` is named, and a class without one is not."""
    path = _write_module(
        folder,
        'planted',
        """
        from typing import ClassVar

        import numpy as np


        class RosslerSystem:
            _horizon = np.arange(4001) * 0.05


        class LorenzSystem:
            _horizon: ClassVar[float] = 100.0


        class SandpileSystem:
            horizon = 100
        """,
    )
    return _expected('_default_horizons', _default_horizons(path), [(8, 'RosslerSystem'), (12, 'LorenzSystem')])


def check_system_builds_are_named(folder: Path) -> list[str]:
    """Return a finding unless a system class that writes `prepare` or sets `system_` is named, and no other."""
    path = _write_module(
        folder,
        'planted',
        """
        class TankSystem:
            def prepare(self, context=None):
                return self

            def _prepare(self, context=None):
                self.system_ = None


        class PumpSystem:
            def _build_system(self):
                return None


        class TankElement:
            def prepare(self, context=None):
                self.system_ = None
        """,
    )
    expected = [(3, 'TankSystem', 'defines prepare'), (7, 'TankSystem', 'sets system_ in _prepare')]
    return _expected('_system_builds', _system_builds(path), expected)


def check_unseeded_simulations_are_named(folder: Path) -> list[str]:
    """Return a finding unless a test that simulates a drawing system with no seed is named, and no other test."""
    systems = folder / SOURCE / 'systems'
    systems.mkdir(parents=True)
    _write_module(
        systems,
        '_dice',
        """
        class DiceSystem:
            def _build_system(self):
                return check_random_state(self.random_state)


        class LoadedDiceSystem(DiceSystem):
            pass


        class CoinSystem:
            def _build_system(self):
                return None
        """,
    )
    (folder / TESTS).mkdir()
    _write_module(
        folder / TESTS,
        'test_dice',
        """
        def _roll(seed):
            return DiceSystem(random_state=seed).prepare().simulate()


        def test_dice_roll():
            DiceSystem(sides=6).prepare().simulate()


        def test_dice_structure():
            assert DiceSystem().prepare().system_


        def test_dice_runs():
            _run(LoadedDiceSystem(), 1.0, 0.1)
            CoinSystem().prepare().simulate()
            calibrate(DiceSystem(), random_state=0)
            common = {'sides': 6, 'random_state': 1}
            DiceSystem(**common).prepare().simulate()
        """,
    )
    expected = [
        'tests/test_dice.py:7: test_dice_roll simulates DiceSystem without a random_state',
        'tests/test_dice.py:15: test_dice_runs simulates LoadedDiceSystem without a random_state',
    ]
    return _expected(
        'check_tests_seed_the_systems_they_simulate',
        check_tests_seed_the_systems_they_simulate(folder),
        expected,
    )


def check_timed_assertions_are_named(folder: Path) -> list[str]:
    """Return a finding unless unmarked tests that assert on wall time are named, and marked or untimed tests not."""
    _write_module(
        folder,
        'test_timing',
        """
        import time

        import pytest


        def _elapsed(run):
            start = time.perf_counter()
            run()
            return time.perf_counter() - start


        def test_limit():
            start = time.perf_counter()
            assert time.perf_counter() - start < 30


        def test_helper():
            durations = []
            durations.append(_elapsed(print))
            assert durations[0] < 1


        @pytest.mark.benchmark
        def test_benchmark():
            assert _elapsed(print) < 1


        def test_fake_clock(wall_clock):
            time.sleep(0.5)
            assert wall_clock[0] == 0.5
        """,
    )
    expected = [(15, 'test_limit'), (21, 'test_helper')]
    return _expected('_timed_assertions', _timed_assertions(folder / 'test_timing.py'), expected)


def check_part_names_are_named(folder: Path) -> list[str]:
    """Return a finding unless a class and a docstring that call a component a part are named, and kept meanings not."""
    path = _write_module(
        folder,
        'planted',
        """
        class DoublingPart(BaseComponent):
            def _get_laws(self, namespace):
                \"\"\"Return the parts of the system.\"\"\"
                return [real_part(namespace.z)]

            def _apply(self, value):
                \"\"\"Set its real part.\"\"\"
        """,
    )
    page = folder / 'page.md'
    page.write_text('# Page\n\nThe label of every part of a system is unique.\nAn element takes part in a run.\n')
    expected = [
        f'{path.relative_to(folder)}:2: part names a component: DoublingPart',
        f'{path.relative_to(folder)}:4: part names a component: Return the parts of the system.',
        'page.md:3: part names a component: The label of every part of a system is unique.',
    ]
    return _expected('_parts_of', _parts_of(folder, [path], [], [page]), expected)


def check_layout_faults_are_named(folder: Path) -> list[str]:
    """Return a finding unless a docstring in the layout passes, and one with no link and a long example does not."""
    path = _write_module(
        folder,
        'planted',
        """
        class LatticeSpace:
            \"\"\"A space of sites.

            It places the members on sites.

            Read more in the user guide, under Spaces.

            See Also:
                NetworkSpace: Places the members on nodes.

            Examples:
                >>> from skcomplex.core.components.spaces import LatticeSpace
                >>> LatticeSpace((3,)).prepare().shape_
                (3,)
            \"\"\"


        class Grid:
            \"\"\"A space of sites.

            It places the members on sites.

            See Also:
                NetworkSpace: Places the members on nodes.

            Examples:
                >>> from skcomplex.core.components.spaces import LatticeSpace
                >>> class Grid(LatticeSpace): ...
                >>> Grid((3,)).prepare().shape_
                (3,)
                >>> Grid((4,)).prepare().shape_
                (4,)
                >>> Grid((5,)).prepare().shape_
                (5,)
            \"\"\"
        """,
    )
    good, bad = (ast.get_docstring(node) or '' for node in _read_tree(path).body if isinstance(node, ast.ClassDef))
    found = [_layout_faults(good), _example_faults(good), _layout_faults(bad), _example_faults(bad)]
    expected = [
        [],
        [],
        ['no summary line, one paragraph, and a link to the user guide', 'no link to the user guide'],
        ['an example of 8 lines', 'an example that defines a class'],
    ]
    return _expected('_layout_faults', found, expected)


def check_api_reference_faults_are_named(folder: Path) -> list[str]:
    """Return a finding unless a missing `__all__`, an unbound export, and a link to a private name are named."""
    package = folder / 'src' / 'skcomplex'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text("from ._thing import Thing\n\n__all__ = ['Thing', 'Missing']\n")
    (package / '_thing.py').write_text('class Thing:\n    pass\n')
    (package / 'types.py').write_text('type Pair = tuple[int, int]\n')
    (folder / 'docs').mkdir()
    (folder / 'docs' / 'page.md').write_text('[a][skcomplex.Thing.run]\n\n[b][skcomplex._thing.Thing]\n')
    (folder / README).write_text('[c][skcomplex.types]\n')
    expected = [
        'src/skcomplex/__init__.py:1: exports Missing, which it does not bind',
        'src/skcomplex/types.py:1: a public module without an __all__',
        'docs/page.md:3: links skcomplex._thing.Thing, which no __all__ exports',
    ]
    return _expected(
        'check_api_reference_matches_public_names',
        check_api_reference_matches_public_names(folder),
        expected,
    )


SELF_CHECKS = (
    check_api_reference_faults_are_named,
    check_layout_faults_are_named,
    check_run_setting_attributes_are_named,
    check_system_builds_are_named,
    check_default_horizons_are_named,
    check_unseeded_simulations_are_named,
    check_timed_assertions_are_named,
    check_misplaced_constants_are_named,
    check_constant_gaps_are_named,
    check_unowned_functions_are_named,
    check_nonverb_methods_are_named,
    check_record_faults_are_named,
    check_factory_calls_are_named,
    check_unnatural_lines_are_named,
    check_private_names_are_named,
    check_generated_classes_finds_a_planted_signature,
    check_part_names_are_named,
    check_concept_faults_are_named,
    check_foreign_private_imports_are_named,
    check_foreign_private_reads_are_named,
    check_computed_reads_are_named,
    check_learned_defaults_are_named,
)
CHECKS = (
    check_api_reference_matches_public_names,
    check_tests_mirror_the_sources,
    check_no_source_hides_a_finding,
    check_documents_import_systems_from_their_subfield,
    check_documents_name_only_subfield_packages,
    check_readme_custom_system_runs_from_the_core_alone,
    check_documents_read_naturally,
    check_core_components_pages_cover_every_class,
    check_troubleshooting_covers_every_error,
    check_documents_show_only_public_names,
    check_core_never_imports_the_systems,
    check_no_package_imports_a_private_name_of_another,
    check_no_package_reads_a_private_attribute_of_another,
    check_no_class_gives_a_learned_attribute_a_default,
    check_no_component_parameter_is_read_by_a_computed_name,
    check_shared_packages_hold_only_subpackages,
    check_core_components_obey_the_placement_rule,
    check_concept_packages_hold_only_their_concept,
    check_module_constants_lead_their_module,
    check_constant_blocks_hold_no_gap,
    check_classes_own_the_functions_they_read,
    check_methods_begin_with_a_verb,
    check_symbolic_functions_are_builtin_subclasses,
    check_core_names_carry_no_field_term,
    check_no_package_exports_a_molecular_name,
    check_no_class_defines_magic_methods,
    check_no_module_calls_a_magic_method,
    check_docstring_summaries_are_short,
    check_docstrings_read_naturally,
    check_class_summaries_name_their_kind,
    check_docstrings_say_main_public_methods,
    check_docstrings_follow_the_layout,
    check_examples_are_short,
    check_every_error_is_raised_in_the_library,
    check_every_dataclass_is_frozen,
    check_private_records_are_plain,
    check_no_spec_exists,
    check_enums_and_protocols_live_in_their_modules,
    check_every_base_derives_from_the_root,
    check_library_generates_no_classes_of_components,
    check_components_are_not_called_parts,
    check_no_module_serves_one_system,
    check_no_system_module_imports_another,
    check_every_general_module_serves_two_fields,
    check_core_names_no_moved_class,
    check_elements_keep_reserved_names_for_settings,
    check_components_prepare_and_never_apply,
    check_systems_prepare_and_simulate,
    check_systems_take_run_settings_as_parameters,
    check_systems_state_default_horizon,
    check_systems_keep_no_default_horizon,
    check_systems_build_only_in_build_system,
    check_tests_seed_the_systems_they_simulate,
    check_tests_assert_wall_time_only_when_marked,
)


def run_checks(root: Path) -> list[str]:
    """Return the findings of the self-checks, each in its own folder, and then those of the checks of the root."""
    found = []
    for self_check in SELF_CHECKS:
        with tempfile.TemporaryDirectory() as folder:
            found += self_check(Path(folder))
    for check in CHECKS:
        found += check(root)
    return found


def main() -> int:
    """Run the checks from the root of the repository, print every finding, and return the exit status."""
    root = Path.cwd()
    if not (root / SCRIPT).is_file():
        sys.stderr.write(f'Run {SCRIPT} from the root of the repository.\n')
        return 2
    found = run_checks(root)
    sys.stdout.write(''.join(f'{line}\n' for line in found))
    sys.stdout.write(f'{len(found)} findings.\n')
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())
