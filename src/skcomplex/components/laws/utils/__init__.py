"""Define the functions that laws are written with besides Sage.

They hold reductions over the members of a group, pointwise functions, signals of time, random draws, delays, and the
operators of fields. The helpers that only the compiler reads stay in the private modules.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ._agents import transfer
from ._bilinear import bilinear
from ._cells import codifferential, exterior_derivative, hodge_star
from ._components import components
from ._conditions import both, either, mod, where
from ._contractions import contraction
from ._counts import copy_links, edge, hyperedge, move_links, node, paths
from ._delays import distributed_delay
from ._draws import draw
from ._fractional import fractional
from ._history import residence
from ._integrals import cumulative_integral, integral_transform, integration_variable
from ._local_operators import dagger, has_operator, local_operator, operator_product
from ._moments import moment
from ._objectives import final, integral
from ._operators import (
    advection,
    collision_integral,
    convolve,
    displacement,
    divergence,
    gradient,
    inverse_helmholtz,
    laplacian,
    partial,
    shifted,
    upwind,
)
from ._pairs import pairs
from ._paths import shortest_paths
from ._phase import coordinate, maximum_entropy, reduce_axes
from ._pointwise import clip, hill, logistic, maximum, minimum, sign, stop_gradient
from ._reductions import hyperedges, neighbors, reduction, shift_member
from ._relaxations import relax
from ._signals import periodic_guard, pulse, pulse_train, ramp, series, step
from ._tensors import (
    antisymmetric_part,
    distribute_operators,
    leray_projection,
    symmetric_part,
    tensor_divergence,
    vector_gradient,
)

__all__: list[str] = [
    'advection',
    'antisymmetric_part',
    'bilinear',
    'both',
    'clip',
    'codifferential',
    'collision_integral',
    'components',
    'contraction',
    'convolve',
    'coordinate',
    'copy_links',
    'cumulative_integral',
    'dagger',
    'displacement',
    'distribute_operators',
    'distributed_delay',
    'divergence',
    'draw',
    'edge',
    'either',
    'exterior_derivative',
    'final',
    'fractional',
    'gradient',
    'has_operator',
    'hill',
    'hodge_star',
    'hyperedge',
    'hyperedges',
    'integral',
    'integral_transform',
    'integration_variable',
    'inverse_helmholtz',
    'laplacian',
    'leray_projection',
    'local_operator',
    'logistic',
    'maximum',
    'maximum_entropy',
    'minimum',
    'mod',
    'moment',
    'move_links',
    'neighbors',
    'node',
    'operator_product',
    'pairs',
    'partial',
    'paths',
    'periodic_guard',
    'pulse',
    'pulse_train',
    'ramp',
    'reduce_axes',
    'reduction',
    'relax',
    'residence',
    'series',
    'shift_member',
    'shifted',
    'shortest_paths',
    'sign',
    'step',
    'stop_gradient',
    'symmetric_part',
    'tensor_divergence',
    'transfer',
    'upwind',
    'vector_gradient',
    'where',
]
