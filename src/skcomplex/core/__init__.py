"""Define the general library of complex systems, written for no one field.

It holds the components of a system, such as the ball `Element('ball', values={'x': 10.0, 'm': 1.0})` and the
interactions that state its laws, the systems that hold them, the engine that compiles and runs a system, the analyses
of its runs, and the experiments that run it many times. The tags of every object, read with `get_tags`, say what it
is, holds, runs, or needs, and `check_compatible` compares two objects.
"""

from ._tags import (
    AnalysisTags,
    BackendTags,
    ExperimentTags,
    LawTags,
    SolverTags,
    SystemTags,
    Tags,
    carry_tags,
    check_compatible,
    get_domain_kind,
    get_tags,
)

__all__ = [
    'AnalysisTags',
    'BackendTags',
    'ExperimentTags',
    'LawTags',
    'SolverTags',
    'SystemTags',
    'Tags',
    'carry_tags',
    'check_compatible',
    'get_domain_kind',
    'get_tags',
]
