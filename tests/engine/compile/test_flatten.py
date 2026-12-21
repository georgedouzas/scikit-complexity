"""Test the `_flatten` module of `skcomplex.engine.compile`."""

from skcomplex.engine.compile._compilation import Compilation
from skcomplex.engine.compile._flatten import FlattenPass

from ...conftest import _lotka_volterra


def test_pass_is_prepared_on_its_compilation_and_runs_on_it():
    """Test that a pass takes its compilation in `prepare` and changes it in `apply`."""
    compilation = Compilation(_lotka_volterra().prepare().system_._get_composite())
    flatten = FlattenPass().prepare(compilation)
    assert flatten.compilation_ is compilation
    assert flatten.apply() is flatten
    assert compilation.nodes
