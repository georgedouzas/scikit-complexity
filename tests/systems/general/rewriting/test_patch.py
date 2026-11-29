"""Test the `_patch` module of `skcomplex.systems.general.rewriting`."""

import pytest

from skcomplex.core.errors import RewritingError
from skcomplex.systems.general.rewriting import GeometryVisual, PatchElement

INTERVAL = {'interval': [(0, 0), (1, 0)]}


@pytest.mark.parametrize(
    ('patch', 'message'),
    [
        (PatchElement('cantor'), 'at least one'),
        (PatchElement('cantor', prototiles={'point': [(0, 0)]}), "key 'point' in the prototiles of the patch 'cantor'"),
        (PatchElement('cantor', [('interval', {'shear': 1.0})], prototiles=INTERVAL), "Unknown key 'shear'"),
        (PatchElement('cantor', [('interval', {'matrix': [[1, 0], [0, 1]]})], prototiles=INTERVAL), "'matrix'"),
        (PatchElement('cantor', [('square', {})], prototiles=INTERVAL), "unknown prototile 'square'"),
        (PatchElement('cantor', [('interval', {'translation': (0,)})], prototiles=INTERVAL), 'translation'),
    ],
)
def test_patch_checks_its_prototiles_and_tiles(patch, message):
    """Test that a patch needs prototiles and tiles of known prototiles at valid placements."""
    with pytest.raises(RewritingError, match=message):
        patch.prepare()


def test_patch_is_drawn_as_its_geometry():
    """Test that a prepared patch is drawn as the geometry of its tiles, as outlines by default."""
    patch = PatchElement('cantor', [('interval', {})], prototiles=INTERVAL).prepare()
    assert (patch.default_visual_.kind, patch.filled) == (GeometryVisual, False)
