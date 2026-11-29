"""Test the `_signature_result` module of `skcomplex.core.analysis`."""

import dataclasses

import numpy as np
import pytest

from skcomplex.core.analysis import SignatureResult
from skcomplex.core.enums import DataKind


def test_signature_result_holds_a_figure_with_linear_axes_by_default():
    """Test that a signature keeps its curves, states no values, and draws lines on linear axes by default."""
    curves = {'x': (np.arange(3.0), np.ones(3))}
    signature = SignatureResult(DataKind.SERIES, 'Series', 'time', 'x', curves)
    assert (signature.xscale, signature.yscale, signature.points, signature.values) == ('linear', 'linear', False, {})
    with pytest.raises(dataclasses.FrozenInstanceError):
        signature.title = 'Other'
