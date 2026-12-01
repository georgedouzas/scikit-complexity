"""Measure spectra."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import signal

from .._tags import AnalysisTags, Tags, carry_tags
from ..engine.runtime import TrajectoryResult
from ..errors import AnalysisError
from ..types import Array
from ._base import _check_choice, _check_settings, _read_fields, _read_real, _read_series, _validate_source
from .types import DataSource

KINDS = ('power', 'structure-factor')
SEGMENT_LENGTH = 1024
MIN_SEGMENT_LENGTH = 2
SETTINGS = {
    'power': {'dt', 'segment_length'},
    'structure-factor': {'spacing', 'frames'},
}


@dataclass(frozen=True)
class SpectrumResult:
    """A result of `spectrum`, the spectrum of series or of a field.

    It holds the data read and how its power spreads over frequencies, or over wavenumbers for a field, such as a peak
    at the wavelength 8 for stripes that repeat every 8 sites. It reports the rhythms of brain waves, the cycles of a
    business, and the energy cascade of turbulence.

    Read more in the user guide, under Analyse.

    Args:
        values:
            The series, one per column, or the field.

        labels:
            The label of every series, or of the field.

        power:
            One density per series and frequency for `'power'`, and the mean power in every shell for
            `'structure-factor'`.

        frequencies:
            The frequencies, for `'power'`.

        wavenumbers:
            The wavenumbers of the shells, without 0, for `'structure-factor'`.

    See Also:
        spectrum: Returns this result.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import spectrum
        >>> factor = spectrum(np.cos(2 * np.pi * np.arange(64) / 8)[:, None] * np.ones(64), kind='structure-factor')
        >>> round(float(2 * np.pi / factor.wavenumbers[factor.power.argmax()]), 1)
        8.0
    """

    values: Array
    labels: list[str]
    power: Array
    frequencies: Array | None = None
    wavenumbers: Array | None = None


@carry_tags(Tags('analysis', analysis_tags=AnalysisTags('field', kinds={'power': 'series'})))
def spectrum(
    source: DataSource,
    *,
    kind: str = 'power',
    variables: Sequence[str] | None = None,
    dt: float = 1.0,
    segment_length: int = SEGMENT_LENGTH,
    spacing: float = 1.0,
    frames: bool = False,
) -> SpectrumResult:
    """Return the spectrum of every series of a source, or of a field.

    A spectrum splits a series into waves of different frequencies and gives the power of each, such as a peak at 5
    for a sine wave that turns 5 times per unit time. A field gives the power of its waves in space, read from the last
    frame of a trajectory, or every frame when `frames` is true. It finds the rhythms of brain waves, the cycles of a
    business, and the energy cascade of turbulence.

    Read more in the user guide, under Analyse.

    Args:
        source:
            The trajectory, or an array of series or of a field.

        kind:
            What to return. `'power'` gives the power spectral density of every series by the method of Welch.
            `'structure-factor'` gives the radially averaged structure factor `S(k)` of a field on a periodic grid of
            any dimension, in shells of width `2 pi / (side spacing)`, averaged over frames when `frames` is true.

        variables:
            The variables of a trajectory to read, or `None` for every scalar series, or the first field for a field.

        dt:
            The time between samples.

        segment_length:
            The number of samples of every segment of the method of Welch, or of the whole series when it is shorter.
            Longer segments give finer frequencies and noisier densities.

        spacing:
            The distance between neighbouring sites.

        frames:
            Whether the first axis of an array indexes frames, and whether to read every frame of a trajectory.

    Returns:
        result:
            The data read and its spectrum.

    Raises:
        AnalysisError:
            The kind is unknown, a setting the kind does not read is changed, a setting is not positive, or the
            segment length is below 2.

    See Also:
        correlation: Gives the correlation of series, of an ensemble, or of a field.
        mode_decomposition: Fits a linear system to series and gives its modes.

    Examples:
        >>> import numpy as np
        >>> from skcomplex.core.analysis import spectrum
        >>> times = np.arange(4096) * 0.01
        >>> result = spectrum(np.sin(2 * np.pi * 5 * times), dt=0.01)
        >>> round(float(result.frequencies[result.power[0].argmax()]))
        5
    """
    _validate_source(spectrum, source)
    _check_choice('spectrum', 'kind', kind, KINDS)
    _check_settings(
        spectrum,
        'kind',
        SETTINGS[kind] | {'variables'},
        kind=kind,
        variables=variables,
        dt=dt,
        segment_length=segment_length,
        spacing=spacing,
        frames=frames,
    )
    if dt <= 0 or spacing <= 0:
        error_msg = f'spectrum has dt={dt!r} and spacing={spacing!r}. Use positive values.'
        raise AnalysisError(error_msg)
    if segment_length < MIN_SEGMENT_LENGTH:
        error_msg = (
            f'spectrum has segment_length={segment_length!r}. Give at least {MIN_SEGMENT_LENGTH} samples per segment.'
        )
        raise AnalysisError(error_msg)
    if kind == 'power':
        series = _read_series(source, variables)
        spectra = [_power_spectrum(column, dt, segment_length) for column in series.values.T]
        power = np.asarray([density for _, density in spectra])
        return SpectrumResult(series.values, series.labels, power, frequencies=spectra[0][0])
    name = variables[0] if variables else None
    field = _read_fields(source, name)
    if isinstance(source, TrajectoryResult) and not frames:
        field = field[-1]
    wavenumbers, power = _structure_factor(field if frames else field[None], spacing)
    return SpectrumResult(field, [name or 'field'], power, wavenumbers=wavenumbers)


def _power_spectrum(
    values: npt.ArrayLike,
    dt: float = 1.0,
    segment_length: int = SEGMENT_LENGTH,
) -> tuple[Array, Array]:
    """Return the frequencies and the power spectral density of a series.

    They come from Welch's method.
    """
    array = _read_real(values, 'values')
    return signal.welch(array, fs=1 / dt, nperseg=min(array.size, segment_length))


def _wavenumbers(shape: tuple[int, ...], spacing: float) -> Array:
    """Return the modulus of the wave vector of every Fourier mode of a periodic grid."""
    axes = np.meshgrid(*(2 * np.pi * np.fft.fftfreq(size, spacing) for size in shape), indexing='ij')
    return np.sqrt(sum(axis**2 for axis in axes))


def _mode_power(grids: Array) -> Array:
    """Return the power of every Fourier mode of the fluctuations.

    It is averaged over frames.
    """
    fluctuations = grids - grids.mean(axis=tuple(range(1, grids.ndim)), keepdims=True)
    axes = tuple(range(1, grids.ndim))
    return np.mean(np.abs(np.fft.fftn(fluctuations, axes=axes)) ** 2, axis=0) / np.prod(grids.shape[1:])


def _structure_factor(grids: Array, spacing: float = 1.0) -> tuple[Array, Array]:
    """Return the wavenumbers and the radially averaged structure factor of frames.

    The shells have a width of `2 pi / side`.
    """
    power = _mode_power(grids)
    moduli = _wavenumbers(grids.shape[1:], spacing)
    width = 2 * np.pi / (max(grids.shape[1:]) * spacing)
    shells = np.rint(moduli / width).astype(int).ravel()
    sums = np.bincount(shells, power.ravel())
    counts = np.bincount(shells)
    used = counts > 0
    used[0] = False
    return np.flatnonzero(used) * width, sums[used] / counts[used]
