"""Fit the model parameters of a system to the data of every individual."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import functools
import operator
from collections.abc import Hashable, Mapping
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.runtime.types import Data
from ..errors import ValidationError
from ..systems import BaseSystem
from ._calibration import CalibrationResult, calibrate
from ._runs import _check_source
from ._utils import _check_experiment, build_system, get_seeds, map_calls, set_verbosity
from .types import Bounds, SystemSource


@dataclass(frozen=True)
class IndividualCalibrationResult:
    """A result of `calibrate_individuals`, the calibration of every individual.

    It holds the calibration of every individual and a table of their estimates, one row per individual and one column
    per parameter, such as the growth rate `r` of the regions `'north'` and `'south'`. It reports the fitted tumour of
    every patient, the rates of an epidemic in every region, and the demand of every firm.

    Read more in the user guide, under Calibrate.

    Args:
        calibrations:
            The calibration of every individual.

        estimates:
            The estimates, with one row per individual and one column per parameter.

    See Also:
        calibrate_individuals: Returns this result.
        CalibrationResult: Holds the calibration of one system.

    Examples:
        >>> import pandas as pd
        >>> from skcomplex.core.experiments import IndividualCalibrationResult
        >>> table = pd.DataFrame({'r': [0.5, 0.7]}, index=pd.Index(['north', 'south'], name='individual'))
        >>> float(IndividualCalibrationResult({}, table).estimates.loc['south', 'r'])
        0.7
    """

    calibrations: dict[Hashable, CalibrationResult]
    estimates: pd.DataFrame


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags()))
def calibrate_individuals(
    system: SystemSource,
    data: Mapping[Hashable, Data],
    bounds: Bounds,
    *,
    known: Mapping[Hashable, Mapping[str, object]] | None = None,
    method: str = 'local',
    method_params: Mapping[str, object] | None = None,
    loss: str = 'squares',
    replicates: int = 1,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    verbose: int = 0,
) -> IndividualCalibrationResult:
    """Return the fit of the model parameters of a system to each individual's data.

    Each individual has its own data and may have known parameters, such as the dose a patient received. The function
    sets the known parameters on a copy of the system and calls `calibrate` on the data of that individual, so each
    fitted copy is the digital twin of one individual. The calibrations run on `executor`, each with its own seed. It
    fits the tumour of every patient of a trial, the rates of an epidemic in every region, and the demand of every firm
    of a market.

    Read more in the user guide, under Calibrate.

    Args:
        system:
            The system, whose clones take the parameters through `set_params`, or a factory of systems.

        data:
            A mapping from individual to its data, any input `as_dataset` takes, such as a mapping from state or
            observable path to `(times, values)`.

        bounds:
            A mapping from model parameter to its `(low, high)` bounds or its SciPy prior, shared by all individuals.

        known:
            A mapping from individual to its known model parameters by name, or `None` for none.

        method:
            The method of `calibrate`.

        method_params:
            The settings of the method, as `calibrate` takes them, or `None` for its defaults.

        loss:
            The loss of `calibrate`.

        replicates:
            The number of runs averaged per evaluation.

        random_state:
            The seed or the generator of the seeds of the individuals.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor that runs the calibrations.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            The calibration of every individual and the table of their estimates.

    Raises:
        ValidationError:
            There is no individual, a known parameter is also fitted or belongs to an individual without data, or
            `calibrate` rejects a setting.

        ExperimentError:
            The system is a name.

    See Also:
        calibrate: Fits one system to one set of data.

    Examples:
        >>> from skcomplex.core.experiments import calibrate_individuals
        >>> from sklearn.base import clone
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> rates = {'a': 0.4, 'b': 0.7}
        >>> runs = {k: clone(system).set_params(growth__r=r).prepare().simulate(20) for k, r in rates.items()}
        >>> data = {k: {'population.x': (run.times, run.get_values('population.x'))} for k, run in runs.items()}
        >>> result = calibrate_individuals(system, data, {'growth__r': (0.1, 2.0)})
        >>> result.estimates['growth__r'].round(2).to_dict()
        {'a': 0.4, 'b': 0.7}
    """
    with set_verbosity(verbose):
        source = _check_source(system)
        _check_experiment(calibrate_individuals, source)
        if not data:
            error_msg = 'Calibrating individuals needs the data of at least one individual.'
            raise ValidationError(error_msg)
        known = known or {}
        for individual, values in known.items():
            if individual not in data:
                error_msg = f'The individual {individual!r} has known parameters but no data.'
                raise ValidationError(error_msg)
            fitted = sorted(set(values) & set(bounds))
            if fitted:
                error_msg = (
                    f'The parameter {", ".join(fitted)} of the individual {individual!r} is both known and fitted. '
                    'Remove it from `known` or from `bounds`.'
                )
                raise ValidationError(error_msg)
        sources: list[SystemSource] = []
        for individual in data:
            values = dict(known.get(individual, {}))
            if isinstance(source, BaseSystem):
                sources.append(build_system(source, values))
            else:
                sources.append(functools.partial(source, **values))
        seeds = get_seeds(random_state, len(data))
        fits = [
            functools.partial(
                calibrate,
                individual_source,
                individual_data,
                bounds,
                method=method,
                method_params=method_params,
                loss=loss,
                replicates=replicates,
                random_state=seed,
                verbose=verbose,
            )
            for individual_source, individual_data, seed in zip(sources, data.values(), seeds, strict=True)
        ]
        calibrations = dict(zip(data, map_calls(operator.call, fits, executor), strict=True))
        table = pd.DataFrame(
            [result.estimates for result in calibrations.values()],
            index=pd.Index(list(calibrations), name='individual'),
        )
        return IndividualCalibrationResult(calibrations, table)
