"""Sample plausible parameter sets of a system and match them to observed values."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from .._tags import ExperimentTags, Tags, carry_tags
from ..engine.runtime.types import Data, Horizon
from ..errors import ExperimentError, ValidationError
from ..types import Array
from ._calibration import _check_priors
from ._runs import _check_count, _check_source
from ._sweep import sweep
from ._utils import _check_experiment, get_seeds, set_verbosity
from .types import Bounds, Scoring, SystemSource

DESIGNS = ('random', 'latin_hypercube')
MIN_PLAUSIBLE = 10


@dataclass(frozen=True)
class VirtualPopulationResult:
    """A result of `virtual_population`, the plausible rows and those selected.

    It holds the sampled parameter rows whose runs look plausible, with their scores, the share of samples that passed,
    and the rows selected to match observed values with their chance of selection. It holds virtual patients of a trial,
    plausible economies, and plausible ecosystems.

    Read more in the user guide, under Calibrate.

    Args:
        plausible:
            The plausible rows, with one column per parameter and per scorer.

        acceptance:
            The share of the sampled rows that are plausible.

        selected:
            The plausible rows selected to match the target, or `None` without a target.

        inclusion:
            The probability of inclusion of every plausible row, or `None` without a target.

    See Also:
        virtual_population: Returns this result.

    Examples:
        >>> import pandas as pd
        >>> from skcomplex.core.experiments import VirtualPopulationResult
        >>> result = VirtualPopulationResult(pd.DataFrame({'r': [0.5], 'size': [2.0]}), 0.25, None, None)
        >>> result.acceptance
        0.25
    """

    plausible: pd.DataFrame
    acceptance: float
    selected: pd.DataFrame | None
    inclusion: Array | None


def _check_constraints(constraints: Mapping[str, Sequence[float]], names: list[str]) -> dict[str, tuple[float, float]]:
    """Return the `(low, high)` range of every constrained score, after checking it.

    Args:
        constraints:
            The range of each constrained score, by the name of its scorer, such as `{'peak': (10.0, 50.0)}`.

        names:
            The names of the scorers.

    Returns:
        ranges:
            The `(low, high)` range of every constrained score, as floats.

    Raises:
        ValidationError:
            A constraint names no scorer, or a range is not an increasing pair.
    """
    checked = {}
    for name, bound in constraints.items():
        if name not in names:
            error_msg = f'The constraint {name!r} names no scorer. The scorers are {", ".join(names)}.'
            raise ValidationError(error_msg)
        low, high = (float(item) for item in bound)
        if not low < high:
            error_msg = f'The range of the constraint {name!r} must be a pair (low, high) with low < high.'
            raise ValidationError(error_msg)
        checked[name] = (low, high)
    return checked


def _get_inclusion(observed: Array, values: Array) -> Array:
    """Return the probability of inclusion of every plausible value.

    It is the density of the observed values over the density of the plausible values, both Gaussian kernel density
    estimates, scaled so that its largest value is one.
    """
    ratio = stats.gaussian_kde(observed)(values) / stats.gaussian_kde(values)(values)
    return np.asarray(ratio / ratio.max(), dtype=float)


@carry_tags(Tags('experiment', experiment_tags=ExperimentTags()))
def virtual_population(
    system: SystemSource,
    bounds: Bounds,
    scoring: Scoring,
    constraints: Mapping[str, Sequence[float]],
    *,
    n: int = 1000,
    target: Mapping[str, npt.ArrayLike] | None = None,
    design: str = 'random',
    horizon: Horizon | None = None,
    data: Data | None = None,
    random_state: int | np.random.Generator | None = None,
    executor: str | Executor = 'serial',
    verbose: int = 0,
) -> VirtualPopulationResult:
    """Return plausible parameter sets of a system, and those matching observed values.

    It draws `n` rows of parameters from the priors that `bounds` give, runs the system once per row with `sweep`, and
    keeps the rows whose scores all lie in their `constraints` ranges. With `target`, the observed values of one
    score, it picks among them with the chance of Allen et al. (2016), so the picked scores follow the observed
    spread. It samples virtual patients whose tumours look like those of a trial, economies whose growth lies in
    historical ranges, and ecosystems whose populations stay within observed counts.

    Read more in the user guide, under Calibrate.

    Args:
        system:
            The system, whose clones take the parameters through `set_params`, or a factory of systems.

        bounds:
            A mapping from model parameter or dotted path to its `(low, high)` bounds or its SciPy prior.

        scoring:
            The scorers of every run by name, as `sweep` takes them: paths of states or observables, whose last values
            they give, or functions of a trajectory that return a number.

        constraints:
            A mapping from the name of a scorer to its plausible `(low, high)` range.

        n:
            The number of sampled rows.

        target:
            A mapping from the name of one scorer to its observed values, or `None` for no selection.

        design:
            `'random'` or `'latin_hypercube'`.

        horizon:
            The end time or the frame times of every run, routed to `simulate`.

        data:
            The history routed to `prepare` of every run, such as start values or drivers, or `None` for none.

        random_state:
            The seed or the generator of the rows, and of the seeds of the runs and the selection.

        executor:
            `'serial'`, `'thread'`, `'process'`, or a `concurrent.futures` executor that runs the rows.

        verbose:
            The level of the messages of the `skcomplex` logger during the call, 0 for warnings only, 1 for progress,
            and 2 for details.

    Returns:
        result:
            The plausible rows, with one column per parameter and per scorer, the acceptance rate, and the selected rows
            and their probabilities of inclusion.

    Raises:
        ValidationError:
            The design is not a sampled one, a constraint or the target names no scorer, a range is not increasing,
            the target names more than one scorer, or `n` is not a positive integer.

        ExperimentError:
            The system is a name, no row is plausible, or fewer than ten rows are plausible with a target.

    See Also:
        sweep: Runs a system over rows of values.
        calibrate: Fits the parameters of a system to data.

    Examples:
        >>> from skcomplex.core.experiments import virtual_population
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import RateLaw
        >>> from skcomplex.core.systems import System
        >>> growth = Interaction('growth', roles={'target': 'population'}, params={'r': 1.0, 'K': 100.0},
        ...     laws=lambda s: [RateLaw(s.target.x, s.r * s.target.x * (1 - s.target.x / s.K))])
        >>> system = System(elements=[Element('population', values={'x': 10.0})], interactions=[growth])
        >>> scoring, run = {'size': 'population.x'}, {'n': 20, 'horizon': 5.0, 'random_state': 0}
        >>> result = virtual_population(system, {'growth__r': (0.1, 1.0)}, scoring, {'size': (50, 100)}, **run)
        >>> result.acceptance
        0.65
    """
    with set_verbosity(verbose):
        _check_experiment(virtual_population, _check_source(system))
        _check_count('n', n)
        if design not in DESIGNS:
            error_msg = f'Unknown design {design!r}. A virtual population samples with one of {", ".join(DESIGNS)}.'
            raise ValidationError(error_msg)
        if target is not None and len(target) != 1:
            error_msg = f'The target holds the observed values of one scorer, not of {len(target)}.'
            raise ValidationError(error_msg)
        names = list(_check_priors(bounds))
        result = sweep(
            system,
            bounds,
            design=design,
            n=n,
            horizon=horizon,
            data=data,
            scoring=scoring,
            random_state=random_state,
            executor=executor,
            verbose=verbose,
        )
        kept = list(scoring)
        frame = pd.DataFrame(
            {
                **{name: result[f'param_{name}'] for name in names},
                **{name: np.asarray(result[f'score_{name}'], dtype=float) for name in kept},
            },
        )
        ranges = _check_constraints(constraints, kept)
        inside = {name: frame[name].between(low, high).to_numpy() for name, (low, high) in ranges.items()}
        plausible_rows = np.logical_and.reduce([*inside.values(), np.ones(len(frame), dtype=bool)])
        if not plausible_rows.any():
            worst = min(inside, key=lambda name: int(inside[name].sum()))
            low, high = ranges[worst]
            error_msg = (
                f'No row of the virtual population is plausible. The constraint {worst!r} in ({low:g}, {high:g}) '
                f'rejected {int((~inside[worst]).sum())} of {n} rows.'
            )
            raise ExperimentError(error_msg)
        plausible = frame[plausible_rows].reset_index(drop=True)
        acceptance = len(plausible) / n
        if target is None:
            return VirtualPopulationResult(plausible, acceptance, None, None)
        [(name, observed)] = target.items()
        if name not in kept:
            error_msg = f'The target {name!r} names no scorer. The scorers are {", ".join(kept)}.'
            raise ValidationError(error_msg)
        if len(plausible) < MIN_PLAUSIBLE:
            error_msg = (
                f'Selection by inclusion estimates densities and needs at least {MIN_PLAUSIBLE} plausible rows, not '
                f'{len(plausible)}. Sample more rows or widen the constraints.'
            )
            raise ExperimentError(error_msg)
        inclusion = _get_inclusion(np.asarray(observed, dtype=float), plausible[name].to_numpy(dtype=float))
        rng = np.random.default_rng(get_seeds(random_state, 1)[0])
        selected = plausible[rng.random(len(plausible)) < inclusion].reset_index(drop=True)
        return VirtualPopulationResult(plausible, acceptance, selected, inclusion)
