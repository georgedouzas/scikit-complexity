"""Define experiments, the functions that study a system through many runs.

They are sweeps, ensembles, scenarios, sensitivity, basin stability, orbit diagrams, calibration, posterior coverage,
identifiability, virtual populations, the calibration of individuals, and the identification of a system from data.
Each is a function of a system or of data, as the model selection functions of scikit-learn are, and returns a dict of
arrays, as `cross_validate` does, or a frozen result. As `cross_val_score` fits clones of an estimator, an experiment
clones the system, sets parameters with `set_params`, prepares the clone, and simulates it, and it prepares once when
only dotted paths change.
"""

from ._basin_stability import BasinStabilityResult, basin_stability
from ._calibration import CalibrationResult, calibrate
from ._coverage import CoverageResult, posterior_coverage
from ._ensemble import ensemble
from ._identifiability import IdentifiabilityResult, identifiability
from ._identify import identify
from ._individuals import IndividualCalibrationResult, calibrate_individuals
from ._orbit_diagram import OrbitDiagramResult, orbit_diagram
from ._scenarios import compare_scenarios
from ._sensitivity import SensitivityResult, sensitivity
from ._sweep import sweep
from ._virtual_population import VirtualPopulationResult, virtual_population

__all__: list[str] = [
    'BasinStabilityResult',
    'CalibrationResult',
    'CoverageResult',
    'IdentifiabilityResult',
    'IndividualCalibrationResult',
    'OrbitDiagramResult',
    'SensitivityResult',
    'VirtualPopulationResult',
    'basin_stability',
    'calibrate',
    'calibrate_individuals',
    'compare_scenarios',
    'ensemble',
    'identifiability',
    'identify',
    'orbit_diagram',
    'posterior_coverage',
    'sensitivity',
    'sweep',
    'virtual_population',
]
