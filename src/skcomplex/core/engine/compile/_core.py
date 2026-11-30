"""List the passes that the general compiler runs by default."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from ._activities import ActivitiesPass
from ._agents import AgentsPass
from ._agents_problem import AgentsProblemPass
from ._base import BasePass
from ._census import CensusPass
from ._check_fractional_noise import CheckFractionalNoisePass
from ._collect import CollectPass
from ._compile_encounters import CompileEncountersPass
from ._complex import LowerComplexPass
from ._conservation_laws import ConservationLawsPass
from ._conserved_noise import ConservedNoisePass
from ._declare_renewals import DeclareRenewalsPass
from ._draws import DrawsPass
from ._encounter_functions import EncounterFunctionsPass
from ._events import DelaysPass
from ._extend_problem import ExtendProblemPass
from ._field_functions import FieldFunctionsPass
from ._flatten import FlattenPass
from ._flows import ExpandFlowsPass, LowerFlowsPass
from ._form import FormPass
from ._fractional_form import FractionalFormPass
from ._functions import FunctionsPass
from ._jacobian import JacobianPass
from ._kernels import KernelsPass
from ._lattices import LatticeProblemPass
from ._layout import LayoutPass
from ._linear_programs import LinearProgramsPass
from ._lower_fields import LowerFieldsPass
from ._members import MemberShiftPass
from ._noise import NoisePass
from ._orders import OrdersPass
from ._owners import OwnersPass
from ._particles import BoundaryLawsPass
from ._plan import PlanPass
from ._problem import ProblemPass
from ._reductions import ReductionsPass
from ._renewal_problem import RenewalProblemPass
from ._requests import MaskRequestsPass, RequestJumpsPass, SplitRequestsPass
from ._residences import ResidencesPass
from ._rows import RowsPass
from ._scopes import ScopesPass
from ._set_apart import SetApartPass
from ._topology_functions import TopologyFunctionsPass
from ._towards import TowardsPass
from ._unpack_renewals import UnpackRenewalsPass

PASSES: tuple[BasePass, ...] = (
    FlattenPass(),
    CensusPass(),
    PlanPass(),
    LayoutPass(),
    ScopesPass(),
    CollectPass(),
    ConservationLawsPass(),
    LowerComplexPass(),
    RowsPass(),
    ResidencesPass(),
    OrdersPass(),
    DelaysPass(),
    NoisePass(),
    MemberShiftPass(),
    OwnersPass(),
    DrawsPass(),
    FormPass(),
    ReductionsPass(),
    KernelsPass(),
    FunctionsPass(),
    JacobianPass(),
    ProblemPass(),
    UnpackRenewalsPass(),
    DeclareRenewalsPass(),
    SetApartPass('renewals'),
    RenewalProblemPass(),
    ExpandFlowsPass(),
    LowerFlowsPass(),
    ExtendProblemPass('flows'),
    BoundaryLawsPass(),
    AgentsPass(),
    SetApartPass('rules'),
    AgentsProblemPass(),
    LatticeProblemPass(),
    ActivitiesPass(),
    LowerFieldsPass(),
    ConservedNoisePass(),
    FieldFunctionsPass(),
    JacobianPass('fields'),
    ExtendProblemPass('fields'),
    CheckFractionalNoisePass(),
    FractionalFormPass(),
    ExtendProblemPass('fractional'),
    CompileEncountersPass(),
    EncounterFunctionsPass(),
    JacobianPass('encounters'),
    ExtendProblemPass('encounters'),
    SplitRequestsPass(),
    MaskRequestsPass(),
    TowardsPass(),
    RequestJumpsPass(),
    TopologyFunctionsPass(),
    ExtendProblemPass('topology'),
    LinearProgramsPass(),
)
