"""Process systems engineering interfaces for the ePC-SAFT Engine."""

from ._contactor.dynamics import check_dynamic_contactor as check_dynamic_contactor
from ._contactor.guards import SaltDomain as SaltDomain
from ._contactor.guards import check_salt_domain as check_salt_domain
from ._contactor.guards import check_third_phase as check_third_phase
from ._contactor.solids import check_solid_branches as check_solid_branches
from .adapters import adapt_generic as adapt_generic
from .adapters import adapt_mcas as adapt_mcas
from .adapters import generic_property_configuration as generic_property_configuration
from .block import ActivityReferenceError as ActivityReferenceError
from .block import EpcsaftBlock as EpcsaftBlock
from .block import check_activity_reference as check_activity_reference
from .block import refresh_activity_references as refresh_activity_references
from .mscontactor import adapt_mscontactor as adapt_mscontactor
from .mscontactor import check_reactive_inlets as check_reactive_inlets
from .mscontactor import mscontactor_reactions as mscontactor_reactions
from .onset import FluidOnsetPhase as FluidOnsetPhase
from .onset import FluidOnsetState as FluidOnsetState
from .onset import OnsetResult as OnsetResult
from .onset import SolidOnsetBlock as SolidOnsetBlock
from .onset import SolidOnsetState as SolidOnsetState
from .onset import solve_onset as solve_onset
from .prommis import adapt_ion_exchange as adapt_ion_exchange
from .properties import MAX_NACL_MOL_KG as MAX_NACL_MOL_KG
from .properties import (
    ConservedEquilibriumParameterBlock as ConservedEquilibriumParameterBlock,
)
from .properties import EnthalpyBasisError as EnthalpyBasisError
from .properties import SaturationBranchError as SaturationBranchError
from .properties import carbonation_sle as carbonation_sle
from .properties import check_enthalpy_consumers as check_enthalpy_consumers
from .properties import check_saturation_branch as check_saturation_branch
from .properties import salt_coordinate as salt_coordinate
from .solver import get_coupled_cyipopt_solver as get_coupled_cyipopt_solver
from .watertap import adapt_nanofiltration_dspmde as adapt_nanofiltration_dspmde
