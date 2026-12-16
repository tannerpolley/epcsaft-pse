"""State block adapters for the WaterTAP and IDAES property packages."""

from collections.abc import Mapping
from typing import Any

from epcsaft import Mixture
from epcsaft.idaes import property_configuration
from idaes.core import MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.models.properties.modular_properties.state_definitions import FcTP, FTPx  # type: ignore[import-untyped]
from pyomo.environ import value  # type: ignore[import-untyped]

from .block import EpcsaftBlock


def adapt_mcas(
    state: Any,
    *,
    model: Mixture,
    species: Mapping[str, str],
    counter_ion: str | None = None,
    solvent: str | None = None,
    composition: str | None = None,
    temperature: Any = None,
    pressure: Any = None,
    **options: Any,
) -> EpcsaftBlock:
    """Bind an MCAS liquid state to an Engine block.

    Composition defaults to MCAS's material-flow basis. Select
    `conc_mass_phase_comp` to use MCAS mass concentrations. Name the
    counter-ion for charged records. Make up charge on the MCAS state.
    By default, use the sole MCAS solvent if it is mapped in `species`.
    `temperature` and `pressure` replace the state's own, e.g. with a fixed unit
    inlet temperature for an activity reference on a state whose own is free.
    """
    if composition is None:
        composition = {
            MaterialFlowBasis.molar: "flow_mol_phase_comp",
            MaterialFlowBasis.mass: "flow_mass_phase_comp",
        }[state.get_material_flow_basis()]
    if composition not in ("flow_mol_phase_comp", "flow_mass_phase_comp", "conc_mass_phase_comp"):
        raise ValueError(f"Unsupported MCAS composition {composition!r}")

    charges = dict(zip(model.component_ids, model.parameters.charge_numbers, strict=True))
    for key, component in species.items():
        if key not in state.component_list or component not in charges:
            raise ValueError(f"Unknown MCAS or Engine species in mapping {key!r} -> {component!r}")
        # MCAS stores charges for solutes only. Its solvent is neutral.
        charge = value(state.charge_comp[key]) if key in state.params.solute_set else 0
        if charge != charges[component]:
            raise ValueError(
                f"MCAS charge_comp for {key} is {charge:g}, but Engine charge for "
                f"{component} is {charges[component]:g}"
            )

    if solvent is None and len(state.params.solvent_set) == 1:
        candidate = next(iter(state.params.solvent_set))
        if candidate in species:
            solvent = candidate

    return EpcsaftBlock(
        model=model,
        state={
            "temperature": state.temperature if temperature is None else temperature,
            "pressure": state.pressure if pressure is None else pressure,
        },
        composition=getattr(state, composition),
        index=("Liq",),
        species=species,
        counter_ion=counter_ion,
        solvent=solvent,
        molar_masses=state.params.mw_comp,
        **options,
    )


def adapt_generic(
    state: Any,
    *,
    model: Mixture,
    phase: str | None = None,
    species: Mapping[str, str] | None = None,
    **options: Any,
) -> EpcsaftBlock:
    """Bind a Generic FcTP or FTPx phase to an Engine block with live species weights.

    The phase defaults to the only phase in a single-phase package. The Engine
    checks electroneutrality directly at the supplied composition.
    """
    definition = state.params.config.state_definition
    if definition not in (FcTP, FTPx):
        raise ValueError("The Generic adapter requires the FcTP or FTPx state definition")
    if phase is None:
        if len(state.phase_list) != 1:
            raise ValueError("Select a phase for a multiphase Generic state")
        phase = state.phase_list.first()
    phase_data = state.params.get_phase(phase)
    if not (phase_data.is_liquid_phase() or phase_data.is_vapor_phase()):
        raise ValueError(f"Unsupported Generic phase {phase!r}")
    single_fctp = definition is FcTP and len(state.phase_list) == 1
    return EpcsaftBlock(
        model=model,
        state={"temperature": state.temperature, "pressure": state.pressure},
        composition=state.flow_mol_comp if single_fctp else state.flow_mol_phase_comp,
        index=() if single_fctp else (phase,),
        species=species,
        phase="liquid" if phase_data.is_liquid_phase() else "vapor",
        counter_ion=None,
        _allow_uneliminated_charge=True,
        **options,
    )


def generic_property_configuration(
    model: Mixture, *, state_definition: Any = FcTP, **options: Any
) -> dict[str, Any]:
    """Declare the Engine's Generic EoS hook with FcTP (default) or FTPx.

    Options are passed to `epcsaft.idaes.property_configuration`. For FcTP,
    give the component-flow bounds under `flow_mol_comp`. Use the Generic
    state block initializer to seed apparent species before solving.
    """
    if state_definition not in (FcTP, FTPx):
        raise ValueError("Select the FcTP or FTPx state definition")
    configuration = property_configuration(model, **options)
    configuration["state_definition"] = state_definition
    return configuration
