"""Engine activities reported on the inlet of a PrOMMiS ion-exchange unit (S4b)."""

from collections.abc import Mapping
from typing import Any

from epcsaft import Mixture

from .adapters import adapt_mcas
from .block import EpcsaftBlock
from .watertap import _require


def adapt_ion_exchange(
    unit: Any,
    *,
    model: Mixture,
    species: Mapping[str, str],
    counter_ion: str,
    outputs: Mapping[Any, Any],
    solvent: str | None = None,
    **options: Any,
) -> EpcsaftBlock:
    """Report Engine activities (a_i, γ±, activity ratios) on `process_flow.properties_in[t]`.

    The block is `properties_in[t].epcsaft_activity`; each output row defines its own
    variable, so the IX unit's DOF and solution are unchanged. Isotherms stay in PrOMMiS.
    """
    ix = _require("prommis.ion_exchange.ion_exchange_multicomponent", "prommis")
    if not isinstance(unit, ix.IonExchangeMultiCompData):
        raise TypeError("unit must be a PrOMMiS IonExchangeMultiComp")
    state = unit.process_flow.properties_in[unit.flowsheet().time.first()]
    state.epcsaft_activity = adapt_mcas(
        state,
        model=model,
        species=species,
        counter_ion=counter_ion,
        outputs=outputs,
        solvent=solvent,
        **options,
    )
    return state.epcsaft_activity
