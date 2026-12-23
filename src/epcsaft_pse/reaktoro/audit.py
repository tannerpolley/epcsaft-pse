"""Element, charge and water-basis accounting for a solved ReaktoroBlock."""

from collections.abc import Mapping
from typing import Any

from .species import Balance, charge_balance, element_amounts


def closure(
    reaktoro_block: Any, inlet: Mapping[str, float], *, names: Mapping[str, str] | None = None,
    modifiers: Mapping[str, float] = {}, water: tuple[str, float, float] | None = None,
) -> dict[str, Any]:
    """Separate fixed-pH reconstruction from the closed, optionally dosed equilibrium."""
    database = reaktoro_block.rkt_state.database
    nominal = element_amounts(inlet, database, names)
    additions = element_amounts(modifiers, database)
    outlet = reaktoro_block.rkt_state.state
    speciation = getattr(reaktoro_block, "speciation_block", None)
    adjustments = {}
    balances = {}
    for symbol in nominal.keys() | additions.keys():
        amount = nominal.get(symbol, 0.0)
        if speciation is not None:
            reconstructed = float(speciation.rkt_state.state.props().elementAmount(symbol))
            adjustments[symbol] = reconstructed - amount
            amount = reconstructed
        amount += additions.get(symbol, 0.0)
        balances[symbol] = Balance(amount - float(outlet.props().elementAmount(symbol)), amount)
    charge = charge_balance(
        sp.charge() * float(outlet.speciesAmount(sp.name())) for sp in outlet.system().species()
    )
    basis = {}
    if water is not None:
        _, engine_mass, rkt_mass = water
        basis = {"engine_kg_per_mol": engine_mass, "reaktoro_kg_per_mol": rkt_mass,
                 "relative_difference": (rkt_mass - engine_mass) / engine_mass}
    return {"elements": balances, "charge": charge, "speciation_adjustment": adjustments, "water_basis": basis}
