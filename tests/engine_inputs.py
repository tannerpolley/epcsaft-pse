"""Pinned packet inputs shared by the property and coupled-solver cases."""

import json
from pathlib import Path
from typing import Any

import epcsaft as engine
from epcsaft import equilibrium as eq

PACKETS = Path(engine.provenance()[0]).parent / "data" / "packets"
NACL = ("water", "sodium-cation", "chloride-anion")


def mixture(packet: str, names: tuple[str, ...]) -> engine.Mixture:
    params = engine.Parameters.from_packets(PACKETS, [(packet, names)])
    # Constant Cp for an enthalpy interface test, with no claim to ion calorimetry.
    form = engine.IdealPolynomial([30.0, 0.0], 300.0, 1000.0, 50.0)
    interval = engine.IdealInterval(150, 350, True, True, engine.IdealCorrelation(form, 1e5))
    thermo = engine.ThermochemistryRecord(1e5, [[interval] for _ in names])
    return engine.Mixture(params, thermochemistry=thermo)


def direct(model: engine.Mixture, T: float, P: float, x: Any) -> Any:
    return model.pressure_actions(
        T,
        P,
        x=x,
        phase="liquid",
        directions=[engine.PressureActionDirection(composition=[0.0] * len(x))],
        observables=[
            engine.PropertyObservable.TotalEnthalpy,
            engine.PropertyObservable.LogFugacityCoefficient,
        ],
    )


def halite_declaration(version: int = 2) -> dict[str, Any]:
    solid = json.loads(
        (PACKETS / f"nist-janaf-1998-halite/{version}/parameters/parameters.json").read_text()
    )["solids"][0]
    d = solid["dissolution"]
    if version == 1:
        # Engine F3 uses the Table 34 Gibbs energy and its constant-Cp law.
        gas_constant = engine.GAS_CONSTANT_J_PER_MOL_K
        t_ref = d["T_ref_K"]
        ln_k_ref = -d["delta_G_J_per_mol"] / (gas_constant * t_ref)
        b = -(d["delta_H_J_per_mol"] - t_ref * d["delta_Cp_J_per_mol_K"]) / gas_constant
        coefficients = {
            "a": ln_k_ref - b / t_ref,
            "b": b,
            "c": d["delta_Cp_J_per_mol_K"] / gas_constant,
            "d": 0,
        }
    else:
        coefficients = d["coefficients"]
    law = eq.ReactionLogPolynomial(
        **coefficients,
        reference_temperature=d["T_ref_K"],
        temperature_min=d["valid_K"][0],
        temperature_max=d["valid_K"][1],
        standard_state_id=d["source_basis"],
    )
    reference = eq.ReactionReference(
        eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution, d["reference_pressure_Pa"]
    )
    halite = eq.Solid(
        "halite",
        formula=solid["formula"],
        correlation=law,
        reference=reference,
        molar_volume_m3_per_mol=solid["molar_volume_m3_per_mol"],
    )
    return {
        "solids": (halite,),
        "neutral_reference": eq.NeutralReference(
            solvent="water", standard_molality_mol_per_kg=1, solute_molality_ratios=solid["formula"]
        ),
    }
