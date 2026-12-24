"""Pinned packet inputs shared by the property and coupled-solver cases."""

import json
import math
from pathlib import Path
from typing import Any

import epcsaft as engine

from epcsaft_pse.examples._salt_inputs import NACL, halite_declaration, packet_root

__all__ = [
    "NACL",
    "direct",
    "halite_declaration",
    "mixture",
    "packet_root",
    "permittivity_model",
    "raw_ln_activity",
]


def mixture(packet: str, names: tuple[str, ...]) -> engine.Mixture:
    params = engine.Parameters.from_packets(packet_root(), [(packet, names)])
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


def raw_ln_activity(model: engine.Mixture, T: float, P: float, moles: dict[str, float]) -> dict[str, float]:
    """Design v3 S3 ln a_i of monovalent ions from the Engine State and Reference alone."""
    ids = model.component_ids
    charges = dict(zip(ids, model.parameters.charge_numbers, strict=True))
    assert set(charges.values()) <= {-1, 0, 1}
    total = sum(moles.values())
    x = [moles[j] / total for j in ids]
    water = ids.index("water")
    molar_masses = model.parameters.molar_masses
    assert molar_masses is not None
    mw = molar_masses[water]
    ln_phi = model.state(T, P=P, x=x, phase="liquid").log_fugacity_coefficient
    assert ln_phi is not None
    partner = {1: next(j for j in ids if charges[j] < 0), -1: next(j for j in ids if charges[j] > 0)}
    out = {}
    for i, j in enumerate(ids):
        if charges[j]:
            reference = model.reference(
                T,
                1e5,
                solvent_fractions=[float(k == water) for k in range(len(ids))],
                ions=(j, partner[charges[j]]),
                stoichiometry=(1, 1),
            )
            assert reference.log_fugacity is not None
            ln_phi_i, ln_phi_dilute = ln_phi[i], reference.log_fugacity[0]
            assert mw is not None and ln_phi_i is not None and ln_phi_dilute is not None
            molality = moles[j] / (moles["water"] * mw)
            out[j] = ln_phi_i - ln_phi_dilute + math.log(x[water] * P / 1e5 * molality)
    return out


def permittivity_model(density: bool = False) -> engine.Mixture:
    """Four-component test inputs for differentiating the two bulk dielectric laws."""
    from carbonation_inputs import CL, LI, NA, PARAMETERS, WATER

    doc = json.loads(PARAMETERS.read_text())
    law = next(
        c for c in doc["correlations"] if c["component_id"] == WATER and c["family"] == "relative_permittivity"
    )
    if density:
        family = next(f for f in doc["model_families"] if f["kind"] == "permittivity")
        family["choice"] = "solvent-density-temperature"
        doc["correlations"].remove(law)
        doc["model_coefficients"] = [
            c for c in doc["model_coefficients"] if c["family"] != "ion_fraction_suppression_coefficient"
        ]
        water = next(c for c in doc["components"] if c["component_id"] == WATER)
        for name, magnitude, unit in (
            ("dielectric_volume", 0.3777, "liter / mole"),
            ("dielectric_temperature", 1403, "kelvin"),
        ):
            water["coefficients"].append(
                {
                    "identity": f"component/water/{name}",
                    "family": name,
                    "value": {"magnitude": magnitude, "unit": unit},
                    "provenance": {"source_id": "yang-2024", "locator": "Table 6"},
                }
            )
    else:
        mea = json.loads((Path(__file__).parent / "data/mea/parameters.json").read_text())
        polynomial = next(
            c for c in mea["correlations"] if c["component_id"] == WATER and c["family"] == "relative_permittivity"
        )
        law.update(polynomial)
    return engine.Mixture(engine.Parameters.from_mapping(doc, components=(WATER, LI, NA, CL)))
