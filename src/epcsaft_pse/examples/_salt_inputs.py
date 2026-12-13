"""Source declarations for aqueous NaCl/KCl examples on the pinned Engine packets."""

import json
import math
import os
from functools import cache
from pathlib import Path
from typing import Any

import epcsaft as engine
from epcsaft import equilibrium as eq
from epcsaft.eos import solid_calorics

WATER, NA, K, CL = "water", "sodium-cation", "potassium-cation", "chloride-anion"
NACL = (WATER, NA, CL)


@cache
def _local_wheel_dir() -> Path | None:
    # A local wheel pin reports its path; scripts/fetch-engine-inputs.sh puts
    # the pinned commit's source files beside it. Bare wheel directories without
    # fetched source inputs fall back to installed packets or EPCSAFT_SOURCE_DIR.
    wheel = engine.provenance()[0]
    if isinstance(wheel, Path):
        parent = wheel.parent
        if (parent / "data" / "packets").is_dir() or (parent / "engine").is_dir():
            return parent
    return None


def engine_source_root() -> Path:
    """Return the Engine source tree that holds packets and reference inputs.

    ``EPCSAFT_SOURCE_DIR`` names an epcsaft checkout or extracted GitHub
    release archive; otherwise a local wheel pin's directory is used.
    """
    if root := os.environ.get("EPCSAFT_SOURCE_DIR"):
        return Path(root)
    if (root_dir := _local_wheel_dir()) is not None:
        return root_dir
    raise FileNotFoundError(
        "The installed Engine has no local source files; set EPCSAFT_SOURCE_DIR "
        "to an epcsaft checkout or extracted GitHub release archive "
        "(tannerpolley/epcsaft v<version> release) at the installed version."
    )


def packet_root() -> Path:
    """Return the Engine packet root.

    Order: ``EPCSAFT_PACKETS_DIR``, then ``data/packets`` under
    engine_source_root, then the installed packets.
    """
    if root := os.environ.get("EPCSAFT_PACKETS_DIR"):
        return Path(root)
    try:
        return engine_source_root() / "data" / "packets"
    except FileNotFoundError:
        return engine.installed_packet_root()


def halite_declaration(version: int = 2, *, calorics: bool = False) -> dict[str, Any]:
    solid = json.loads(
        (packet_root() / f"nist-janaf-1998-halite/{version}/parameters/parameters.json").read_text()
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
        eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution,
        d["reference_pressure_Pa"],
    )
    halite = eq.Solid(
        solid["solid_id"],
        formula=solid["formula"],
        calorics=solid_calorics(solid["intervals"], solid["standard_pressure_Pa"]) if calorics else (),
        correlation=law,
        reference=reference,
        molar_volume_m3_per_mol=solid["molar_volume_m3_per_mol"],
    )
    return {
        "solids": (halite,),
        "neutral_reference": eq.NeutralReference(
            solvent="water",
            standard_molality_mol_per_kg=1,
            solute_molality_ratios=solid["formula"],
        ),
    }


def mixed_salt_declaration() -> dict[str, Any]:
    declaration = halite_declaration(version=1)
    # PHREEQC pitzer.dat (phreeqpython 1.6.2), PHASES/Sylvite, log10 K and Vm (cm³/mol).
    ln10 = math.log(10)
    law = eq.ReactionLogPolynomial(
        -50.571 * ln10,
        1.3135e4 * ln10,
        0,
        9.8815e-2 * ln10,
        298.15,
        273.15,
        473.15,
        "molality-infinite-dilution",
        e=-1.3754e6 * ln10,
        f=-7.393e-5 * ln10,
    )
    declaration["solids"] += (
        eq.Solid(
            "sylvite",
            formula={K: 1, CL: 1},
            correlation=law,
            reference=eq.ReactionReference(eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution, 101325),
            molar_volume_m3_per_mol=37.5e-6,
        ),
    )
    declaration["neutral_reference"] = eq.NeutralReference(
        solvent=WATER,
        standard_molality_mol_per_kg=1,
        solute_molality_ratios={NA: 1, K: 1, CL: 2},
    )
    return declaration
