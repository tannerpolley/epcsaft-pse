"""S8a. Properties of an isothermal MCAS concentrate after pure-water removal.

The block returns the constant-volume osmotic pressure
approximation in Pa using the pure-water molar volume at 298.15 K
and 1 bar. The printed summary converts Pa to bar.
"""

import csv
from dataclasses import dataclass
from statistics import mean
from typing import Any

import epcsaft as engine
import pyomo.environ as p  # type: ignore[import-untyped]
from idaes.core import FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from watertap.property_models.multicomp_aq_sol_prop_pack import MCASParameterBlock  # type: ignore[import-untyped]

from epcsaft_pse import adapt_mcas, get_coupled_cyipopt_solver
from epcsaft_pse.examples._salt_inputs import NACL, packet_root

SPECIES = dict(zip(("H2O", "Na_+", "Cl_-"), NACL, strict=True))
T, P = 298.15, 1e5
HAMER_WU = "hamer-wu-1972-aqueous-alkali-halides/1/observations/hamer-wu-1972-aqueous-alkali-halides.csv"


@dataclass(frozen=True)
class ActivityRow:
    molality: float
    observed: float
    predicted: float

    @property
    def relative_deviation(self) -> float:
        return self.predicted / self.observed - 1


@dataclass
class BrineResult:
    model: Any
    termination: str
    audit: dict[str, Any]
    activity_rows: list[ActivityRow]

    @property
    def aard_through_2(self) -> float:
        return mean(abs(r.relative_deviation) for r in self.activity_rows if r.molality <= 2)


def main() -> BrineResult:
    """Remove 25% of the water from 3 molal NaCl and evaluate the concentrate."""
    mixture = engine.Mixture(
        engine.Parameters.from_packets(packet_root(), [("held-cameretti-sadowski-2008/3", NACL)])
    )
    mw_water = mixture.parameters.molar_masses[0]
    m = p.ConcreteModel()
    m.fs = fs = FlowsheetBlock(dynamic=False)
    fs.params = MCASParameterBlock(
        solute_list=["Na_+", "Cl_-"],
        charge={"Na_+": 1, "Cl_-": -1},
        mw_data={"H2O": mw_water, "Na_+": 0.02298977, "Cl_-": 0.035453},
        material_flow_basis=MaterialFlowBasis.molar,
    )
    fs.stream = fs.params.build_state_block(("feed", "brine"), defined_state=True)
    feed, brine = fs.stream["feed"], fs.stream["brine"]
    for state in (feed, brine):
        state.temperature.fix(T)
        state.pressure.fix(P)
    for j, flow in zip(SPECIES, (1 / mw_water, 3, 3), strict=True):
        feed.flow_mol_phase_comp["Liq", j].fix(flow)
        brine.flow_mol_phase_comp["Liq", j].set_value(flow)

    @fs.Expression(SPECIES)
    def withdrawn(fs: Any, j: str) -> Any:
        return 0.25 * feed.flow_mol_phase_comp["Liq", j] if j == "H2O" else 0 * p.units.mol / p.units.s

    @fs.Constraint(SPECIES)
    def balance(fs: Any, j: str) -> Any:
        return feed.flow_mol_phase_comp["Liq", j] == brine.flow_mol_phase_comp["Liq", j] + fs.withdrawn[j]

    for j in SPECIES:
        iscale.constraint_scaling_transform(fs.balance[j], 1 / p.value(feed.flow_mol_phase_comp["Liq", j]))

    fs.brine = adapt_mcas(
        brine,
        model=mixture,
        mode="property",
        species=SPECIES,
        solvent="H2O",
        counter_ion="Cl_-",
        outputs={
            ("osmotic_pressure_constant_volume", None): None,
            ("water_activity", None): None,
            ("density", None): None,
        },
    )
    fs.brine.initialize()
    # One binary64 ulp of the ~5.77e4 mol/m^3 brine density is ~7.28e-12 mol/m^3,
    # so unscaled constr_viol_tol=1e-12 is below machine precision for scaled density rows.
    solution = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-10).solve(m)
    reference = mixture.reference(T, P, solvent_fractions=(1, 0, 0), ions=NACL[1:], stoichiometry=(1, 1))
    rows = []
    with (packet_root() / HAMER_WU).open(newline="") as observations:
        for row in csv.DictReader(observations):
            molality = float(row["molality_mol_kg"])
            if row["salt"] == "NaCl" and 0.001 <= molality <= 6:
                gamma = reference.activity(molality).mean_ionic_molality_scale
                rows.append(ActivityRow(molality, float(row["gamma_pm_m"]), gamma))
    return BrineResult(m, str(solution.solver.termination_condition), fs.brine.audit(), rows)


if __name__ == "__main__":
    result = main()
    outputs = result.model.fs.brine.outputs
    print(
        f"{result.termination}, 4 mol/kg NaCl, constant-volume osmotic pressure "
        f"{outputs['osmotic_pressure_constant_volume', None]() / 1e5:.5f} bar, "
        f"water activity {outputs['water_activity', None]():.8f}, molar density {outputs['density', None]():.3f} mol/m³"
    )
    print(f"Hamer–Wu mean absolute relative deviation through 2 mol/kg: {result.aard_through_2:.3%}")
    for row in result.activity_rows:
        if row.molality > 2:
            print(
                f"{row.molality:g} mol/kg: signed mean ionic activity coefficient deviation {row.relative_deviation:+.3%}"
            )
    if result.termination != "optimal":
        raise SystemExit(1)
