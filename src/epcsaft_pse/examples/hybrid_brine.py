"""Concentrate neutral brine and dose HCl to keep calcite at or below saturation.

Reaktoro speciates the concentrate at the feed pH before dosing. The
objective uses the constant-volume osmotic pressure approximation in bar
at 298.15 K and 1 bar. The held-2014-strategy2 v2 record uses water and NaCl,
with chloride equal to sodium. It omits the Ca²⁺, HCO₃⁻ and HCl traces.
The dimensionless objective weights are illustrative and carry no real-plant claim.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum
from typing import Any

import epcsaft as engine
import idaes.core.util.scaling as iscale  # type: ignore[import-untyped]
import pyomo.environ as p  # type: ignore[import-untyped]
from reaktoro_pse.reaktoro_block import ReaktoroBlock  # type: ignore[import-untyped]

from epcsaft_pse import EpcsaftBlock, get_coupled_cyipopt_solver
from epcsaft_pse.examples._salt_inputs import packet_root

FEED = {"H2O": 55.508, "Na": 1.0, "Cl": 1.0, "Ca": 0.004, "HCO3": 0.008}  # mol/s
NACL = ("water", "sodium-cation", "chloride-anion")
CALCITE = ("scalingTendency", "Calcite")
PH = ("pH", None)
u = p.units
FLOW = u.mol / u.s


def _chemistry_model(recovery: float, dose: float) -> Any:
    """Construct a fresh Pitzer property model at the specified starting inputs."""
    m = p.ConcreteModel()
    m.temperature = p.Var(initialize=298.15, units=u.K)
    m.pressure = p.Var(initialize=1e5, units=u.Pa)
    m.feed_pH = p.Var(initialize=7.5)
    for var in (m.temperature, m.pressure, m.feed_pH):
        var.fix()
    m.concentrate = p.Var(FEED, initialize=FEED, units=FLOW)
    m.concentrate["H2O"].set_value(FEED["H2O"] * (1 - recovery))
    m.acid = p.Var(initialize=dose, bounds=(1e-8, 1e-2), units=FLOW)
    m.chemistry = ReaktoroBlock(
        database="PhreeqcDatabase",
        database_file="pitzer.dat",
        aqueous_phase={
            "composition": m.concentrate,
            "convert_to_rkt_species": True,
            "activity_model": "ActivityModelPitzer",
        },
        system_state={"temperature": m.temperature, "pressure": m.pressure, "pH": m.feed_pH},
        chemistry_modifier={"HCl": m.acid},
        build_speciation_block=True,
        outputs={CALCITE: None, PH: None},
    )
    return m


def _coupled_model(recovery: float, derivatives: str) -> Any:
    m = _chemistry_model(recovery, 1e-4)
    m.recovery = p.Var(initialize=recovery, bounds=(0.05, 0.8))

    @m.Expression(FEED)
    def product(m: Any, species: str) -> Any:
        return FEED["H2O"] * FLOW * m.recovery if species == "H2O" else 0 * FLOW

    @m.Constraint(FEED)
    def split(m: Any, species: str) -> Any:
        return m.concentrate[species] + m.product[species] == FEED[species] * FLOW

    mixture = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/2", NACL)]))
    m.osmotic_pressure_constant_volume = p.Var(initialize=80, units=u.bar)
    m.brine = EpcsaftBlock(
        model=mixture,
        state={"temperature": m.temperature, "pressure": m.pressure},
        composition=m.concentrate,
        species={"H2O": NACL[0], "Na": NACL[1], "Cl": NACL[2]},
        solvent="H2O",
        counter_ion="Cl",
        derivatives=derivatives,
        outputs={("osmotic_pressure_constant_volume", None): m.osmotic_pressure_constant_volume},
    )
    m.objective = p.Objective(
        expr=-m.recovery
        + 0.5 * m.recovery * m.osmotic_pressure_constant_volume / (100 * u.bar)
        + 100 * m.acid / FLOW
    )
    # Normalize split rows by feed flows and the HCl dose by 0.001 mol/s.
    for species, amount in FEED.items():
        iscale.set_scaling_factor(m.concentrate[species], 1 / amount)
        iscale.constraint_scaling_transform(m.split[species], 1 / amount)
    iscale.set_scaling_factor(m.recovery, 1)
    iscale.set_scaling_factor(m.acid, 1e3)
    m.brine.initialize()
    m.chemistry.initialize()
    m.chemistry.outputs[CALCITE].setub(1)
    return m


@dataclass(frozen=True)
class Balance:
    """Signed inlet minus outlet (net charge for a phase), and its S8 scale."""

    residual_mol_s: float
    scale_mol_s: float


def _charge(terms: Iterable[float]) -> Balance:
    charged_flows = tuple(terms)
    return Balance(fsum(charged_flows), fsum(map(abs, charged_flows)))


@dataclass
class HybridBrineResult:
    """Optimum and closure records on the analytical split and speciated dosing bases."""

    termination: str
    hessian_approximation: str
    recovery: float
    acid_mol_s: float
    osmotic_pressure_constant_volume_bar: float
    objective: float
    calcite_scaling_tendency: float
    pH: float
    audit: dict[str, Any]
    split_balances: dict[str, Balance]
    dosing_balances: dict[str, Balance]
    phase_charges: dict[str, Balance]
    speciation_adjustment_mol_s: dict[str, float]


def main(initial_recovery: float = 0.3, derivatives: str = "exact") -> HybridBrineResult:
    """Solve S8d with exact/hybrid or first-order/limited-memory derivatives."""
    m = _coupled_model(initial_recovery, derivatives)
    solver = get_coupled_cyipopt_solver(m, tol=1e-10, constr_viol_tol=1e-10, dual_inf_tol=1e-8)
    solution = solver.solve(m)
    concentrate = {s: float(p.value(m.concentrate[s])) for s in FEED}
    product = {s: p.value(m.product[s]) for s in FEED}
    acid = p.value(m.acid)
    # Reaktoro reconstructs the fixed-pH analysis before adding HCl. Only
    # the second equilibrium is closed to all elements (including dosed H, Cl).
    undosed = m.chemistry.speciation_block.rkt_state.state.props()
    dosed = m.chemistry.rkt_state.state
    nominal = {
        "H": 2 * concentrate["H2O"] + concentrate["HCO3"],
        "O": concentrate["H2O"] + 3 * concentrate["HCO3"],
        "C": concentrate["HCO3"],
        "Na": concentrate["Na"],
        "Cl": concentrate["Cl"],
        "Ca": concentrate["Ca"],
    }
    dosing: dict[str, Balance] = {}
    adjustments: dict[str, float] = {}
    for element, analytical_amount in nominal.items():
        speciated = float(undosed.elementAmount(element))
        adjustments[element] = speciated - analytical_amount
        inlet = speciated + (acid if element in ("H", "Cl") else 0.0)
        dosing[element] = Balance(inlet - float(dosed.props().elementAmount(element)), inlet)
    charges = {"Na": 1, "Cl": -1, "Ca": 2, "HCO3": -1}
    return HybridBrineResult(
        termination=str(solution.solver.termination_condition),
        hessian_approximation=solver.options.get("hessian_approximation", "exact"),
        recovery=p.value(m.recovery),
        acid_mol_s=acid,
        osmotic_pressure_constant_volume_bar=p.value(m.osmotic_pressure_constant_volume),
        objective=p.value(m.objective),
        calcite_scaling_tendency=p.value(m.chemistry.outputs[CALCITE]),
        pH=p.value(m.chemistry.outputs[PH]),
        audit=m.brine.audit(),
        split_balances={
            s: Balance(fsum((amount, -concentrate[s], -product[s])), amount) for s, amount in FEED.items()
        },
        dosing_balances=dosing,
        phase_charges={
            "product": _charge(z * product[s] for s, z in charges.items()),
            "concentrate": _charge(z * concentrate[s] for s, z in charges.items()),
            "dosed_aqueous": _charge(
                sp.charge() * float(dosed.speciesAmount(sp.name())) for sp in dosed.system().species()
            ),
        },
        speciation_adjustment_mol_s=adjustments,
    )


if __name__ == "__main__":
    result = main()
    print(
        f"{result.termination}, recovery {result.recovery:.8f}, HCl {result.acid_mol_s:.9f} mol/s, "
        f"constant-volume osmotic pressure {result.osmotic_pressure_constant_volume_bar:.6f} bar, "
        f"objective {result.objective:.9f}, "
        f"calcite tendency {result.calcite_scaling_tendency:.9f}, pH {result.pH:.6f}"
    )
    print("Fixed-pH speciation adjustments (mol/s)", result.speciation_adjustment_mol_s)
    if result.termination != "optimal":
        raise SystemExit(1)
