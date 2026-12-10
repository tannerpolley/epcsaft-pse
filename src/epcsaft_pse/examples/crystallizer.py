"""S8b. Mixed chloride crystallization, first-solid onset, and a halite-only heat balance."""

import json
from dataclasses import dataclass, replace
from math import fsum
from typing import Any

import epcsaft as engine
import pyomo.environ as p  # type: ignore[import-untyped]
from epcsaft import equilibrium as eq

from epcsaft_pse import EpcsaftBlock, get_coupled_cyipopt_solver
from epcsaft_pse.examples._salt_inputs import (
    CL,
    NA,
    NACL,
    WATER,
    K,
    engine_source_root,
    halite_declaration,
    mixed_salt_declaration,
    packet_root,
)

T, P = 298.15, 101325.0
STATE = {"temperature": T, "pressure": P}
H = ("system_enthalpy", None)
HELD = "held-2014-strategy2/2"
LOVERA = {NA: 5.105, K: 2.183}  # Lovera 2019, Table 3 (mol/kg water)
PHREEQC = {NA: 5.1065, K: 2.0902}  # PHREEQC pitzer.dat invariant (mol/kg water)


def _outlet(
    model: engine.Mixture,
    feed: dict[str, Any],
    declaration: dict[str, Any],
    *,
    energy: bool = False,
) -> Any:
    problem = eq.Problem(
        T=T,
        P=P,
        phases=[eq.Phase("brine", kind="liquid", support=model.component_ids)],
        feed=eq.Amounts({k: p.value(n) for k, n in feed.items()}),
        **declaration,
    )
    outputs: dict[Any, Any] = {("phase_comp_amount", ("brine", j)): None for j in feed}
    outputs.update({("solid_amount", s.name): None for s in problem.solids})
    if energy:
        outputs[H] = None
    return EpcsaftBlock(
        model=model,
        problem=problem,
        mode="equilibrium",
        state=STATE,
        composition=feed,
        basis="mol",
        counter_ion=CL,
        outputs=outputs,
    )


def _mixed_feed(water: float, kcl: Any) -> dict[str, Any]:
    """Two moles of NaCl per mole of KCl, in one kg of water."""
    return {WATER: water, NA: 2 * kcl, K: kcl, CL: 3 * kcl}


def _halite_energy_balance(m: Any) -> None:
    # Use the Engine's halite caloric case: ideal water plus the neutral NaCl
    # combination established by JANAF halite and its Clarke–Glew dissolution law.
    source = engine_source_root() / "engine/data/reference/mea-zero-inventory/ideal-calorics.json"
    record = json.loads(source.read_text())
    water = record["components"]["water"]
    pressure = record["reference_pressure_pa"]
    form = engine.IdealShomate(water["coefficients"], water["formation_enthalpy_j_per_mol"])
    low, high = water["range_k"]
    interval = engine.IdealInterval(low, high, True, True, engine.IdealCorrelation(form, pressure))
    model = engine.Mixture(
        engine.Parameters.from_packets(packet_root(), [(HELD, NACL)]),
        thermochemistry=engine.ThermochemistryRecord(pressure, [[interval], [], []]),
    )
    feed = {WATER: 1 / model.parameters.molar_masses[0], NA: 7.0, CL: 7.0}
    declaration = halite_declaration(version=1, calorics=True)
    m.halite = _outlet(model, feed, declaration, energy=True)
    m.halite.initialize()
    # The metastable inlet is all liquid; leave its halite reference in place
    # with zero solid amount so both streams use the same enthalpy basis.
    inlet = replace(
        m.halite.config.problem,
        solids=[replace(declaration["solids"][0], amount=eq.Pinned(0))],
    )
    state = eq.solve_equilibrium(model, inlet)
    if not state.success:
        raise RuntimeError(state.message)
    enthalpy = eq.derivative(model, state, "SystemEnthalpy", "temperature_k").value
    if enthalpy is None:
        raise ValueError("Native enthalpy unavailable for the homogeneous NaCl inlet")
    m.inlet_enthalpy = p.Param(initialize=enthalpy, units=p.units.J)
    m.heat = p.Var(initialize=0, units=p.units.J)
    m.energy_balance = p.Constraint(expr=m.heat == m.halite.outputs[H] - m.inlet_enthalpy)


@dataclass
class CrystallizerResult:
    model: Any
    termination: str
    audit: dict[str, dict[str, Any]]
    molalities: dict[str, float]

    def deviations(self, reference: dict[str, float]) -> dict[str, float]:
        return {k: self.molalities[k] / n - 1 for k, n in reference.items()}


def main() -> CrystallizerResult:
    """Solve the salt dose for 2 mol sylvite, the first-solid onset and the halite-only duty."""
    names = (WATER, NA, K, CL)
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [(HELD, names)]))
    water = 1 / model.parameters.molar_masses[0]
    declaration = mixed_salt_declaration()
    m = p.ConcreteModel()
    m.kcl = p.Var(initialize=4, domain=p.PositiveReals, units=p.units.mol)
    m.crystal = _outlet(model, _mixed_feed(water, m.kcl), declaration)
    m.crystal.initialize()
    m.crystal.outputs["solid_amount", "sylvite"].fix(2)

    # On the same 2:1 salt-dosing line, solve SI_sylvite = 0 on a liquid-only
    # state. SI_halite < 0 checks the other solid at the predicted onset.
    m.onset_kcl = p.Var(initialize=2, domain=p.PositiveReals, units=p.units.mol)
    m.onset = EpcsaftBlock(
        model=model,
        mode="property",
        state=STATE,
        composition=_mixed_feed(water, m.onset_kcl),
        basis="mol",
        counter_ion=CL,
        outputs={("saturation_index", s.name): None for s in declaration["solids"]},
        **declaration,
    )
    m.onset.initialize()
    m.onset.outputs["saturation_index", "sylvite"].fix(0)

    _halite_energy_balance(m)
    solution = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-12).solve(m)
    liquid = {j: p.value(m.crystal.outputs["phase_comp_amount", ("brine", j)]) for j in names}
    solvent_kg = liquid[WATER] * model.parameters.molar_masses[0]
    return CrystallizerResult(
        m,
        str(solution.solver.termination_condition),
        {b.name: b.audit() for b in (m.crystal, m.onset, m.halite)},
        {j: liquid[j] / solvent_kg for j in (NA, K)},
    )


if __name__ == "__main__":
    result = main()
    m = result.model
    print(f"{result.termination}, KCl dose {m.kcl():.5f} mol, NaCl dose {2 * m.kcl():.5f} mol per kg water")
    for s in ("halite", "sylvite"):
        print(f"{s}: {m.crystal.outputs['solid_amount', s]():.5f} mol")
    print(
        f"Sylvite onset at {m.onset_kcl():.5f} mol KCl and {2 * m.onset_kcl():.5f} mol NaCl per kg water; "
        f"halite ln(IAP/K) {m.onset.outputs['saturation_index', 'halite']():.6f}"
    )
    for ion, salt in ((NA, "NaCl"), (K, "KCl")):
        lovera = result.deviations(LOVERA)[ion]
        print(
            f"{salt} {result.molalities[ion]:.5f} mol/kg: Lovera {lovera:+.2%} "
            f"({'pass' if abs(lovera) <= 0.10 else 'miss'} at 10%), PHREEQC {result.deviations(PHREEQC)[ion]:+.2%}"
        )
    energy_residual = fsum((m.inlet_enthalpy(), m.heat(), -m.halite.outputs[H]()))
    print(
        f"Halite-only isothermal heat input {m.heat():.3f} J per kg water "
        f"(unvalidated: 298.15 K-only parameters, >4.5 mol/kg), "
        f"inlet + heat - outlet {energy_residual:.2g} J"
    )
    if result.termination != "optimal":
        raise SystemExit(1)
