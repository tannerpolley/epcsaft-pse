"""S8b. Declared solids, first-solid saturation and an isothermal halite enthalpy balance."""

from dataclasses import replace
from math import fsum, log
from typing import Any

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq

from epcsaft_pse.examples import crystallizer as crystal
from epcsaft_pse.examples._salt_inputs import CL, NA, WATER, K


@pytest.fixture(scope="module")
def run() -> crystal.CrystallizerResult:
    return crystal.main()


def test_invariant_and_source_screens(run: crystal.CrystallizerResult) -> None:
    m = run.model
    assert run.termination == "optimal"
    assert m.kcl() == pytest.approx(3.85585973044, rel=1e-10)
    assert run.molalities == pytest.approx({NA: 5.62642827231, K: 1.85585973044}, rel=1e-10)
    assert m.crystal.outputs["solid_amount", "halite"]() == pytest.approx(2.08529118857, rel=1e-10)
    assert m.crystal.outputs["solid_amount", "sylvite"]() == pytest.approx(2, rel=1e-10)
    # Preserve the two physical misses at the original 10% screen.
    assert run.deviations(crystal.LOVERA) == pytest.approx({NA: 0.10214, K: -0.14986}, abs=5e-6)
    assert run.deviations(crystal.PHREEQC) == pytest.approx({NA: 0.10182, K: -0.11211}, abs=5e-6)


@pytest.mark.parametrize("name", ["crystal", "halite"])
def test_species_phase_charges_and_native_replay(run: crystal.CrystallizerResult, name: str) -> None:
    b = getattr(run.model, name)
    model = b.config.model
    water = 1 / model.parameters.molar_masses[0]
    if name == "crystal":
        kcl = run.model.kcl()
        feed = {WATER: water, NA: 2 * kcl, K: kcl, CL: 3 * kcl}
    else:
        feed = {WATER: water, NA: 7.0, CL: 7.0}
    problem = replace(b.config.problem, feed=eq.Amounts(feed))
    state = eq.solve_equilibrium(model, problem)
    assert state.success, state.message
    native: dict[Any, float] = {
        ("phase_comp_amount", ("brine", j)): x * state.amounts[0]
        for j, x in zip(model.component_ids, state.phase_mole_fractions(0), strict=True)
    }
    liquid = {j: b.outputs["phase_comp_amount", ("brine", j)]() for j in feed}
    phases = [liquid]
    for s, amount in zip(problem.solids, state.solid_amounts, strict=True):
        native["solid_amount", s.name] = amount
        phases.append({j: nu * b.outputs["solid_amount", s.name]() for j, nu in s.formula.items()})
    if name == "halite":
        h = eq.derivative(model, state, "SystemEnthalpy", "temperature_k").value
        assert h is not None
        native[crystal.H] = h
    assert {key: v() for key, v in b.outputs.items()} == pytest.approx(native, rel=1e-10, abs=0)
    for j, inlet in feed.items():
        residual = fsum([inlet, *(-phase.get(j, 0) for phase in phases)])
        assert abs(residual) <= 1e-10 * inlet, j
    for phase in phases:
        charges = [
            z * phase.get(j, 0)
            for j, z in zip(model.component_ids, model.parameters.charge_numbers, strict=True)
        ]
        assert abs(fsum(charges)) <= 1e-10 * sum(map(abs, charges)), phase
    audit = run.audit[name]
    assert audit["charge"]["status"] == "passed" and audit["cold"]["status"] == "same"
    stability = audit["stability"]
    if stability["status"] != "none found (not a certificate)":
        assert stability["status"] == "refused"
        assert stability["message"] in {
            "stability trials are not admitted with solids",
            "stability testing requires a nonideal fluid declaration without solids",
        }


def test_flowsheet_owned_onset(run: crystal.CrystallizerResult) -> None:
    m = run.model
    dose = m.onset_kcl()
    assert dose == pytest.approx(2.275615065, rel=1e-10)
    assert dose < m.kcl()
    b = m.onset
    model = b.config.model
    feed = {
        WATER: 1 / model.parameters.molar_masses[0],
        NA: 2 * dose,
        K: dose,
        CL: 3 * dose,
    }
    supplied = {j: p.value(n) for j, n in b.config.composition.items()}
    assert supplied == pytest.approx(feed, rel=1e-10, abs=0)
    charged = [
        z * supplied[j] for j, z in zip(model.component_ids, model.parameters.charge_numbers, strict=True)
    ]
    assert abs(fsum(charged)) <= 1e-10 * sum(map(abs, charged))
    all_liquid = replace(
        m.crystal.config.problem,
        feed=eq.Amounts(feed),
        solids=[replace(s, amount=eq.Pinned(0)) for s in m.crystal.config.problem.solids],
    )
    state = eq.solve_equilibrium(model, all_liquid)
    assert state.success, state.message
    for solid, decades in zip(all_liquid.solids, state.solid_affinity_decades, strict=True):
        assert b.outputs["saturation_index", solid.name]() == pytest.approx(
            log(10) * decades, abs=1e-10, rel=0
        )
    assert b.outputs["saturation_index", "halite"]() == pytest.approx(-0.43439073325, abs=1e-10)
    assert abs(b.outputs["saturation_index", "sylvite"]()) <= 1e-10
    assert run.audit["onset"]["charge"]["status"] == run.audit["onset"]["endpoint"]["status"] == "passed"


def test_halite_only_energy_balance(run: crystal.CrystallizerResult) -> None:
    m = run.model
    # Signed heat into the isothermal 7 mol NaCl + 1 kg water batch.
    assert m.halite.outputs["solid_amount", "halite"]() == pytest.approx(0.387342603607, rel=1e-10)
    assert m.heat() == pytest.approx(-1981.197530, abs=1e-5)
    residual = fsum((m.inlet_enthalpy(), m.heat(), -m.halite.outputs[crystal.H]()))
    assert abs(residual) <= 1e-10 * abs(m.heat())
