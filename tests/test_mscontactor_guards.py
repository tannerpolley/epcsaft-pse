"""Finite third-liquid witnesses and packet-specific inlet qualification."""

from dataclasses import asdict, replace
from typing import Any

import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import Mixture, Parameters
from epcsaft import equilibrium as eq
from epcsaft.parameters import document_mapping
from equilibrium_cases import D1, T, reacting
from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from test_mscontactor import attach, contactor

from epcsaft_pse import (
    SaltDomain,
    adapt_mscontactor,
    check_salt_domain,
    check_third_phase,
)
from epcsaft_pse.examples.reactive_sx import AQ, ORG, StreamParameters

WATER, BUTANOL, NA, ACETATE, ACID, H, OH = D1


def split_case(water: float, butanol: float) -> Any:
    # Confine acid to the first liquid and water to the second. Only butanol transfers.
    document = document_mapping(reacting().model.parameters)
    model = Mixture(Parameters.from_mapping(document, components=[WATER, BUTANOL, ACID]))
    feeds = {AQ: {BUTANOL: butanol, ACID: 1 - butanol}, ORG: {WATER: water, BUTANOL: 1 - water}}
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    streams = {}
    phases = []
    for s, amounts in feeds.items():
        props = StreamParameters(phase=s.title(), components=tuple(amounts))
        m.fs.add_component(s + "_params", props)
        streams[s] = {"property_package": props, "has_energy_balance": False, "has_pressure_balance": False}
        phases.append(eq.Phase(s, kind="liquid", support=tuple(amounts), composition_guess=amounts))
    m.fs.unit = MSContactor(number_of_finite_elements=1, streams=streams)
    for s, amounts in feeds.items():
        inlet = getattr(m.fs.unit, s + "_inlet_state")[0]
        for j, n in amounts.items():
            inlet.flow[j].fix(n)
    feed = {WATER: water, BUTANOL: 1 - water + butanol, ACID: 1 - butanol}
    problem = eq.Problem(T=T, P=1e5, phases=phases, feed=eq.Amounts(feed))
    return adapt_mscontactor(
        m.fs.unit, model=model, problem=problem, identity_component=ACID, temperature=T, pressure=1e5,
    )


def test_third_phase() -> None:
    refusal = r"stage .*1\), organic stream organic: third-phase instability .*resolved_descent.*TPD/RT=-"
    with pytest.raises(ValueError, match=refusal):
        split_case(0.55, 0.5)
    adapter = split_case(0.55, 0.9)
    check_third_phase(adapter)
    stage = adapter.stages[0, 1]
    outlet = stage.equilibrium.config.conserved_outlets[ORG, WATER]
    outlet.set_value(2 * p.value(stage.equilibrium.outputs["phase_comp_amount", (ORG, BUTANOL)]))
    with pytest.raises(ValueError, match=refusal):
        check_third_phase(adapter)


def test_ferric_chloride_domain() -> None:
    domain = SaltDomain({"Fe": (2, 2.5), "Cl": (6, 7.5)}, (12, 15), (0, 0.5), "complex", "TBP")
    for fe in (2, 2.25, 2.5):
        assert check_salt_domain(
            {"Fe": fe, "Cl": 3 * fe}, domain=domain, charges={"Fe": 3, "Cl": -1}, organic_loading=0.5,
        ) == 6 * fe
    for invalid in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Fe"):
            check_salt_domain(
                {"Fe": invalid, "Cl": 6}, domain=domain, charges={"Fe": 3, "Cl": -1}, organic_loading=0.5,
            )


def test_inlet_domain() -> None:
    case, m = contactor(1)
    aq = m.fs.unit.aqueous_inlet_state[0]
    org = m.fs.unit.organic_inlet_state[0]
    # Redistribute water without changing the accepted stage inventory.
    water = p.value(aq.flow[NA]) / (13.5 * case.model.parameters.molar_masses[0])
    aq.flow[WATER].fix(water)
    org.flow[WATER].fix(case.feed[WATER] - water)
    ions = {NA: (12, 15), ACETATE: (12, 15), H: (0, 1), OH: (0, 1)}
    domain = SaltDomain(ions, (12, 15), (0, 5), WATER, BUTANOL)
    for bad, reason in [
        (replace(domain, ion_molalities=ions | {NA: (0, 13)}), NA),
        (replace(domain, ionic_strength=(12, 13)), "ionic strength"),
        (replace(domain, organic_loading=(0, 4)), "organic loading"),
    ]:
        with pytest.raises(ValueError, match=reason):
            attach(case, m, salt_domain=bad)
        assert not hasattr(m.fs.unit, "equilibrium_stages")
    org.flow[BUTANOL].fix(0)
    with pytest.raises(ValueError, match="organic carrier"):
        attach(case, m, salt_domain=domain)
    org.flow[BUTANOL].fix(case.feed[BUTANOL] - p.value(aq.flow[BUTANOL]))
    document: Any = document_mapping(case.model.parameters)
    record = document["materialization"][0]["domains"][0]
    record["salt_domain"] = asdict(replace(domain, ionic_strength=(12, 13)))
    packet = Mixture(Parameters.from_mapping(document, components=D1))
    with pytest.raises(ValueError, match="ionic strength"):
        attach(replace(case, model=packet), m)
    attach(case, m, salt_domain=domain)


def test_native_packet_inlet_domain() -> None:
    case, m = contactor(1)
    aq = m.fs.unit.aqueous_inlet_state[0]
    org = m.fs.unit.organic_inlet_state[0]
    water = p.value(aq.flow[NA]) / (13.5 * case.model.parameters.molar_masses[0])
    aq.flow[WATER].fix(water)
    org.flow[WATER].fix(case.feed[WATER] - water)
    document: Any = document_mapping(case.model.parameters)
    record = document["materialization"][0]["domains"][0]
    record.update(
        solvent=WATER, ionic_strength_solutes=[NA, ACETATE, H, OH],
        ionic_strength_unit="mole / kilogram", solute_molality_unit="mole / kilogram",
        ionic_strength_max=15, solute_molality_max={NA: 15},
    )

    def packet() -> Mixture:
        return Mixture(Parameters.from_mapping(document, components=D1))

    for limits, coordinate in [
        ({"solute_molality_max": {NA: 13}}, f"{NA} solute_molality"),
        ({"ionic_strength_max": 13}, "ionic_strength"),
    ]:
        saved = record.copy()
        record.update(limits)
        with pytest.raises(ValueError, match=rf"fs.unit, aqueous inlet .*{coordinate}=13.5 above packet bound 13 "):
            attach(replace(case, model=packet()), m)
        assert not hasattr(m.fs.unit, "equilibrium_stages")
        record.update(saved)
    record.update(organic_loading=(0, 4), solute=WATER, carrier=BUTANOL)
    with pytest.raises(ValueError, match="organic loading"):
        attach(replace(case, model=packet()), m)
    assert not hasattr(m.fs.unit, "equilibrium_stages")
    del record["organic_loading"]
    qualified = packet()
    with pytest.raises(ValueError, match="positive total aqueous flow"):
        check_salt_domain({WATER: 0}, model=qualified, T=T, P=1e5)
    # Zero solvent with positive ions must be refused before stage construction.
    saved_water = p.value(aq.flow[WATER])
    aq.flow[WATER].fix(0)
    with pytest.raises(ValueError, match="positive finite solvent flow"):
        attach(replace(case, model=qualified), m)
    assert not hasattr(m.fs.unit, "equilibrium_stages")
    aq.flow[WATER].fix(saved_water)
    attach(replace(case, model=qualified), m)


def test_flow_only_states_and_neutral_packet_domain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Flow-only state blocks without T/P work with native and explicit salt domains."""
    from idaes.core.util.exceptions import PropertyNotSupportedError  # type: ignore[import-untyped]
    from test_mscontactor import prommis_extraction

    from epcsaft_pse._contactor.guards import packet_domains
    from epcsaft_pse.examples.reactive_sx import StreamStateData

    build = StreamStateData.build

    def build_flow_only(state: StreamStateData) -> None:
        build(state)
        state.del_component("temperature")
        state.del_component("pressure")

    monkeypatch.setattr(StreamStateData, "build", build_flow_only)
    monkeypatch.setattr(StreamStateData, "define_state_vars", lambda self: {"flow": self.flow})

    case, m = prommis_extraction()
    unit = m.fs.extraction.mscontactor
    aq = unit.aqueous_inlet_state[0]
    with pytest.raises(PropertyNotSupportedError):
        _ = aq.temperature
    document: Any = document_mapping(case.model.parameters)
    record = document["materialization"][0]["domains"][0]
    record.update(
        solvent=WATER, ionic_strength_solutes=[NA, ACETATE, H, OH],
        ionic_strength_unit="mole / kilogram", solute_molality_unit="mole / kilogram",
        ionic_strength_max=15, solute_molality_max={NA: 15},
    )
    # Neutral sub-mixture built from the same document has no bounded ions in component_ids.
    neutral = Mixture(Parameters.from_mapping(document, components=[WATER, BUTANOL, ACID]))
    assert packet_domains(neutral) == (False, [])

    qualified = Mixture(Parameters.from_mapping(document, components=D1))
    record["ionic_strength_max"] = 0.01
    tight = Mixture(Parameters.from_mapping(document, components=D1))
    with pytest.raises(ValueError, match="ionic_strength"):
        adapt_mscontactor(m.fs.extraction, model=tight, problem=case.problem, pressure=1e5, **case.options)
    assert not hasattr(unit, "equilibrium_stages")
    ions = {NA: (0, 15), ACETATE: (0, 15), H: (0, 1), OH: (0, 1)}
    domain = SaltDomain(ions, (0, 15), (0, 5), ACID, BUTANOL)
    adapt_mscontactor(
        m.fs.extraction, model=qualified, problem=case.problem, pressure=1e5, salt_domain=domain, **case.options,
    )
