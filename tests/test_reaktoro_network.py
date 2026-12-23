"""Independent standard-state, conservation and Engine admission checks for the bridge."""

import json
from math import fsum, log
from typing import Any

import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from equilibrium_cases import CL, NA, WATER, K, salts
from test_conserved_properties import flowsheet

from epcsaft_pse import check_saturation_branch
from epcsaft_pse._capabilities import supports_candidate_solids
from epcsaft_pse.examples._salt_inputs import mixed_salt_declaration
from epcsaft_pse.reaktoro import ReactionNetwork, ReaktoroBridgeError, compile_network

rkt = pytest.importorskip("reaktoro")
pytest.importorskip("reaktoro_pse")

PR = 101325.0
WINDOW = (273.15, 423.15)
SALT = {"H2O": WATER, "Na+": NA, "Cl-": CL}
SPECIES = {
    **SALT, "K+": K, "H+": "proton", "OH-": "hydroxide", "Ca+2": "calcium", "Mg+2": "magnesium",
    "CO3-2": "carbonate", "HCO3-": "bicarbonate", "CO2": "carbon-dioxide",
}
MINERALS = {"Calcite": "calcite", "Halite": "halite", "Sylvite": "sylvite"}
CONTROLS = ("O", "C", "Na", "K", "Cl", "Ca", "Mg")


@pytest.fixture(scope="module")
def db() -> Any:
    return rkt.PhreeqcDatabase("pitzer.dat")


@pytest.fixture(scope="module")
def network(db: Any) -> ReactionNetwork:
    ratios = {j: 1.0 for j in SPECIES.values() if j != WATER}
    return compile_network(
        db, species=SPECIES, minerals=MINERALS, inventories=CONTROLS,
        temperature_range=WINDOW, solute_molality_ratios=ratios,
    )


def _ln_k(law: Any, t: float) -> float:
    return law.a + law.b / t + law.c * log(t / law.reference_temperature) + law.d * t + law.e / t**2 + law.f * t**2


@pytest.mark.parametrize("t", [273.15, 298.15, 350.0, 423.15])
def test_laws_against_standard_gibbs(db: Any, network: ReactionNetwork, t: float) -> None:
    # The oracle uses the database's evaluated Gibbs energies, independent of parameter conversion.
    species = {j: db.species().getWithName(k) for k, j in (SPECIES | MINERALS).items()}
    laws = [(r.name, r.correlation, r.stoichiometry) for r in network.reactions]
    laws.extend((s.name, s.correlation, {**s.formula, s.name: -1}) for s in network.solids)
    for name, law, row in laws:
        delta_g = fsum(n * float(species[j].props(t, PR).G0) for j, n in row.items())
        target = -delta_g / (rkt.universalGasConstant * t)
        assert _ln_k(law, t) == pytest.approx(target, rel=1e-12, abs=0), name


def test_vant_hoff_and_constant_laws() -> None:
    # Compare a database reaction with a second species using Reaktoro's constant model.
    db = rkt.PhreeqcDatabase("pitzer.dat")
    source = db.species().getWithName("MgOH+")
    params = rkt.ReactionStandardThermoModelParamsConstLgK()
    params.Pr, params.lgKr = PR, -8.0
    reaction = source.reaction().withReactionStandardThermoModel(rkt.ReactionStandardThermoModelConstLgK(params))
    db.addSpecies(source.withName("MgOH-alt").withFormationReaction(reaction))
    species = {"H2O": WATER, "H+": "proton", "Mg+2": "magnesium", "Cl-": CL,
               "MgOH+": "hydroxo", "MgOH-alt": "alternative"}
    network = compile_network(
        db, species=species, inventories=["O", "Mg", "Cl"], temperature_range=WINDOW,
        solute_molality_ratios={"proton": 1.0, "magnesium": 1.0, CL: 2.0, "hydroxo": 1.0, "alternative": 1.0},
    )
    for t in WINDOW:
        for row in network.reactions:
            sp = db.species().getWithName(network.provenance["records"][row.name]["species"])
            target = -float(sp.props(t, PR).G0) / (rkt.universalGasConstant * t)
            assert _ln_k(row.correlation, t) == pytest.approx(target, rel=1e-12)


def test_sylvite_reference(network: ReactionNetwork) -> None:
    sylvite = next(s for s in network.solids if s.name == "sylvite")
    oracle = mixed_salt_declaration()["solids"][1]
    assert sylvite.formula == {K: 1, CL: 1}
    assert sylvite.molar_volume_m3_per_mol == pytest.approx(37.5e-6, rel=1e-12, abs=0)
    for key in "abcdef":
        assert getattr(sylvite.correlation, key) == pytest.approx(getattr(oracle.correlation, key), rel=1e-12, abs=0)


def test_independent_balanced_rows_and_neutral_feed(db: Any, network: ReactionNetwork) -> None:
    species = {j: db.species().getWithName(k) for k, j in (SPECIES | MINERALS).items()}
    assert {s.name for s in network.reactions} == {"hydroxide", "bicarbonate", "carbon-dioxide"}
    assert {s.name for s in network.solids} == set(MINERALS.values())
    rows = [r.stoichiometry for r in network.reactions] + [{**s.formula, s.name: -1} for s in network.solids]
    assert np.linalg.matrix_rank([[row.get(j, 0) for j in species] for row in rows]) == len(rows)
    for row in rows:
        assert set(row) <= species.keys()
        assert sum(n * species[j].charge() for j, n in row.items()) == 0
        for symbol in (*CONTROLS, "H"):
            assert sum(n * species[j].formula().coefficient(symbol) for j, n in row.items()) == 0
    assert network.engine_controls == CONTROLS
    for i, symbol in enumerate(CONTROLS):
        column = {j: values[i] for j, values in network.feed_matrix.items()}
        assert sum(n * species[j].charge() for j, n in column.items()) == 0
        for k, inventory in network.inventories.items():
            assert sum(n * inventory.get(j, 0) for j, n in column.items()) == (symbol == k)
    assert network.inventories["Cl"] == {CL: 1, "halite": 1, "sylvite": 1}


def test_provenance(db: Any, network: ReactionNetwork) -> None:
    records = network.provenance["records"]
    assert set(records) == {r.name for r in network.reactions} | {s.name for s in network.solids}
    for key, record in records.items():
        assert record["database"] == "PhreeqcDatabase" and record["database_file"] == "pitzer.dat"
        assert record["reaktoro"] == rkt.__version__ and record["reaktoro_pse"]
        assert record["Pr"] == PR and record["T_ref"] == 298.15 and record["temperature_range"] == WINDOW
        assert record["conversion"] == "polynomial"
        assert (SPECIES | MINERALS)[record["species"]] == key
        reaction = db.species().getWithName(record["species"]).reaction()
        assert record["formation_reactants"] == {s.name(): n for s, n in reaction.reactants()}
        assert record["params"] == json.loads(reaction.reactionThermoModel().params().dumpJson())


def test_invalid_declarations(db: Any) -> None:
    def build(**changes: Any) -> ReactionNetwork:
        options: dict[str, Any] = {
            "species": SALT, "minerals": {"Halite": "halite"}, "inventories": ["O", "Na"], "temperature_range": WINDOW
        }
        return compile_network(db, **(options | changes))

    for primary in (["Na+", "Cl-"], ["Na+", "Na+", "H2O"], ["Na+", "K+", "H2O"]):
        with pytest.raises(ReaktoroBridgeError, match="primary"):
            build(primary=primary)
    for controls in (["Na"], ["Na", "Cl"], ["O", "H"]):
        with pytest.raises(ReaktoroBridgeError, match="independent"):
            build(inventories=controls)
    with pytest.raises(ReaktoroBridgeError, match="temperature_range"):
        build(temperature_range=None)
    with pytest.raises(ReaktoroBridgeError, match="solute_molality_ratios"):
        build(minerals={})
    with pytest.raises(ReaktoroBridgeError, match="cannot represent"):
        build(minerals={"Sylvite": "sylvite"})
    # Uncovered non-solvent solute must be refused at compile time.
    with pytest.raises(ReaktoroBridgeError, match="solute_molality_ratios.*missing"):
        compile_network(
            db, species={**SALT, "K+": K}, minerals={"Halite": "halite"},
            inventories=["O", "Na", "Cl"], temperature_range=WINDOW,
        )
    explicit = compile_network(
        db, species={**SALT, "K+": K}, minerals={"Halite": "halite"},
        inventories=["O", "Na", "Cl"], temperature_range=WINDOW,
        solute_molality_ratios={NA: 1.0, K: 1.0, CL: 2.0},
    )
    assert explicit.solute_molality_ratios == {NA: 1.0, K: 1.0, CL: 2.0}
    # Hydrate mineral default excludes solvent water from solute_molality_ratios.
    hydrate = compile_network(
        db, species={"H2O": WATER, "Mg+2": "magnesium-cation", "Cl-": CL},
        minerals={"Bischofite": "bischofite"}, inventories=["O", "Mg"], temperature_range=WINDOW,
    )
    assert WATER not in hydrate.solute_molality_ratios
    assert hydrate.solute_molality_ratios == {"magnesium-cation": 1.0, CL: 2.0}
    # Solvent or non-positive explicit ratios are refused.
    with pytest.raises(ReaktoroBridgeError, match="exclude solvent"):
        build(solute_molality_ratios={WATER: 1.0, NA: 1.0, CL: 1.0})
    with pytest.raises(ReaktoroBridgeError, match="finite and positive"):
        build(solute_molality_ratios={NA: 0.0, CL: 1.0})
    # Database mineral with V0 == 0 requires solid_molar_volumes override.
    mg_species = {"H2O": WATER, "Mg+2": "magnesium-cation", "Cl-": CL}
    with pytest.raises(ReaktoroBridgeError, match="MgCl2_4H2O.*solid_molar_volumes"):
        compile_network(
            db, species=mg_species, minerals={"MgCl2_4H2O": "mgcl2_4h2o"},
            inventories=["O", "Mg"], temperature_range=WINDOW,
        )
    overridden = compile_network(
        db, species=mg_species, minerals={"MgCl2_4H2O": "mgcl2_4h2o"},
        inventories=["O", "Mg"], temperature_range=WINDOW,
        solid_molar_volumes={"MgCl2_4H2O": 1.0e-4},
    )
    assert overridden.solids[0].molar_volume_m3_per_mol == pytest.approx(1.0e-4, rel=1e-12, abs=0)
    assert overridden.provenance["records"]["mgcl2_4h2o"]["molar_volume_source"] == "override"
    with pytest.raises(ReaktoroBridgeError, match="unselected minerals"):
        build(solid_molar_volumes={"Sylvite": 37.5e-6})
    with pytest.raises(ReaktoroBridgeError, match="non-positive"):
        build(solid_molar_volumes={"Halite": 0.0})


def test_supcrt_requires_primary_and_fixed_temperature() -> None:
    db = rkt.SupcrtDatabase("supcrtbl")
    species = {"H2O(aq)": WATER, "Na+": NA, "Cl-": CL}
    options: dict[str, Any] = {"species": species, "minerals": {"Halite": "halite"}, "inventories": ["O", "Na"]}
    with pytest.raises(ReaktoroBridgeError, match="primary"):
        compile_network(db, **options)
    options["primary"] = tuple(species)
    with pytest.raises(ReaktoroBridgeError, match="temperature"):
        compile_network(db, **options)
    t = 323.15
    network = compile_network(db, **options, temperature=t)
    na, cl, halite = (float(db.species().getWithName(j).props(t, PR).G0) for j in ("Na+", "Cl-", "Halite"))
    k = network.solids[0].equilibrium_constant
    assert k is not None and log(k) == pytest.approx((halite - na - cl) / (rkt.universalGasConstant * t), rel=1e-12)
    assert network.provenance["records"]["halite"]["database_file"] == "supcrtbl"
    with pytest.raises(ReaktoroBridgeError, match="323.15"):
        network.problem(T=298.15, P=PR, feed={WATER: 55, NA: 1, CL: 1})


def test_conserved_branches(db: Any) -> None:
    candidates = supports_candidate_solids()
    case = salts(candidates)
    species = {**SALT, "K+": K} if candidates else SALT
    minerals = {"Halite": "halite"}
    if candidates:
        minerals["Sylvite"] = "sylvite"
    network = compile_network(
        db, species=species, minerals=minerals,
        inventories=["O", "Na", "Cl"] if candidates else ["O", "Na"], temperature_range=WINDOW,
    )
    problem = network.problem(T=298.15, P=PR, feed=case.feed)
    config = network.parameter_block_config(model=case.model, problem=problem, candidate_solids=True)
    if not candidates:
        with pytest.raises(ValueError, match="requires Engine v10"):
            flowsheet(**config)
        config = network.parameter_block_config(model=case.model, problem=problem, candidate_solids=False)
    m = flowsheet(**config)
    m.fs.state = m.fs.params.build_state_block([0], has_phase_equilibrium=True, defined_state=True)
    state = m.fs.state[0]
    for na, k in ([(1, 1), (8, 1), (8, 4), (1, 8), (1, 1)] if candidates else [(10, 0)]):
        state.flow_mol_comp["Na"].fix(na)
        if candidates:
            state.flow_mol_comp["Cl"].fix(na + k)
        state.initialize_state()
        check_saturation_branch(m)
        audit = state.audit()
        assert audit["cold"]["status"] == "same"
        for key in network.engine_controls:
            inlet = p.value(state.flow_mol_comp[key])
            outlet = sum(p.value(state.flow_mol_phase_comp[phase, key]) for phase in ("Liq", "Sol"))
            assert abs(inlet - outlet) <= 1e-12 * inlet
        if candidates:
            for name, amount in (("halite", na), ("sylvite", k)):
                assert (audit["candidates"][name]["branch"] == "present") == (amount > 1)
        else:
            assert state.flow_mol_phase_comp_true["Sol", "halite"].value > 0
