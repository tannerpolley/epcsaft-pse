"""Phase-qualified stream names must leave the reactive E4 split unchanged."""

from dataclasses import replace
from math import fsum
from typing import Any

import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from epcsaft import equilibrium as eq
from equilibrium_cases import D1, Case, T, reacting
from idaes.core import FlowDirection, FlowsheetBlock, MaterialFlowBasis  # type: ignore[import-untyped]
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from idaes.models.unit_models.mscontactor import _get_state_blocks  # type: ignore[import-untyped]
from prommis.solvent_extraction.solvent_extraction import SolventExtraction  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP  # type: ignore[import-untyped]
from test_mscontactor_flows import (
    FluidStreamParameters,
    _assert_square_full_rank,
    _solve_coupled,
)

from epcsaft_pse import adapt_mscontactor, mscontactor_reactions
from epcsaft_pse.examples.reactive_sx import AQ, AQUEOUS_INLET_SHARE, ORG

PHASES = {AQ: "Aq", ORG: "Org"}
PARTIAL = (D1[0], D1[4], D1[5])
MOLAR, MASS = MaterialFlowBasis.molar, MaterialFlowBasis.mass


def _names(aliases: tuple[str, ...]) -> dict[str, dict[str, str]]:
    return {
        AQ: {j + "_aq" if aliases == D1 else j: j for j in D1},
        ORG: {j + "_org" if j in aliases else j: j for j in D1},
    }


def _build(
    case: Case, aliases: tuple[str, ...], basis: Any = MOLAR, count: int = 1, prommis: bool = False,
    *, stream_masses: dict[str, float] | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    names = _names(aliases)
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    streams = {}
    for s, phase in PHASES.items():
        mw_data = {j: stream_masses[j] for j in names[s] if stream_masses and j in stream_masses} or None
        props = FluidStreamParameters(
            phase=phase, components=list(names[s]), flow_basis=basis,
            mw_data=mw_data,
        )
        m.fs.add_component(s + "_params", props)
        streams[s] = {
            "property_package": props,
            "has_energy_balance": False,
            "has_pressure_balance": s == AQ,
            "flow_direction": FlowDirection.forward if s == AQ else FlowDirection.backward,
        }
    package = None
    if aliases == D1:
        package = mscontactor_reactions(
            case.problem, model=case.model, phases=PHASES, species=names, flow_basis=basis,
        )
    if prommis:
        m.fs.unit = SolventExtraction(
            number_of_finite_elements=count,
            aqueous_stream={"property_package": m.fs.aqueous_params},
            organic_stream={"property_package": m.fs.organic_params},
            heterogeneous_reaction_package=package,
        )
        unit = m.fs.unit.mscontactor
    else:
        m.fs.unit = unit = MSContactor(
            number_of_finite_elements=count, streams=streams, heterogeneous_reactions=package,
        )
    mw = dict(zip(D1, case.model.parameters.molar_masses, strict=True))
    for s in PHASES:
        inlet = getattr(unit, s + "_inlet_state")[0]
        inlet.temperature.fix(T)
        inlet.pressure.fix(1e5)
        for j, c in names[s].items():
            share = AQUEOUS_INLET_SHARE[c]
            rate = case.feed[c] * (share if s == AQ else 1 - share)
            inlet.flow[j].fix(rate * mw[c] if basis == MASS else rate)
            for state in getattr(unit, s).values():
                state.flow[j].set_value(inlet.flow[j].value)
    organic = {c: j for j, c in names[ORG].items()}
    options = {
        "model": case.model, "problem": case.problem, "temperature": T,
        "pressure": 1e5 if prommis else None, "species": names if aliases else None,
        "counter_ion": organic[D1[3]], "identity_component": organic[D1[0]], "minimum_gap": 0.1,
    }
    return m, unit, options


def _balances(case: Case, unit: Any, e: int, names: dict[str, dict[str, str]]) -> np.ndarray:
    """Project chemical mass turnover onto molar extents independently of the adapter."""
    mw = dict(zip(D1, case.model.parameters.molar_masses, strict=True))
    mass = unit.flow_basis == MASS
    flows = []
    for s in PHASES:
        inlet, outlet, _ = _get_state_blocks(unit, 0, e, s)
        flows.append([[state.flow[j].value / (mw[c] if mass else 1) for j, c in names[s].items()]
                      for state in (inlet, outlet)])
    rates = np.array(flows)
    terms = [*rates[:, 1], *-rates[:, 0]]
    scale = abs(rates).sum(axis=(0, 1))
    z = np.array(case.model.parameters.charge_numbers)
    charge = abs(fsum(v for term in terms for v in z * term)) / (abs(z) @ scale)
    for reaction in case.problem.reactions:
        nu = reaction.stoichiometry
        extent = unit.heterogeneous_reaction_extent[0, e, reaction.name].value
        if mass:
            extent /= 0.5 * fsum(abs(v) * mw[c] for c, v in nu.items())
        terms.append(-np.array([nu.get(c, 0) for c in D1]) * extent)
    # Include both chemical generation rates in species throughput. E4 H+ is
    # the small difference of two opposing rates over 10,000 times larger.
    change = np.array([fsum(row) for row in zip(*terms, strict=True)])
    throughput = np.abs(terms).sum(axis=0)
    print("balance", max(abs(change) / throughput), charge, max(abs(change)), max(abs(change) / scale))
    if len(unit.elements) == 1:
        feed = eq.Amounts(dict(zip(D1, rates[:, 0].sum(axis=0), strict=True)))
        direct = eq.solve_equilibrium(case.model, replace(case.problem, feed=feed))
        assert direct.success, direct.message
        expected = np.array([n * np.array(direct.phase_mole_fractions(i)) for i, n in enumerate(direct.amounts)])
        out = rates[:, 1]
        print("engine", np.max(abs(out - expected)), np.max(abs(out / expected - 1)))
        np.testing.assert_allclose(out, expected, rtol=1e-9, atol=0)
        assert np.max(abs(out - expected)) <= 1e-12 * rates[:, 0].sum()
    assert np.all(abs(change) <= 1e-12 * scale.sum())
    assert np.all(abs(change) <= 1e-12 * throughput), (change, throughput)
    assert charge <= 1e-12
    return rates[:, 1]


@pytest.mark.parametrize("basis", [MOLAR, MASS])
@pytest.mark.parametrize("count", [1, 2, 3])
def test_e4_aliases(count: int, basis: Any) -> None:
    case = reacting()
    runs = [((), False), (PARTIAL, False), (D1, False)]
    if count == 1:
        runs.append((D1, True))
    for aliases, prommis in runs:
        m, unit, options = _build(case, aliases, basis, count, prommis)
        adapter = adapt_mscontactor(m.fs.unit, **options)
        names = _names(aliases)
        pairs = tuple((s, names[s][j]) for s, j in adapter.imposed)
        assert len(unit.stream_component_interactions) == len(D1) - len(aliases)
        package = unit.config.heterogeneous_reactions
        assert tuple(package.transfers) == tuple(f"transfer:{c}" for c in aliases)
        for r, (a, j, b, k) in package.transfers.items():
            assert (a, b) == ("Aq", "Org")
            assert package.reaction_stoichiometry[r, a, j] == 1
            assert package.reaction_stoichiometry[r, b, k] == -1
        _solve_coupled(m)
        _assert_square_full_rank(m)
        adapter.require_light_organic()
        outlets, settling = [], []
        for index, audit in adapter.audit().items():
            assert audit["cold"]["status"] == "same" and audit["charge"]["status"] == "passed"
            assert len(audit["conserved_outlets"]) == 5
            assert all(check["status"] == "same" for check in audit["conserved_outlets"].values())
            stage = adapter.stages[index]
            out = _balances(case, unit, index[1], names)
            outlets.append(out)
            settling.append([p.value(v) for v in (
                stage.settled_oa, stage.Q_a, stage.Q_o, *stage.mass_density.values(), *stage.molar_density.values(),
            )])
        if not aliases:
            reference = adapter
            ref_out, ref_settling = np.array(outlets), np.array(settling)
        else:
            assert pairs == reference.imposed
            np.testing.assert_array_equal(adapter.stoichiometric_submatrix, reference.stoichiometric_submatrix)
            print("parity", np.max(abs(outlets / ref_out - 1)), np.max(abs(settling / ref_settling - 1)))
            np.testing.assert_allclose(outlets, ref_out, rtol=1e-9, atol=0)
            np.testing.assert_allclose(settling, ref_settling, rtol=1e-9, atol=0)


def test_alias_jacobian() -> None:
    case = reacting()
    # Move along the two E4 reactions to give all feed coordinates a
    # positive center without changing the conserved feed inventories.
    for r, extent in zip(case.problem.reactions, (-0.001, 0.002), strict=True):
        for j, coeff in r.stoichiometry.items():
            case.feed[j] += coeff * extent
    case.problem = replace(case.problem, feed=eq.Amounts(case.feed))
    mw = np.array(case.model.parameters.molar_masses)
    for basis in (MOLAR, MASS):
        m, unit, options = _build(case, D1, basis)
        # Use identical projected molar inputs for the cross-basis Jacobian comparison.
        for i, c in enumerate(D1):
            for s in PHASES:
                j = c + ("_aq" if s == AQ else "_org")
                mass = case.feed[c] * mw[i] / 2
                getattr(unit, s + "_inlet_state")[0].flow[j].fix(mass if basis == MASS else mass * (1 / mw[i]))
        adapter = adapt_mscontactor(unit, **options)
        block = adapter.stages[0, 1].equilibrium
        inlets = [getattr(unit, s + "_inlet_state")[0].flow[j] for s, js in _names(D1).items() for j in js]
        for var in inlets:
            var.unfix()
        outlets = list(block.outputs.values())
        # Isolate the callback from subtraction of the linear outlet term as in test_equilibrium.
        for var in outlets:
            var.set_value(0)
        m.obj = p.Objective(expr=0)
        nlp = PyomoNLP(m)
        rows = nlp.get_constraint_indices(list(block.output_constraints.values()))
        cols = nlp.get_primal_indices(inlets + outlets)
        center = nlp.get_primals().copy()
        jac = nlp.evaluate_jacobian().toarray()[rows]
        aq, org = np.split(jac[:, cols[:len(inlets)]], 2, axis=1)
        np.testing.assert_array_equal(aq, org)
        if basis == MOLAR:
            molar = aq
        else:
            output_mw = np.array([mw[D1.index(key[1][1])] for key in block.output_constraints])
            np.testing.assert_allclose(aq / output_mw[:, None], molar / mw, rtol=1e-12, atol=0)
        maximum = fraction = 0.0
        for i, col in enumerate(cols):
            h = 1e-4
            if i < len(inlets):
                h *= case.feed[D1[i % len(D1)]] * (mw[i % len(D1)] if basis == MASS else 1)
            step = np.eye(len(center))[col] * h
            nlp.set_primals(center + step)
            plus = nlp.evaluate_constraints()[rows]
            nlp.set_primals(center - step)
            minus = nlp.evaluate_constraints()[rows]
            error = abs((plus - minus) / (2 * h) - jac[:, col])
            limit = 1e-6 * abs(jac[:, col]) + 10 * np.finfo(float).eps * (abs(plus) + abs(minus)) / (2 * h)
            assert np.all(error <= limit), (i, error, limit)
            maximum = max(maximum, float(max(error)))
            fraction = max(fraction, float(max(np.divide(error, limit, out=np.zeros_like(error), where=limit > 0))))
        print("jacobian", basis, maximum, fraction)


def test_alias_reaction_key_and_inversion() -> None:
    case = reacting()
    m, _, options = _build(case, PARTIAL)
    options["engine_phases"] = {AQ: "dense", ORG: "light"}
    assert not isinstance(case.problem.phases, eq.Discover)
    options["problem"] = replace(case.problem, phases=[
        replace(phase, name=options["engine_phases"][phase.name]) for phase in case.problem.phases
    ])
    h = D1[5] + "_org"
    bad_keys: list[tuple[dict[str | int, str | tuple[str, str]], str]] = [
        ({"transfer:water": D1[0]}, "Unknown reaction keys"),
        ({"HAc": h, "H2O": D1[5]}, "Conflicting reaction keys"),
    ]
    for keys, error in bad_keys:
        with pytest.raises(ValueError, match=error):
            adapt_mscontactor(m.fs.unit, reaction_keys=keys, **options)
    # Assign the organic H+ port to acid dissociation. The transfer must move
    # to aqueous H+. Reverse the designated settler outlets to exercise the guard.
    adapter = adapt_mscontactor(
        m.fs.unit, aqueous=ORG, organic=AQ, reaction_keys={"HAc": (ORG, h)}, **options,
    )
    assert adapter.imposed[5] == (AQ, D1[5]) and adapter.imposed[7] == (ORG, h)
    _solve_coupled(m)
    assert adapter.audit()[0, 1]["settling"]["status"] == "inverted"
    with pytest.raises(ValueError, match="Density inversion"):
        adapter.require_light_organic()


def test_species_refusals() -> None:
    case = reacting()
    names = _names(PARTIAL)
    water = D1[0]
    collision = _names(D1)
    collision[AQ][water] = collision[AQ].pop(D1[1] + "_aq")
    bad_species: list[tuple[Any, str]] = [
        ({**names, AQ: names[AQ] | {"duplicate": water}}, "one-to-one"),
        ({**names, AQ: water}, "mix flat and nested"),
        (names[AQ] | names[ORG], "one-to-one"),
        (collision, "Stage key collision"),
        ({**names, ORG: {**names[ORG], D1[1]: water, "water_org": D1[1]}}, "Common component"),
        ({**names, ORG: {k: v for k, v in names[ORG].items() if v != water}}, "declared support"),
    ]
    for species, error in bad_species:
        with pytest.raises(ValueError, match=error):
            mscontactor_reactions(case.problem, model=case.model, species=species)
    assert not isinstance(case.problem.phases, eq.Discover)
    aq, org = case.problem.phases
    restricted = eq.Phase(org.name, kind=org.kind, support=D1[1:])
    with pytest.raises(ValueError, match="declared support"):
        mscontactor_reactions(replace(case.problem, phases=[aq, restricted]), model=case.model, species=names)
    reaction = eq.Reaction({water: -1, D1[5]: 1, D1[6]: 1}, name="transfer:water", equilibrium_constant=1)
    with pytest.raises(ValueError, match="collides"):
        mscontactor_reactions(replace(case.problem, reactions=[reaction]), species=names)
    with pytest.raises(ValueError, match="molar masses for aliases"):
        mscontactor_reactions(case.problem, species=names, molar_masses={water: 0.018, "water_org": 0.019})
    m, _, options = _build(case, PARTIAL, stream_masses={"water_org": 0.019})
    with pytest.raises(ValueError, match="molar masses for aliases"):
        adapt_mscontactor(m.fs.unit, **options)
    m, unit, options = _build(case, D1)
    unit.config.heterogeneous_reactions.transfers.pop("transfer:water")
    with pytest.raises(ValueError, match="heterogeneous reaction package"):
        adapt_mscontactor(m.fs.unit, **options)


def test_equal_rounded_alias_molar_masses_accepted() -> None:
    case = reacting()
    water = D1[0]
    m_ref, _, opts_ref = _build(case, (), stream_masses={water: 0.018})
    ref = adapt_mscontactor(m_ref.fs.unit, **opts_ref)
    _solve_coupled(m_ref)
    ref_densities = [p.value(v) for v in ref.stages[0, 1].mass_density.values()]
    for stream_mw, supplied_mw in (
        ({water: 0.018, "water_org": 0.018}, None),
        (None, {water: 0.018, "water_org": 0.018}),
    ):
        m, _, opts = _build(case, PARTIAL, stream_masses=stream_mw)
        adapter = adapt_mscontactor(m.fs.unit, molar_masses=supplied_mw, **opts)
        _solve_coupled(m)
        densities = [p.value(v) for v in adapter.stages[0, 1].mass_density.values()]
        np.testing.assert_allclose(densities, ref_densities, rtol=1e-9, atol=0)


def test_aliased_stages_require_isothermal_fluids() -> None:
    case = reacting()
    m, _, options = _build(case, PARTIAL)
    ref_state = case.problem.reactions[0].reference
    assert ref_state is not None
    solid = eq.Solid(
        "salt", formula={D1[2]: 1, D1[3]: 1}, reference=ref_state,
        molar_volume_m3_per_mol=1e-5, equilibrium_constant=1,
    )
    for extra in (
        {"energy": True}, {"volume": 1}, {"candidate_solids": True},
        {"problem": replace(case.problem, solids=[solid])},
    ):
        with pytest.raises(ValueError, match="steady-state isothermal fluid-fluid"):
            adapt_mscontactor(m.fs.unit, **(options | extra))
