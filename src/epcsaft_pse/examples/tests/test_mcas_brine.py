"""S8a. Four-molal MCAS concentrate and Hamer–Wu Table 16."""

from math import fsum, log

import epcsaft as engine
import pytest

from epcsaft_pse.examples import mcas_brine as brine


@pytest.fixture(scope="module")
def run() -> brine.BrineResult:
    return brine.main()


def test_concentrate_and_constant_volume_pressure_pa(run: brine.BrineResult) -> None:
    assert run.termination == "optimal"
    fs = run.model.fs
    state = fs.stream["brine"]
    mixture = fs.brine.config.model
    n = [state.flow_mol_phase_comp["Liq", j]() for j in brine.SPECIES]
    x = [v / sum(n) for v in n]
    assert n[1] / (n[0] * mixture.parameters.molar_masses[0]) == pytest.approx(4, rel=1e-10)
    t, p = state.temperature(), state.pressure()
    assert (t, p) == (298.15, 1e5)
    pure = (1, 0, 0)
    activity = mixture.reference(t, p, solvent_fractions=pure).solvent_activity(x=x).solvent_activity
    water_density = mixture.state(t, P=p, x=pure, phase="liquid").molar_density
    replay = {
        "density": mixture.state(t, P=p, x=x, phase="liquid").molar_density,
        "water_activity": activity,
        "osmotic_pressure_constant_volume": -engine.GAS_CONSTANT_J_PER_MOL_K * t * water_density * log(activity),
    }
    observed = {key: v() for (key, _), v in fs.brine.outputs.items()}
    assert observed == pytest.approx(replay, rel=1e-10, abs=0)
    assert observed == pytest.approx(
        {
            "density": 57712.195439,
            "water_activity": 0.84523137713,
            "osmotic_pressure_constant_volume": 23067939.4748,
        },
        rel=1e-10,
        abs=0,
    )
    assert run.audit["charge"]["status"] == run.audit["endpoint"]["status"] == "passed"


def test_each_species_and_outlet_charge(run: brine.BrineResult) -> None:
    fs = run.model.fs
    feed, brine_out = fs.stream["feed"], fs.stream["brine"]
    for j in brine.SPECIES:
        inlet = feed.flow_mol_phase_comp["Liq", j]()
        residual = fsum((inlet, -brine_out.flow_mol_phase_comp["Liq", j](), -fs.withdrawn[j]()))
        assert abs(residual) <= 1e-10 * inlet, j
    na, cl = (brine_out.flow_mol_phase_comp["Liq", j]() for j in ("Na_+", "Cl_-"))
    assert abs(na - cl) <= 1e-10 * (na + cl)
    na, cl = (fs.withdrawn[j]() for j in ("Na_+", "Cl_-"))
    assert abs(na - cl) <= 1e-10 * (na + cl)


def test_hamer_wu_molality_scale(run: brine.BrineResult) -> None:
    low = [r for r in run.activity_rows if r.molality <= 2]
    assert len({r.molality for r in low}) == len(low) == 21
    assert (low[0].molality, low[-1].molality) == (0.001, 2)
    assert run.aard_through_2 == pytest.approx(0.0258117451673, rel=1e-9)
    assert run.aard_through_2 <= 0.10
    # The high-concentration comparison requires all eight signed deviations; no accuracy screen.
    assert [r.molality for r in run.activity_rows if r.molality > 2] == [
        2.5,
        3,
        3.5,
        4,
        4.5,
        5,
        5.5,
        6,
    ]
