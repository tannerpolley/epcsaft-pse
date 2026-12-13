"""S8d reference values on the main-a30fb90d Engine wheel."""

from itertools import product
from math import log

import epcsaft as engine
import pytest

from epcsaft_pse.examples import hybrid_brine as hybrid
from epcsaft_pse.examples._salt_inputs import packet_root

CASES = tuple(product(("exact", "first_order"), (0.3, 0.6)))


@pytest.fixture(scope="module")
def runs() -> dict[tuple[str, float], hybrid.HybridBrineResult]:
    return {(mode, start): hybrid.main(start, mode) for mode, start in CASES}


@pytest.fixture(params=CASES, ids=[f"{mode}-{start}" for mode, start in CASES])
def run(
    request: pytest.FixtureRequest, runs: dict[tuple[str, float], hybrid.HybridBrineResult]
) -> hybrid.HybridBrineResult:
    return runs[request.param]


def test_four_run_agreement(runs: dict[tuple[str, float], hybrid.HybridBrineResult]) -> None:
    for (mode, _), r in runs.items():
        assert r.hessian_approximation == ("exact" if mode == "exact" else "limited-memory")
    for name in ("recovery", "acid_mol_s", "osmotic_pressure_constant_volume_bar", "objective"):
        values = [getattr(r, name) for r in runs.values()]
        assert max(values) - min(values) <= 1e-8 * min(map(abs, values)), name


def test_optimum(run: hybrid.HybridBrineResult) -> None:
    assert run.termination == "optimal"
    assert run.recovery == pytest.approx(0.418673348227, rel=1e-8, abs=0)
    assert run.acid_mol_s == pytest.approx(0.000775710249904, rel=1e-8, abs=0)
    assert run.osmotic_pressure_constant_volume_bar == pytest.approx(82.5615865567, rel=1e-8, abs=0)
    assert run.objective == pytest.approx(-0.168270643844, rel=1e-8, abs=0)
    assert 1 - 1e-8 <= run.calcite_scaling_tendency <= 1
    assert run.pH == pytest.approx(6.86433354851, rel=1e-8, abs=0)


def test_mass_and_charge_closure(run: hybrid.HybridBrineResult) -> None:
    assert run.split_balances.keys() == {"H2O", "Na", "Cl", "Ca", "HCO3"}
    assert run.dosing_balances.keys() == {"H", "O", "C", "Na", "Cl", "Ca"}
    assert run.phase_charges.keys() == {"product", "concentrate", "dosed_aqueous"}
    for balances in (run.split_balances, run.dosing_balances, run.phase_charges):
        for name, balance in balances.items():
            assert abs(balance.residual_mol_s) <= 1e-10 * balance.scale_mol_s, name


def test_standalone_reaktoro(run: hybrid.HybridBrineResult) -> None:
    # Fresh property calculation from the analytical feed, recovery and dose.
    standalone = hybrid._chemistry_model(run.recovery, run.acid_mol_s)
    standalone.concentrate.fix()
    standalone.acid.fix()
    standalone.chemistry.initialize()
    outputs = standalone.chemistry.outputs
    assert run.calcite_scaling_tendency == pytest.approx(outputs[hybrid.CALCITE](), rel=1e-8, abs=0)
    assert run.pH == pytest.approx(outputs[hybrid.PH](), rel=1e-8, abs=0)


def test_constant_volume_pressure_bar_conversion_and_audit(run: hybrid.HybridBrineResult) -> None:
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/2", hybrid.NACL)]))
    amounts = (55.508 * (1 - run.recovery), 1.0, 1.0)
    x = [n / sum(amounts) for n in amounts]
    pure_water = [1.0, 0.0, 0.0]
    ref = model.reference(298.15, 1e5, solvent_fractions=pure_water)
    activity = ref.solvent_activity(x=x).solvent_activity
    assert activity is not None
    density = model.state(298.15, P=1e5, x=pure_water, phase="liquid").molar_density
    pressure_pa = -engine.GAS_CONSTANT_J_PER_MOL_K * 298.15 * density * log(activity)
    assert run.osmotic_pressure_constant_volume_bar * 1e5 == pytest.approx(pressure_pa, rel=1e-10, abs=0)
    assert run.audit["endpoint"]["status"] == run.audit["charge"]["status"] == "passed"
