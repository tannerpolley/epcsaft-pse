"""Fresh-process checks of the optional WaterTAP and PrOMMiS extras (Design v3, epcsaft-pse#5 §4).

base:    WaterTAP and PrOMMiS are not installed; epcsaft_pse imports and each adapter names its extra.
prommis: an `.[prommis]`-only environment imports epcsaft_pse.prommis and builds and adapts the IX unit.
"""

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def base() -> None:
    for name in ("watertap", "prommis"):
        assert importlib.util.find_spec(name) is None, f"{name} is installed"
    import epcsaft_pse

    for adapter, extra, options in (
        (epcsaft_pse.adapt_nanofiltration_dspmde, "watertap", {}),
        (epcsaft_pse.adapt_ion_exchange, "prommis", {"outputs": {}}),
    ):
        try:
            adapter(None, model=None, species={}, counter_ion="Cl_-", **options)
        except ModuleNotFoundError as error:
            assert f"epcsaft-pse[{extra}]" in str(error), error
            print(f"{adapter.__name__}: {error}")
        else:
            raise AssertionError(f"{adapter.__name__} did not refuse")


def prommis() -> None:
    import epcsaft as engine
    import prommis.ion_exchange as ix_package
    import pyomo.environ as p
    from idaes.core import FlowsheetBlock
    from prommis.ion_exchange.ion_exchange_multicomponent import IonExchangeMultiComp
    from watertap.property_models.multicomp_aq_sol_prop_pack import MCASParameterBlock

    from epcsaft_pse.examples._salt_inputs import packet_root
    from epcsaft_pse.prommis import adapt_ion_exchange

    if "EPCSAFT_SOURCE_DIR" not in os.environ and "EPCSAFT_PACKETS_DIR" not in os.environ:
        fetched = ROOT / "build" / "engine-wheels" / f"v{engine.__version__}"
        if not engine.installed_packet_root().is_dir() and (fetched / "data" / "packets").is_dir():
            os.environ["EPCSAFT_SOURCE_DIR"] = str(fetched)

    ids = ("water", "lithium-cation", "sodium-cation", "chloride-anion")
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", ids)]))
    mw = {"H2O": model.parameters.molar_masses[0], "Li_+": 0.006941, "Na_+": 0.02298977, "Cl_-": 0.035453}
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = MCASParameterBlock(
        solute_list=["Li_+", "Na_+", "Cl_-"],
        molar_volume_data={("Liq", j): 2e-5 for j in ("Li_+", "Na_+", "Cl_-")},
        mw_data=mw,
        charge={"Li_+": 1, "Na_+": 1, "Cl_-": -1},
        diffus_calculation="HaydukLaudie",
    )
    m.fs.unit = unit = IonExchangeMultiComp(
        property_package=m.fs.properties,
        target_component="Li_+",
        reactive_ions=["Li_+", "Na_+"],
        resin_data_path=str(Path(ix_package.__file__).parent / "data" / "resin_data.json"),
        resin="S950",
    )
    assert set(unit.inert_set) == {"H2O", "Cl_-"}
    inlet = unit.process_flow.properties_in[0]
    for j, flow in {"H2O": 1 / mw["H2O"], "Li_+": 0.05, "Na_+": 0.3, "Cl_-": 0.35}.items():
        inlet.flow_mol_phase_comp["Liq", j].fix(flow)
    inlet.temperature.fix(298.15)
    inlet.pressure.fix(1e5)
    block = adapt_ion_exchange(
        unit,
        model=model,
        species=dict(zip(("H2O", "Li_+", "Na_+", "Cl_-"), ids, strict=True)),
        counter_ion="Cl_-",
        outputs={("ln_mean_activity_coefficient", ("Li_+", "Cl_-")): None},
    )
    block.initialize()
    ln_gamma = p.value(next(iter(block.outputs.values())))
    assert -1 < ln_gamma < 0, ln_gamma
    print(f"IonExchangeMultiComp adapted: ln γ±(LiCl) = {ln_gamma:.12g}")


if __name__ == "__main__":
    {"base": base, "prommis": prommis}[sys.argv[1]]()
