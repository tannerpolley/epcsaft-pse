"""Fresh-process checks of the optional WaterTAP, PrOMMiS, and Reaktoro extras (epcsaft-pse#5, #476 D7).

base:     WaterTAP, PrOMMiS, and Reaktoro-PSE are not installed; epcsaft_pse imports and each adapter names its extra.
watertap: an `.[watertap]`-only environment imports epcsaft_pse.watertap without prommis or reaktoro_pse.
reaktoro: an `.[reaktoro]`-only environment resolves reaktoro_pse without watertap or prommis.
prommis:  an `.[prommis]`-only environment imports epcsaft_pse.prommis and builds and adapts the IX unit.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _configure_fetched_engine_source(engine_version: str, *, repo_root: Path = ROOT) -> None:
    """Point EPCSAFT_SOURCE_DIR at fetched Engine inputs when present (including D6 wheels with bundled subset)."""
    if "EPCSAFT_SOURCE_DIR" not in os.environ and "EPCSAFT_PACKETS_DIR" not in os.environ:
        fetched = repo_root / "build" / "engine-wheels" / f"v{engine_version}"
        if (fetched / "data" / "packets").is_dir():
            os.environ["EPCSAFT_SOURCE_DIR"] = str(fetched)


def check_absent_extras(*, require_all_absent: bool = False, quiet: bool = False) -> None:
    """Verify that every uninstalled optional extra refuses cleanly and names epcsaft-pse[<extra>]."""
    from pyomo.environ import ConcreteModel  # type: ignore[import-untyped]

    import epcsaft_pse
    import epcsaft_pse.reaktoro

    checks: tuple[tuple[str, str, str, Callable[[], object]], ...] = (
        (
            "watertap",
            "watertap",
            "adapt_nanofiltration_dspmde",
            lambda: epcsaft_pse.adapt_nanofiltration_dspmde(
                None, model=None, species={}, counter_ion="Cl_-"  # type: ignore[arg-type]
            ),
        ),
        (
            "prommis",
            "prommis",
            "adapt_ion_exchange",
            lambda: epcsaft_pse.adapt_ion_exchange(
                None, model=None, species={}, counter_ion="Cl_-", outputs={}  # type: ignore[arg-type]
            ),
        ),
        (
            "reaktoro_pse",
            "reaktoro",
            "get_coupled_cyipopt_solver",
            lambda: epcsaft_pse.get_coupled_cyipopt_solver(ConcreteModel(), reaktoro=True),
        ),
        (
            "reaktoro",
            "reaktoro",
            "species_map",
            lambda: epcsaft_pse.reaktoro.species_map(None, None, {}),  # type: ignore[arg-type]
        ),
    )
    for module_name, extra_name, label, call in checks:
        present = importlib.util.find_spec(module_name) is not None
        if require_all_absent and present:
            raise AssertionError(f"{module_name} is unexpectedly installed")
        if not present:
            try:
                call()
            except ModuleNotFoundError as error:
                if f"epcsaft-pse[{extra_name}]" not in str(error):
                    raise AssertionError(f"missing epcsaft-pse[{extra_name}] in {error}") from error
                if not quiet:
                    print(f"{label}: {error}")
            else:
                raise AssertionError(f"{label} did not refuse when {module_name} is uninstalled")


def base() -> None:
    check_absent_extras(require_all_absent=True)


def watertap() -> None:
    import epcsaft_pse.watertap as wt_mod

    assert callable(wt_mod.adapt_nanofiltration_dspmde)
    assert importlib.util.find_spec("prommis") is None, "prommis is unexpectedly installed"
    assert importlib.util.find_spec("reaktoro_pse") is None, "reaktoro_pse is unexpectedly installed"
    check_absent_extras()


def reaktoro() -> None:
    import epcsaft_pse.reaktoro as bridge

    assert callable(bridge.compile_network)
    assert importlib.util.find_spec("reaktoro_pse") is not None, "reaktoro_pse did not install"
    assert importlib.util.find_spec("watertap") is None, "watertap is unexpectedly installed"
    assert importlib.util.find_spec("prommis") is None, "prommis is unexpectedly installed"
    check_absent_extras()


def prommis() -> None:
    import epcsaft as engine
    import prommis.ion_exchange as ix_package  # type: ignore[import-untyped]
    import pyomo.environ as p  # type: ignore[import-untyped]
    from idaes.core import FlowsheetBlock  # type: ignore[import-untyped]
    from prommis.ion_exchange.ion_exchange_multicomponent import IonExchangeMultiComp  # type: ignore[import-untyped]
    from watertap.property_models.multicomp_aq_sol_prop_pack import MCASParameterBlock  # type: ignore[import-untyped]

    from epcsaft_pse.examples._salt_inputs import packet_root
    from epcsaft_pse.prommis import adapt_ion_exchange

    assert importlib.util.find_spec("reaktoro_pse") is None, "reaktoro_pse is unexpectedly installed"
    check_absent_extras(quiet=True)
    _configure_fetched_engine_source(engine.__version__)

    ids = ("water", "lithium-cation", "sodium-cation", "chloride-anion")
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", ids)]))
    molar_masses = model.parameters.molar_masses
    assert molar_masses is not None and molar_masses[0] is not None
    mw = {"H2O": float(molar_masses[0]), "Li_+": 0.006941, "Na_+": 0.02298977, "Cl_-": 0.035453}
    m = p.ConcreteModel()
    m.fs = FlowsheetBlock(dynamic=False)
    m.fs.properties = MCASParameterBlock(
        solute_list=["Li_+", "Na_+", "Cl_-"],
        molar_volume_data={("Liq", j): 2e-5 for j in ("Li_+", "Na_+", "Cl_-")},
        mw_data=mw,
        charge={"Li_+": 1, "Na_+": 1, "Cl_-": -1},
        diffus_calculation="HaydukLaudie",
    )
    assert ix_package.__file__ is not None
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
    ln_gamma = float(p.value(next(iter(block.outputs.values()))))
    assert -1 < ln_gamma < 0, ln_gamma
    print(f"IonExchangeMultiComp adapted: ln γ±(LiCl) = {ln_gamma:.12g}")


if __name__ == "__main__":
    {"base": base, "watertap": watertap, "reaktoro": reaktoro, "prommis": prommis}[sys.argv[1]]()
