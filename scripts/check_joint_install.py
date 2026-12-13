"""Verify epcsaft-pse distributions and clean joint installs with epcsaft (wheel[idaes] and Conda)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections.abc import Mapping
from email.parser import BytesParser
from importlib import metadata
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import engine_pin

ROOT = Path(__file__).resolve().parents[1]

# Gross & Sadowski (2001) methane-ethane binary parameter document for self-contained ASL/block checks.
_METHANE_ETHANE_PARAMETERS: dict[str, Any] = {
    "schema": "epcsaft.parameters",
    "schema_version": 1,
    "document_id": "gross-2001-methane-ethane",
    "document_version": 3,
    "purpose": "external-document",
    "sources": [
        {
            "source_id": "gross-sadowski-2001",
            "citation": (
                "Gross, J.; Sadowski, G. PC-SAFT: An Equation of State Based on a Perturbation "
                "Theory for Chain Molecules. Ind. Eng. Chem. Res. 2001, 40, 1244-1260."
            ),
            "doi": "10.1021/ie0003887",
            "use_basis": "source-backed installed parameter catalog",
        }
    ],
    "domains": [
        {
            "domain_id": "fit-range",
            "kind": "fit-range",
            "temperature_min": {"magnitude": 97, "unit": "kelvin"},
            "temperature_max": {"magnitude": 300, "unit": "kelvin"},
        }
    ],
    "components": [
        {
            "component_id": "ethane",
            "name": "ethane",
            "formula": "C2H6",
            "aliases": [],
            "fixed": {
                "molar_mass": {
                    "value": {"magnitude": 0.03007, "unit": "kg / mol"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
                },
                "charge_number": {
                    "identity": "component/ethane/charge_number",
                    "value": {"magnitude": 0, "unit": "elementary-charge"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "neutral", "domain_id": "fit-range"},
                },
            },
            "coefficients": [
                {
                    "identity": "component/ethane/dispersion_energy_over_k",
                    "family": "dispersion_energy_over_k",
                    "value": {"magnitude": 191.42, "unit": "kelvin"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
                },
                {
                    "identity": "component/ethane/segment_count",
                    "family": "segment_count",
                    "value": {"magnitude": 1.6069, "unit": "dimensionless"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
                },
                {
                    "identity": "component/ethane/segment_diameter",
                    "family": "segment_diameter",
                    "value": {"magnitude": 3.5206, "unit": "angstrom"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
                },
            ],
        },
        {
            "component_id": "methane",
            "name": "methane",
            "formula": "CH4",
            "aliases": [],
            "fixed": {
                "molar_mass": {
                    "value": {"magnitude": 0.016043, "unit": "kg / mol"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
                },
                "charge_number": {
                    "identity": "component/methane/charge_number",
                    "value": {"magnitude": 0, "unit": "elementary-charge"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "neutral", "domain_id": "fit-range"},
                },
            },
            "coefficients": [
                {
                    "identity": "component/methane/dispersion_energy_over_k",
                    "family": "dispersion_energy_over_k",
                    "value": {"magnitude": 150.03, "unit": "kelvin"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
                },
                {
                    "identity": "component/methane/segment_count",
                    "family": "segment_count",
                    "value": {"magnitude": 1.0, "unit": "dimensionless"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
                },
                {
                    "identity": "component/methane/segment_diameter",
                    "family": "segment_diameter",
                    "value": {"magnitude": 3.7039, "unit": "angstrom"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
                },
            ],
        },
    ],
    "pairs": [
        {
            "component_id_a": "ethane",
            "component_id_b": "methane",
            "coefficients": [
                {
                    "identity": "pair/ethane/methane/k_ij",
                    "family": "k_ij",
                    "value": {"magnitude": 0.0, "unit": "dimensionless"},
                    "provenance": {"source_id": "gross-sadowski-2001", "locator": "p. 1254", "domain_id": "fit-range"},
                }
            ],
        }
    ],
    "model_families": [
        {
            "family_id": "model/association",
            "kind": "association",
            "choice": "none",
            "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
        },
        {
            "family_id": "model/base",
            "kind": "base",
            "choice": "pc-saft",
            "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
        },
        {
            "family_id": "model/electrolyte",
            "kind": "electrolyte",
            "choice": "none",
            "provenance": {"source_id": "gross-sadowski-2001", "locator": "Table 2", "domain_id": "fit-range"},
        },
        {
            "family_id": "model/relative_permittivity",
            "kind": "permittivity",
            "choice": "none",
            "provenance": {"source_id": "gross-sadowski-2001", "locator": "neutral", "domain_id": "fit-range"},
        },
    ],
    "model_coefficients": [],
    "correlations": [],
    "topology": {"presets": [], "sites": [], "edges": []},
}


def check_distributions(
    dist_dir: Path,
    *,
    repo_root: Path = ROOT,
    expected_tag: str | None = None,
) -> tuple[Path, Path]:
    """Verify built epcsaft-pse wheel and sdist metadata, BSD-3-Clause files, and test exclusion."""
    project = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = str(project["version"])
    if expected_tag:
        clean_tag = expected_tag.removeprefix("refs/tags/")
        if clean_tag.startswith("v") and clean_tag != f"v{version}":
            raise ValueError(f"release tag {clean_tag!r} does not match pyproject.toml version {version!r}")

    wheel = dist_dir / f"epcsaft_pse-{version}-py3-none-any.whl"
    sdist = dist_dir / f"epcsaft_pse-{version}.tar.gz"
    found = {p for p in dist_dir.iterdir() if p.name != ".gitignore"}
    if found != {wheel, sdist}:
        raise ValueError(f"expected only {wheel.name} and {sdist.name} in {dist_dir}, found {sorted(map(str, found))}")

    license_bytes = (repo_root / "LICENSE").read_bytes()
    notice_bytes = (repo_root / "NOTICE").read_bytes()

    with ZipFile(wheel) as whl:
        engine_pin._verify_record(whl)
        names = set(whl.namelist())
        if any(n.startswith("tests/") for n in names):
            raise ValueError("top-level tests/ leaked into epcsaft-pse wheel")
        info = f"epcsaft_pse-{version}.dist-info"
        meta = BytesParser().parsebytes(whl.read(f"{info}/METADATA"))
        _check_metadata_headers(meta, project)
        if whl.read(f"{info}/licenses/LICENSE") != license_bytes:
            raise ValueError("wheel LICENSE differs from repository copy")
        if whl.read(f"{info}/licenses/NOTICE") != notice_bytes:
            raise ValueError("wheel NOTICE differs from repository copy")

    with tarfile.open(sdist, "r:gz") as tar:
        prefix = f"epcsaft_pse-{version}/"
        members = {m.name.removeprefix(prefix): m for m in tar.getmembers() if m.isfile()}
        if any(path == "tests" or path.startswith("tests/") for path in members):
            raise ValueError("top-level tests/ leaked into epcsaft-pse sdist")
        pkg_info_stream = tar.extractfile(members["PKG-INFO"])
        lic_stream = tar.extractfile(members["LICENSE"])
        not_stream = tar.extractfile(members["NOTICE"])
        assert pkg_info_stream is not None and lic_stream is not None and not_stream is not None
        sdist_meta = BytesParser().parsebytes(pkg_info_stream.read())
        _check_metadata_headers(sdist_meta, project)
        if lic_stream.read() != license_bytes:
            raise ValueError("sdist LICENSE differs from repository copy")
        if not_stream.read() != notice_bytes:
            raise ValueError("sdist NOTICE differs from repository copy")

    return wheel, sdist


def _check_metadata_headers(meta: Any, project: Mapping[str, Any]) -> None:
    if meta.get_all("Name") != [project["name"]] or meta.get_all("Version") != [project["version"]]:
        raise ValueError("distribution Name or Version differs from pyproject.toml")
    if meta.get_all("License-Expression") != [project["license"]]:
        raise ValueError(f"distribution License-Expression differs from {project['license']!r}")
    req_py = meta.get_all("Requires-Python", [])
    if len(req_py) != 1 or {c.strip() for c in req_py[0].split(",")} != {
        c.strip() for c in project["requires-python"].split(",")
    }:
        raise ValueError(f"distribution Requires-Python {req_py!r} differs from {project['requires-python']!r}")
    reqs = set(meta.get_all("Requires-Dist", []))
    for expected_sub in ("epcsaft<0.3,>=0.2.2", "idaes-pse<3,>=2.13", "pyomo<7,>=6.10.1"):
        alt = expected_sub.split(",")[1] + "," + expected_sub.split(",")[0]
        name = expected_sub.split("<")[0]
        if not any(r in {expected_sub, f"{name}{alt.removeprefix(name)}"} or r == expected_sub for r in reqs):
            # Normalize clause order when checking PEP 508 specifiers.
            normalized = {
                r.split(";")[0].strip().replace(" ", "")
                for r in reqs
                if ";" not in r
            }
            want_clauses = set(expected_sub.removeprefix(name).split(","))
            matched = any(
                item.startswith(name) and set(item.removeprefix(name).split(",")) == want_clauses
                for item in normalized
            )
            if not matched:
                raise ValueError(f"missing core Requires-Dist {expected_sub!r} in {sorted(reqs)}")


def _wheel_supports_joint_idaes_extra(engine_wheel: Path) -> bool:
    """Return True when the Engine wheel's [idaes] extra admits idaes-pse >= 2.13 (post-#542)."""
    prelim = engine_pin.normalize_wheel_target(engine_wheel.name)
    info = f"epcsaft-{prelim['version']}.dist-info"
    with ZipFile(engine_wheel) as archive:
        meta = BytesParser().parsebytes(archive.read(f"{info}/METADATA"))
    reqs = meta.get_all("Requires-Dist", [])
    return not any("idaes-pse==2.12.0" in r.replace(" ", "") for r in reqs)


def _run_pip_check(python_executable: str) -> None:
    clean_env = {**os.environ, "PYTHONNOUSERSITE": "1"}
    if importlib.util.find_spec("pip") is not None and Path(python_executable).resolve() == Path(sys.executable).resolve():
        subprocess.run([python_executable, "-m", "pip", "check"], check=True, env=clean_env)
        return
    probe = subprocess.run(
        [python_executable, "-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pip') else 1)"],
        check=False,
        env=clean_env,
    )
    if probe.returncode == 0:
        subprocess.run([python_executable, "-m", "pip", "check"], check=True, env=clean_env)
        return
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("neither pip nor uv is available to run pip check")
    subprocess.run([uv, "pip", "check", "--python", python_executable], check=True, env=clean_env)


def _same_scaled(actual: float, expected: float, scale: float, label: str) -> None:
    if not (math.isfinite(actual) and math.isfinite(expected)):
        raise AssertionError(f"non-finite {label}: actual={actual!r}, expected={expected!r}")
    bound = max(1e-12 * scale, 1e-10 * scale)
    diff = abs(actual - expected)
    if diff > bound:
        raise AssertionError(f"{label} mismatch: actual={actual!r}, expected={expected!r}, |a-b|={diff:.3e} > {bound:.3e}")


def verify_current_environment(
    *,
    mode: str,
    wheel_path: Path | None = None,
    expected_target: str | None = None,
    expected_sha256: str | None = None,
    conda_platform: str | None = None,
    conda_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify pip check, installed provenance, native ASL fgh=2, and EpcsaftBlock evaluation."""
    _run_pip_check(sys.executable)

    import epcsaft
    from epcsaft import (
        GAS_CONSTANT_J_PER_MOL_K,
        IdealCorrelation,
        IdealInterval,
        IdealPolynomial,
        Mixture,
        Parameters,
        PressureActionDirection,
        PropertyObservable,
        ThermochemistryRecord,
    )
    from epcsaft.eos import property_asl_record
    from epcsaft.idaes import PropertyExternalFunction, asl_library
    from pyomo.environ import ConcreteModel, value  # type: ignore[import-untyped]
    from pyomo.environ import units as u  # type: ignore[import-untyped]

    import epcsaft_pse

    py_ver = (sys.version_info.major, sys.version_info.minor)
    if not ((3, 12) <= py_ver < (3, 15)):
        raise AssertionError(f"unexpected Python version: {sys.version}")

    if not engine_pin.engine_version_compatible(epcsaft.__version__, ROOT / "pyproject.toml"):
        raise AssertionError(f"installed epcsaft {epcsaft.__version__} violates pyproject.toml bounds")

    idaes_ver = tuple(int(x) for x in metadata.version("idaes-pse").split(".")[:2])
    pyomo_parts = [int(x) for x in metadata.version("pyomo").split(".")[:3]]
    while len(pyomo_parts) < 3:
        pyomo_parts.append(0)
    if not ((2, 13) <= idaes_ver < (3, 0)):
        raise AssertionError(f"installed idaes-pse {metadata.version('idaes-pse')} outside >=2.13,<3")
    if not ((6, 10, 1) <= tuple(pyomo_parts) < (7, 0, 0)):
        raise AssertionError(f"installed pyomo {metadata.version('pyomo')} outside >=6.10.1,<7")

    origin, prov_sha256 = epcsaft.provenance()
    if mode == "wheel":
        if wheel_path is None:
            raise ValueError("--wheel is required in wheel mode")
        resolved_wheel = wheel_path.resolve()
        if not isinstance(origin, Path) or origin != resolved_wheel:
            raise AssertionError(f"expected local wheel provenance {resolved_wheel}, got {origin!r}")
        if expected_sha256 is not None and prov_sha256 != expected_sha256:
            raise AssertionError(f"provenance sha256 {prov_sha256} != expected {expected_sha256}")
        if expected_target is not None:
            ident = engine_pin.wheel_identity(resolved_wheel)
            if ident["key"] != expected_target or ident["abi"] != engine_pin.host_abi():
                raise AssertionError(f"installed wheel target {ident['key']} != expected {expected_target}")
    elif mode == "conda":
        if origin != f"conda:{epcsaft.__version__}":
            raise AssertionError(
                f"Conda Engine was not retained after pip install epcsaft-pse: provenance={origin!r}"
            )
        conda_records = sorted((Path(sys.prefix) / "conda-meta").glob(f"epcsaft-{epcsaft.__version__}-*.json"))
        if len(conda_records) != 1:
            raise AssertionError(f"expected one conda-meta record for epcsaft, found {conda_records}")
        meta_json = json.loads(conda_records[0].read_text(encoding="utf-8"))
        if conda_platform and meta_json.get("subdir") != conda_platform:
            raise AssertionError(f"conda package subdir {meta_json.get('subdir')!r} != {conda_platform!r}")
        if conda_sha256 and meta_json.get("sha256") and meta_json["sha256"] != conda_sha256:
            raise AssertionError(f"conda package sha256 {meta_json.get('sha256')} != {conda_sha256}")
    elif mode == "pypi":
        if origin != f"installed:{epcsaft.__version__}":
            raise AssertionError(f"expected PyPI installed provenance, got {origin!r}")
    else:
        raise ValueError(f"unknown mode: {mode!r}")

    # A base import never qualifies optional frameworks when they are absent.
    optional_adapters: tuple[tuple[str, Any, str, dict[str, Any]], ...] = (
        ("watertap", epcsaft_pse.adapt_nanofiltration_dspmde, "watertap", {}),
        ("prommis", epcsaft_pse.adapt_ion_exchange, "prommis", {"outputs": {}}),
    )
    for extra_pkg, adapter, extra_name, kwargs in optional_adapters:
        if importlib.util.find_spec(extra_pkg) is None:
            try:
                adapter(None, model=None, species={}, counter_ion="Cl_-", **kwargs)
            except ModuleNotFoundError as exc:
                if f"epcsaft-pse[{extra_name}]" not in str(exc):
                    raise AssertionError(f"missing extra name in {exc}") from exc
            else:
                raise AssertionError(f"{adapter.__name__} did not refuse when {extra_pkg} is uninstalled")

    # Build self-contained binary mixture with ideal-gas calorics and verify ASL + EpcsaftBlock.
    params = Parameters.from_mapping(_METHANE_ETHANE_PARAMETERS)
    cp_form = IdealPolynomial([35.0, 0.0], 298.15, 0.0, 0.0)
    interval = IdealInterval(90.0, 400.0, True, True, IdealCorrelation(cp_form, 1e5))
    thermo = ThermochemistryRecord(1e5, [[interval], [interval]])
    model = Mixture(params, thermochemistry=thermo)

    T, P = 200.0, 1.0e6
    x = [0.3, 0.7]
    asl_path = asl_library()
    if not asl_path.is_file():
        raise AssertionError(f"ASL library does not exist: {asl_path}")

    record_text = property_asl_record(model)
    ext = PropertyExternalFunction(library=str(asl_path), function="epcsaft_pressure_property")
    d_t = PressureActionDirection(1.0, 0.0, [0.0, 0.0])
    d_p = PressureActionDirection(0.0, 1.0, [0.0, 0.0])
    observables = [PropertyObservable.TotalEnthalpy, PropertyObservable.LogFugacityCoefficient]
    first_t = model.pressure_actions(T, P, x=x, phase="liquid", observables=observables, directions=[d_t])
    first_p = model.pressure_actions(T, P, x=x, phase="liquid", observables=observables, directions=[d_p])
    sec_tt = model.pressure_actions(T, P, x=x, phase="liquid", observables=observables, directions=[d_t, d_t])
    sec_tp = model.pressure_actions(T, P, x=x, phase="liquid", observables=observables, directions=[d_t, d_p])
    sec_pp = model.pressure_actions(T, P, x=x, phase="liquid", observables=observables, directions=[d_p, d_p])

    val0, grad0, hess0 = ext.evaluate_fgh([T, P, x[0], x[1], record_text, "0", "0"], fgh=2)
    assert first_t.molar_density is not None
    assert first_t.density_action is not None and first_p.density_action is not None
    assert sec_tt.density_mixed_action is not None
    assert sec_tp.density_mixed_action is not None
    assert sec_pp.density_mixed_action is not None
    rho_scale = abs(first_t.molar_density)
    _same_scaled(float(val0), float(first_t.molar_density), rho_scale, "ASL density")
    _same_scaled(float(grad0[0]), float(first_t.density_action[0]), abs(first_t.density_action[0]), "ASL drho/dT")
    _same_scaled(float(grad0[1]), float(first_p.density_action[0]), abs(first_p.density_action[0]), "ASL drho/dP")
    _same_scaled(float(hess0[0]), float(sec_tt.density_mixed_action), abs(sec_tt.density_mixed_action), "ASL d2rho/dT2")
    _same_scaled(float(hess0[1]), float(sec_tp.density_mixed_action), abs(sec_tp.density_mixed_action), "ASL d2rho/dTdP")
    _same_scaled(float(hess0[2]), float(sec_pp.density_mixed_action), abs(sec_pp.density_mixed_action), "ASL d2rho/dP2")

    m = ConcreteModel()
    m.block = epcsaft_pse.EpcsaftBlock(
        model=model,
        phase="liquid",
        state={"temperature": T * u.K, "pressure": P * u.Pa},
        composition={"ethane": x[0] * u.mol / u.s, "methane": x[1] * u.mol / u.s},
        outputs={
            ("density", None): None,
            ("molar_enthalpy", None): None,
            ("ln_fugacity_coefficient", "ethane"): None,
            ("ln_fugacity_coefficient", "methane"): None,
        },
    )
    m.block.initialize()
    audit = m.block.audit()
    if audit["endpoint"]["status"] not in {"passed", "unclassified"}:
        raise AssertionError(f"unexpected EpcsaftBlock endpoint audit: {audit}")

    direct = model.state(T, P=P, x=x, phase="liquid")
    direct_enthalpy = first_t.results[0].value
    assert direct.molar_density is not None and direct_enthalpy is not None
    assert direct.log_fugacity_coefficient is not None
    _same_scaled(
        float(value(m.block.outputs["density", None])),
        float(direct.molar_density),
        abs(direct.molar_density),
        "EpcsaftBlock density",
    )
    _same_scaled(
        float(value(m.block.outputs["molar_enthalpy", None])),
        float(direct_enthalpy),
        max(abs(direct_enthalpy), GAS_CONSTANT_J_PER_MOL_K * T),
        "EpcsaftBlock molar_enthalpy",
    )
    for idx, comp in enumerate(("ethane", "methane")):
        ln_phi = direct.log_fugacity_coefficient[idx]
        assert ln_phi is not None
        _same_scaled(
            float(value(m.block.outputs["ln_fugacity_coefficient", comp])),
            float(ln_phi),
            max(abs(ln_phi), 1.0),
            f"EpcsaftBlock ln_phi[{comp}]",
        )

    summary = {
        "mode": mode,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "epcsaft": epcsaft.__version__,
        "epcsaft_pse": metadata.version("epcsaft-pse"),
        "idaes_pse": metadata.version("idaes-pse"),
        "pyomo": metadata.version("pyomo"),
        "provenance": [str(origin), prov_sha256],
        "asl_library": str(asl_path),
        "density_mol_m3": float(value(m.block.outputs["density", None])),
        "molar_enthalpy_J_mol": float(value(m.block.outputs["molar_enthalpy", None])),
    }
    print(json.dumps(summary, indent=2))
    return summary


def install_and_verify_wheel(
    *,
    python_version: str,
    pse_wheel: Path,
    release_selector: str = "current",
    manifest_path: Path | None = None,
    wheels_dir: Path | None = None,
    platform_tag: str | None = None,
    require_engine_idaes_extra: bool = True,
    allow_pre542_floor: bool = False,
) -> None:
    """Create a clean uv venv, install Engine[idaes] and built PSE wheel together, and verify."""
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required to create clean test environments")
    if not pse_wheel.is_file():
        raise FileNotFoundError(pse_wheel)

    abi = engine_pin.host_abi(python_version)
    if manifest_path is not None:
        manifest = engine_pin.validate_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
        record = engine_pin.select_target(manifest, abi=abi, platform_tag=platform_tag)
        base_dir = wheels_dir if wheels_dir is not None else manifest_path.parent
    else:
        pin = engine_pin.load_pin(ROOT / "engine-pin.json", ROOT / "pyproject.toml")
        _, rel = engine_pin.resolve_release(pin, release_selector)
        manifest = rel["wheels"]
        record = engine_pin.select_target(manifest, abi=abi, platform_tag=platform_tag)
        base_dir = wheels_dir if wheels_dir is not None else (ROOT / "build" / "engine-wheels" / rel["tag"])

    engine_wheel = (base_dir / record["wheel"]).resolve()
    checked = engine_pin.verify_wheel(engine_wheel, manifest, expected_key=record["key"])

    use_idaes_extra = _wheel_supports_joint_idaes_extra(engine_wheel)
    if not use_idaes_extra:
        if require_engine_idaes_extra and not allow_pre542_floor:
            raise RuntimeError(
                f"{engine_wheel.name} still carries pre-#542 idaes-pse==2.12.0 in epcsaft[idaes]; "
                "refusing joint Engine[idaes] claim without post-#542 metadata"
            )
        print(
            f"Note: {engine_wheel.name} is the historical pre-#542 0.2.2 floor "
            "(epcsaft[idaes] pinned idaes-pse==2.12.0); installing base wheel + epcsaft-pse.",
            flush=True,
        )

    engine_spec = f"epcsaft[idaes] @ {engine_wheel.as_uri()}" if use_idaes_extra else str(engine_wheel)

    with tempfile.TemporaryDirectory(prefix=f"epcsaft-pse-d7-{abi}-") as tmp:
        venv_dir = Path(tmp) / "venv"
        subprocess.run([uv, "venv", "--python", python_version, str(venv_dir)], check=True)
        venv_python = (
            venv_dir / "Scripts" / "python.exe"
            if sys.platform == "win32"
            else venv_dir / "bin" / "python"
        )
        subprocess.run(
            [
                uv,
                "pip",
                "install",
                "--no-sources",
                "--python",
                str(venv_python),
                engine_spec,
                str(pse_wheel.resolve()),
            ],
            check=True,
        )
        subprocess.run([uv, "pip", "check", "--python", str(venv_python)], check=True)
        subprocess.run(
            [
                str(venv_python),
                str(Path(__file__).resolve()),
                "verify-env",
                "--mode",
                "wheel",
                "--wheel",
                str(engine_wheel),
                "--target",
                checked["key"],
                "--sha256",
                checked["sha256"],
            ],
            check=True,
        )


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dist = sub.add_parser("check-distributions", help="verify built epcsaft-pse sdist and wheel metadata")
    p_dist.add_argument("dist_dir", type=Path)
    p_dist.add_argument("--tag", help="optional release tag (vX.Y.Z) to match against pyproject.toml")

    p_env = sub.add_parser("verify-env", help="verify the current Python environment's joint install")
    p_env.add_argument("--mode", choices=("wheel", "conda", "pypi"), required=True)
    p_env.add_argument("--wheel", type=Path)
    p_env.add_argument("--target", help="expected D1 VERSION/ABI/PLATFORM key")
    p_env.add_argument("--sha256", help="expected wheel or Conda package SHA-256")
    p_env.add_argument("--conda-platform", choices=engine_pin.CONDA_PLATFORMS)

    p_joint = sub.add_parser(
        "install-and-verify-wheel",
        help="create a clean uv environment, install Engine[idaes] + built PSE wheel, and verify",
    )
    p_joint.add_argument("--python", required=True, help="CPython version, e.g. 3.12, 3.13, 3.14")
    p_joint.add_argument("--pse-wheel", type=Path, required=True)
    p_joint.add_argument("--release", default="current")
    p_joint.add_argument("--manifest", type=Path)
    p_joint.add_argument("--wheels-dir", type=Path)
    p_joint.add_argument("--platform")
    p_joint.add_argument(
        "--require-engine-idaes-extra",
        action="store_true",
        default=True,
        help="install epcsaft[idaes] alongside epcsaft-pse (default)",
    )
    p_joint.add_argument(
        "--allow-pre542-floor",
        action="store_true",
        help="allow historical 0.2.2 floor wheels that predate #542 to install without [idaes]",
    )

    args = parser.parse_args()
    if args.command == "check-distributions":
        wheel, sdist = check_distributions(args.dist_dir, expected_tag=args.tag)
        sha_w = hashlib.sha256(wheel.read_bytes()).hexdigest()
        sha_s = hashlib.sha256(sdist.read_bytes()).hexdigest()
        print(f"Verified {wheel.name} ({sha_w}) and {sdist.name} ({sha_s})")
        return 0

    if args.command == "verify-env":
        verify_current_environment(
            mode=args.mode,
            wheel_path=args.wheel,
            expected_target=args.target,
            expected_sha256=args.sha256,
            conda_platform=args.conda_platform,
            conda_sha256=args.sha256 if args.mode == "conda" else None,
        )
        return 0

    if args.command == "install-and-verify-wheel":
        install_and_verify_wheel(
            python_version=args.python,
            pse_wheel=args.pse_wheel,
            release_selector=args.release,
            manifest_path=args.manifest,
            wheels_dir=args.wheels_dir,
            platform_tag=args.platform,
            require_engine_idaes_extra=args.require_engine_idaes_extra,
            allow_pre542_floor=args.allow_pre542_floor,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
