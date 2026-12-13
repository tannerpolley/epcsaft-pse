"""Verify D7 dependency ranges, D1 wheel manifest contract, and wrong-digest/target rejections."""

from __future__ import annotations

import base64
import hashlib
import sys
import tarfile
import tomllib
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_joint_install
import engine_pin

COMMIT = "b" * 40


def _record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _make_engine_wheel(
    directory: Path,
    *,
    version: str = "0.2.2",
    abi: str = "cp313",
    platform_tag: str = "manylinux_2_28_x86_64",
    metadata_version: str | None = None,
    wheel_tags: list[str] | None = None,
    extra_payload: bytes = b"native",
) -> tuple[Path, dict[str, Any]]:
    filename = f"epcsaft-{version}-{abi}-{abi}-{platform_tag}.whl"
    path = directory / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    info = f"epcsaft-{version}.dist-info"
    actual_tags = wheel_tags if wheel_tags is not None else [f"{abi}-{abi}-{t}" for t in platform_tag.split(".")]
    files = {
        "epcsaft/__init__.py": extra_payload,
        f"{info}/METADATA": (
            f"Metadata-Version: 2.4\nName: epcsaft\nVersion: {metadata_version or version}\n"
            "Requires-Python: >=3.12\n"
            "Provides-Extra: idaes\n"
            "Requires-Dist: idaes-pse>=2.12.0,<3; extra == 'idaes'\n"
            "Requires-Dist: pyomo>=6.10.1,<7; extra == 'idaes'\n"
        ).encode(),
        f"{info}/WHEEL": "".join(f"Tag: {tag}\n" for tag in actual_tags).encode(),
    }
    record_rows = [
        f"{member},{_record_hash(content)},{len(content)}"
        for member, content in files.items()
    ]
    record_rows.append(f"{info}/RECORD,,")
    files[f"{info}/RECORD"] = ("\n".join(record_rows) + "\n").encode("utf-8")
    with ZipFile(path, "w") as archive:
        for member, content in files.items():
            archive.writestr(member, content)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    normalized_platform = (
        "macosx_arm64"
        if "macosx" in platform_tag and "arm64" in platform_tag
        else "macosx_x86_64"
        if "macosx" in platform_tag and "x86_64" in platform_tag
        else platform_tag.split(".")[0]
    )
    entry = {
        "version": version,
        "abi": abi,
        "platform": normalized_platform,
        "wheel": filename,
        "tags": sorted(actual_tags),
        "sha256": sha256,
        "commit": COMMIT,
    }
    return path, entry


def test_pyproject_and_lock_constraints() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["requires-python"] == ">=3.12,<3.15"
    assert project["license"] == "BSD-3-Clause"
    assert project["license-files"] == ["LICENSE", "NOTICE"]
    assert set(project["dependencies"]) == {
        "epcsaft>=0.2.2,<0.3",
        "idaes-pse>=2.13,<3",
        "pyomo>=6.10.1,<7",
    }
    uv_cfg = pyproject.get("tool", {}).get("uv", {})
    assert "environments" not in uv_cfg
    assert "epcsaft" not in uv_cfg.get("sources", {})

    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert lock["requires-python"] == ">=3.12, <3.15"
    epcsaft_pkg = next(pkg for pkg in lock["package"] if pkg["name"] == "epcsaft")
    assert epcsaft_pkg["source"] == {"registry": "https://pypi.org/simple"}
    assert len(epcsaft_pkg["wheels"]) >= 3

    assert engine_pin.engine_version_compatible("0.2.2")
    assert engine_pin.engine_version_compatible("0.2.3")
    assert not engine_pin.engine_version_compatible("0.2.1")
    assert not engine_pin.engine_version_compatible("0.3.0")
    assert not engine_pin.engine_version_compatible("1.2.1")


def test_pinned_release_and_historical_replay() -> None:
    pin = engine_pin.load_pin()
    assert pin["floor"] == "0.2.2"
    assert pin["current"] == "0.2.2"
    wheels_022 = pin["releases"]["0.2.2"]["wheels"]
    assert set(wheels_022) == {
        "0.2.2/cp312/manylinux_2_39_x86_64",
        "0.2.2/cp313/manylinux_2_39_x86_64",
        "0.2.2/cp314/manylinux_2_39_x86_64",
    }
    for abi in engine_pin.ABIS:
        selected = engine_pin.select_target(
            wheels_022, abi=abi, sys_platform="linux", machine="x86_64", glibc=(2, 39)
        )
        assert selected["key"] == f"0.2.2/{abi}/manylinux_2_39_x86_64"
    with pytest.raises(LookupError):
        engine_pin.select_target(
            wheels_022, abi="cp313", sys_platform="linux", machine="x86_64", glibc=(2, 28)
        )
    with pytest.raises(LookupError):
        engine_pin.select_target(wheels_022, abi="cp313", sys_platform="win32", machine="AMD64")


def test_d1_complete_15_target_manifest_and_selection(tmp_path: Path) -> None:
    raw_platforms = (
        "manylinux_2_28_x86_64.manylinux2014_x86_64",
        "manylinux_2_28_aarch64",
        "win_amd64",
        "macosx_11_0_arm64",
        "macosx_10_15_x86_64",
    )
    manifest: dict[str, dict[str, Any]] = {}
    built_wheels: dict[str, Path] = {}
    for plat in raw_platforms:
        for abi in engine_pin.ABIS:
            whl, entry = _make_engine_wheel(tmp_path, version="0.2.3", abi=abi, platform_tag=plat)
            key = f"{entry['version']}/{entry['abi']}/{entry['platform']}"
            manifest[key] = entry
            built_wheels[key] = whl

    validated = engine_pin.validate_manifest(manifest, complete=True)
    assert len(validated) == 15

    for sys_plat, mach, glibc, expected_plat in (
        ("linux", "x86_64", (2, 28), "manylinux_2_28_x86_64"),
        ("linux", "aarch64", (2, 28), "manylinux_2_28_aarch64"),
        ("win32", "AMD64", None, "win_amd64"),
        ("darwin", "arm64", None, "macosx_arm64"),
        ("darwin", "x86_64", None, "macosx_x86_64"),
    ):
        for py in ("3.12", "3.13", "3.14"):
            abi = f"cp{py.replace('.', '')}"
            row = engine_pin.select_target(
                validated, abi=py, sys_platform=sys_plat, machine=mach, glibc=glibc
            )
            expected_key = f"0.2.3/{abi}/{expected_plat}"
            assert row["key"] == expected_key
            checked = engine_pin.verify_wheel(built_wheels[expected_key], validated, expected_key=expected_key)
            assert checked["sha256"] == row["sha256"]

    incomplete = dict(manifest)
    incomplete.pop("0.2.3/cp314/macosx_x86_64")
    with pytest.raises(ValueError, match="incomplete 15-wheel matrix"):
        engine_pin.validate_manifest(incomplete, complete=True)

    mixed_commit = deepcopy(manifest)
    mixed_commit["0.2.3/cp312/win_amd64"]["commit"] = "a" * 40
    with pytest.raises(ValueError, match="mixed wheel versions or source commits"):
        engine_pin.validate_manifest(mixed_commit)


def test_rejects_wrong_digest_and_wrong_target(tmp_path: Path) -> None:
    whl_312, entry_312 = _make_engine_wheel(tmp_path / "good", abi="cp312", platform_tag="manylinux_2_28_x86_64")
    whl_313, entry_313 = _make_engine_wheel(tmp_path / "good", abi="cp313", platform_tag="manylinux_2_28_x86_64")
    whl_win, entry_win = _make_engine_wheel(tmp_path / "good", abi="cp312", platform_tag="win_amd64")
    manifest = {
        "0.2.2/cp312/manylinux_2_28_x86_64": entry_312,
        "0.2.2/cp313/manylinux_2_28_x86_64": entry_313,
        "0.2.2/cp312/win_amd64": entry_win,
    }

    # Wrong target ABI
    with pytest.raises(ValueError, match="does not match expected target"):
        engine_pin.verify_wheel(whl_312, manifest, expected_key="0.2.2/cp313/manylinux_2_28_x86_64")

    # Wrong target platform
    with pytest.raises(ValueError, match="does not match expected target"):
        engine_pin.verify_wheel(whl_312, manifest, expected_key="0.2.2/cp312/win_amd64")
    assert whl_313.is_file() and whl_win.is_file()

    # Wrong wheel SHA-256 digest (valid zip & RECORD, different payload bytes from manifest)
    tampered_whl, _ = _make_engine_wheel(
        tmp_path / "tampered",
        abi="cp312",
        platform_tag="manylinux_2_28_x86_64",
        extra_payload=b"tampered-native-binary",
    )
    with pytest.raises(ValueError, match="SHA-256 digest mismatch"):
        engine_pin.verify_wheel(tampered_whl, manifest, expected_key="0.2.2/cp312/manylinux_2_28_x86_64")

    # Corrupted inner member violating RECORD hash
    corrupted_record = tmp_path / "corrupted" / whl_312.name
    corrupted_record.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(whl_312) as src, ZipFile(corrupted_record, "w") as dst:
        for name in src.namelist():
            dst.writestr(name, b"altered" if name == "epcsaft/__init__.py" else src.read(name))
    with pytest.raises(ValueError, match="incorrect RECORD entry"):
        engine_pin.verify_wheel(corrupted_record, manifest, expected_key="0.2.2/cp312/manylinux_2_28_x86_64")

    # Renamed wheel filename disagreeing with internal WHEEL tags
    renamed = tmp_path / "renamed" / whl_312.name.replace("cp312", "cp313")
    renamed.parent.mkdir(parents=True, exist_ok=True)
    renamed.write_bytes(whl_312.read_bytes())
    with pytest.raises(ValueError, match="METADATA|WHEEL tags"):
        engine_pin.wheel_identity(renamed)

    # Missing macOS deployment floor and unsupported Python ABI
    with pytest.raises(ValueError, match="missing macOS deployment target"):
        engine_pin.normalize_wheel_target("epcsaft-0.2.2-cp313-cp313-macosx_arm64.whl")
    with pytest.raises(ValueError, match="unsupported"):
        engine_pin.host_abi("3.11")
    with pytest.raises(ValueError, match="unsupported"):
        engine_pin.host_abi("3.15")

    # Untested future Engine version rejected by compatibility check
    _, future_entry = _make_engine_wheel(tmp_path / "future", version="0.3.0", abi="cp313")
    with pytest.raises(ValueError, match="outside pyproject.toml compatibility bounds"):
        engine_pin.validate_manifest({"0.3.0/cp313/manylinux_2_28_x86_64": future_entry})

    # Tampered release.json commit or wheel digest rejected
    bad_release = {"commit": "0" * 40, "wheels": manifest}
    with pytest.raises(ValueError, match=r"release\.json commit"):
        engine_pin.verify_wheel(whl_312, manifest, release_json=bad_release)
    bad_release_wheels = deepcopy(manifest)
    bad_release_wheels["0.2.2/cp312/manylinux_2_28_x86_64"]["sha256"] = "0" * 64
    bad_release_sha = {"commit": COMMIT, "wheels": bad_release_wheels}
    with pytest.raises(ValueError, match=r"release\.json entry"):
        engine_pin.verify_wheel(whl_312, manifest, release_json=bad_release_sha)


def test_distribution_metadata_checker_rejects_leaked_tests_and_wrong_tag(tmp_path: Path) -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    version = str(project["version"])
    wheel = tmp_path / f"epcsaft_pse-{version}-py3-none-any.whl"
    sdist = tmp_path / f"epcsaft_pse-{version}.tar.gz"
    info = f"epcsaft_pse-{version}.dist-info"
    meta_bytes = (
        f"Metadata-Version: 2.4\nName: epcsaft-pse\nVersion: {version}\n"
        "Requires-Python: >=3.12,<3.15\nLicense-Expression: BSD-3-Clause\n"
        "Requires-Dist: epcsaft<0.3,>=0.2.2\n"
        "Requires-Dist: idaes-pse<3,>=2.13\n"
        "Requires-Dist: pyomo<7,>=6.10.1\n"
    ).encode()
    lic = (ROOT / "LICENSE").read_bytes()
    notice = (ROOT / "NOTICE").read_bytes()

    def write_pair(*, include_tests_in_sdist: bool = False) -> None:
        whl_files = {
            "epcsaft_pse/__init__.py": b"",
            f"{info}/METADATA": meta_bytes,
            f"{info}/WHEEL": b"Wheel-Version: 1.0\nTag: py3-none-any\n",
            f"{info}/licenses/LICENSE": lic,
            f"{info}/licenses/NOTICE": notice,
        }
        rows = [f"{k},{_record_hash(v)},{len(v)}" for k, v in whl_files.items()] + [f"{info}/RECORD,,"]
        whl_files[f"{info}/RECORD"] = ("\n".join(rows) + "\n").encode("utf-8")
        with ZipFile(wheel, "w") as zf:
            for k, v in whl_files.items():
                zf.writestr(k, v)

        sdist_files = {
            "PKG-INFO": meta_bytes,
            "LICENSE": lic,
            "NOTICE": notice,
            "src/epcsaft_pse/__init__.py": b"",
        }
        if include_tests_in_sdist:
            sdist_files["tests/test_secret.py"] = b""
        with tarfile.open(sdist, "w:gz") as tf:
            for rel, data in sdist_files.items():
                ti = tarfile.TarInfo(f"epcsaft_pse-{version}/{rel}")
                ti.size = len(data)
                tf.addfile(ti, BytesIO(data))

    write_pair()
    check_joint_install.check_distributions(tmp_path, expected_tag=f"v{version}")
    with pytest.raises(ValueError, match="does not match pyproject.toml version"):
        check_joint_install.check_distributions(tmp_path, expected_tag="v9.9.9")

    write_pair(include_tests_in_sdist=True)
    with pytest.raises(ValueError, match="top-level tests/ leaked"):
        check_joint_install.check_distributions(tmp_path)
