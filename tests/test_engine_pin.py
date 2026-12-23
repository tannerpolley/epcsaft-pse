"""Verify D7 dependency ranges, D1/D6 wheel and Conda manifests, CLI contracts, and rejections."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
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
import check_optional_extras
import engine_pin

COMMIT = "b" * 40
ARCHIVE_SHA = "c" * 64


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
    extra_metadata_lines: tuple[str, ...] = (
        "Provides-Extra: idaes",
        "Requires-Dist: idaes-pse>=2.12.0,<3; extra == 'idaes'",
        "Requires-Dist: pyomo>=6.10.1,<7; extra == 'idaes'",
    ),
    write_sidecar: bool = False,
) -> tuple[Path, dict[str, Any]]:
    filename = f"epcsaft-{version}-{abi}-{abi}-{platform_tag}.whl"
    path = directory / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    info = f"epcsaft-{version}.dist-info"
    actual_tags = wheel_tags if wheel_tags is not None else [f"{abi}-{abi}-{t}" for t in platform_tag.split(".")]
    meta_lines = [
        "Metadata-Version: 2.4",
        "Name: epcsaft",
        f"Version: {metadata_version or version}",
        "Requires-Python: >=3.12",
        *extra_metadata_lines,
    ]
    files = {
        "epcsaft/__init__.py": extra_payload,
        f"{info}/METADATA": ("\n".join(meta_lines) + "\n").encode("utf-8"),
        f"{info}/WHEEL": "".join(f"Tag: {tag}\n" for tag in actual_tags).encode("utf-8"),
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
    if write_sidecar:
        path.with_name(f"{filename}.sha256").write_text(f"{sha256}  {filename}\n", encoding="utf-8")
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


def _make_d6_release_json(
    manifest: dict[str, dict[str, Any]],
    *,
    tag: str,
    commit: str = COMMIT,
    include_d6_fields: bool = True,
) -> dict[str, Any]:
    fields = ("version", "abi", "platform", "wheel", "tags", "sha256") if include_d6_fields else ("wheel", "tags", "sha256")
    wheels = [{k: row[k] for k in fields} for _, row in sorted(manifest.items())]
    return {
        "commit": commit,
        "tag": tag,
        "wheels": wheels,
        "archive_sha256": ARCHIVE_SHA,
    }


def _make_conda_subdir(
    subdir: Path,
    *,
    platform: str = "linux-64",
    version: str = "0.2.3",
    revision: str = COMMIT,
) -> list[dict[str, Any]]:
    subdir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    sums_lines: list[str] = []
    for py in engine_pin.PYTHONS:
        digits = py.replace(".", "")
        name = f"epcsaft-{version}-py{digits}habc1234_0.conda"
        payload = f"{platform}-{py}-{version}-{revision}".encode()
        (subdir / name).write_bytes(payload)
        sha = hashlib.sha256(payload).hexdigest()
        records.append(
            {
                "filename": name,
                "version": version,
                "platform": platform,
                "python": py,
                "revision": revision,
                "archive_sha256": ARCHIVE_SHA,
                "license": "BSD-3-Clause",
                "sha256": sha,
            }
        )
        sums_lines.append(f"{sha}  {name}\n")
    (subdir / "packages.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    (subdir / "SHA256SUMS").write_text("".join(sums_lines), encoding="ascii")
    return records


def test_declared_engine_requirement_and_cli(tmp_path: Path) -> None:
    command = [sys.executable, str(ROOT / "scripts/engine_pin.py"), "engine-spec"]
    current = engine_pin.declared_engine_requirement()
    assert current == "epcsaft>=0.2.2,<0.3"
    assert subprocess.check_output(command, text=True).strip() == current

    project = tmp_path / "pyproject.toml"
    project.write_text('[project]\ndependencies = ["EPCSAFT (<0.4, >=0.3.0)"]\n', encoding="utf-8")
    widened = engine_pin.declared_engine_requirement(project)
    assert widened == "epcsaft>=0.3.0,<0.4"
    assert subprocess.check_output(command) == b"epcsaft>=0.2.2,<0.3"
    assert subprocess.check_output([*command, "--pyproject", str(project)]) == widened.encode("ascii")


def test_candidate_conda_engine_selection() -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "epcsaft>=0.2.2,<0.3" not in workflow
    candidate = workflow.split("  candidate-conda:", 1)[1]
    assert 'sys.stdout.write("{sha256} {version}".format(**json.load(sys.stdin)))' in candidate
    assert 'echo "EXPECTED_CONDA_VERSION=$expected_version" >> "$GITHUB_ENV"' in candidate
    install = candidate.split("Build epcsaft-pse wheel and install with Conda Engine retained", 1)[1]
    run, channel = install.split('if [[ -n "$CONDA_RUN_ID" ]]; then', 1)[1].split("else", 1)
    assert '"epcsaft==${EXPECTED_CONDA_VERSION}"' in run
    assert "epcsaft_spec=$(python scripts/engine_pin.py engine-spec)" in channel
    assert '"$epcsaft_spec" pip' in channel


def test_publish_workflow_release_and_digest_gates() -> None:
    workflow = (ROOT / ".github/workflows/publish-pypi.yml").read_text(encoding="utf-8")
    inputs, jobs = workflow.split("\njobs:", 1)
    dry_run = inputs.split("      dry_run:", 1)[1]
    assert "type: boolean" in dry_run and "default: false" in dry_run
    build, publish = jobs.split("\n  publish:\n", 1)
    gate = "if: ${{ !(github.event_name == 'workflow_dispatch' && inputs.dry_run) }}"
    assert gate in build and publish.lstrip().startswith(gate)
    assert r'[[ "$TARGET_REF" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]' in build
    assert 'gh release view "$TARGET_REF" --repo "$GITHUB_REPOSITORY" --json tagName,isDraft' in build
    assert ".isDraft == false and .tagName == $tag" in build
    assert 'gh api "repos/$GITHUB_REPOSITORY/commits/refs/tags/$TARGET_REF" --jq .sha' in build
    assert build.index('test "$tag_commit" = "$(git rev-parse HEAD)"') < build.index("uv build")
    assert 'if [[ "$DRY_RUN" != true ]]; then\n            tag_args=(--tag "$TARGET_REF")' in build
    assert 'check-distributions dist "${tag_args[@]}"' in build
    digest = "$(cd dist && sha256sum -- * | sha256sum | cut -d' ' -f1)"
    assert f"dist_digest={digest}" in build
    assert "dist_digest: ${{ steps.check.outputs.dist_digest }}" in build
    assert "DIGEST: ${{ needs.build.outputs.dist_digest }}" in publish
    verify = publish.index(f'test "{digest}" = "$DIGEST"')
    assert publish.index("actions/download-artifact") < verify < publish.index("pypa/gh-action-pypi-publish")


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


def test_host_platforms_rejects_old_or_missing_glibc() -> None:
    assert engine_pin.host_platforms(sys_platform="linux", machine="x86_64", glibc=(2, 28)) == (
        "manylinux_2_28_x86_64",
    )
    assert engine_pin.host_platforms(sys_platform="linux", machine="x86_64", glibc=(2, 39)) == (
        "manylinux_2_28_x86_64",
        "manylinux_2_39_x86_64",
    )
    assert engine_pin.host_platforms(sys_platform="linux", machine="aarch64", glibc=(2, 28)) == (
        "manylinux_2_28_aarch64",
    )
    for arch in ("x86_64", "aarch64"):
        with pytest.raises(ValueError, match=r"older than 2\.28"):
            engine_pin.host_platforms(sys_platform="linux", machine=arch, glibc=(2, 27))
        with pytest.raises(ValueError, match="does not report GNU glibc"):
            engine_pin.host_platforms(sys_platform="linux", machine=arch, glibc=None)


def test_d1_complete_15_target_manifest_release_json_and_github_assets(tmp_path: Path) -> None:
    raw_platforms = (
        "manylinux_2_28_x86_64.manylinux2014_x86_64",
        "manylinux_2_28_aarch64",
        "win_amd64",
        "macosx_11_0_arm64",
        "macosx_10_15_x86_64",
    )
    assets_dir = tmp_path / "candidate"
    manifest: dict[str, dict[str, Any]] = {}
    built_wheels: dict[str, Path] = {}
    for plat in raw_platforms:
        for abi in engine_pin.ABIS:
            whl, entry = _make_engine_wheel(
                assets_dir, version="0.2.3", abi=abi, platform_tag=plat, write_sidecar=True
            )
            key = f"{entry['version']}/{entry['abi']}/{entry['platform']}"
            manifest[key] = entry
            built_wheels[key] = whl

    (assets_dir / "wheels.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    release_json = _make_d6_release_json(manifest, tag="v0.2.3")
    (assets_dir / "release.json").write_text(json.dumps(release_json, indent=2) + "\n", encoding="utf-8")

    gh_assets = []
    for p in sorted(assets_dir.iterdir()):
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        gh_assets.append({"name": p.name, "digest": f"sha256:{digest}"})
    github_release: dict[str, Any] = {
        "tagName": "v0.2.3",
        "isDraft": False,
        "targetCommitish": COMMIT,
        "assets": gh_assets,
    }

    validated = engine_pin.verify_manifest_release(
        manifest,
        release_json,
        complete=True,
        expected_tag="v0.2.3",
        peeled_commit=COMMIT,
        github_release=github_release,
        assets_dir=assets_dir,
    )
    assert len(validated) == 15

    # Dry-run draft release tag format emitted by Engine D6 release.yml
    dry_tag = f"dry-run-v0.2.3-{COMMIT}"
    dry_release_json = _make_d6_release_json(manifest, tag=dry_tag)
    (assets_dir / "release.json").write_text(json.dumps(dry_release_json, indent=2) + "\n", encoding="utf-8")
    dry_gh_assets = [
        {
            "name": p.name,
            "digest": f"sha256:{hashlib.sha256(p.read_bytes()).hexdigest()}",
        }
        for p in sorted(assets_dir.iterdir())
    ]
    dry_gh = {"tagName": dry_tag, "isDraft": True, "targetCommitish": COMMIT, "assets": dry_gh_assets}
    engine_pin.verify_manifest_release(
        manifest,
        dry_release_json,
        complete=True,
        expected_tag=dry_tag,
        github_release=dry_gh,
        assets_dir=assets_dir,
    )

    for sys_plat, mach, glibc, expected_plat in (
        ("linux", "x86_64", (2, 28), "manylinux_2_28_x86_64"),
        ("linux", "aarch64", (2, 28), "manylinux_2_28_aarch64"),
        ("win32", "AMD64", None, "win_amd64"),
        ("darwin", "arm64", None, "macosx_arm64"),
        ("darwin", "x86_64", None, "macosx_x86_64"),
    ):
        for py in engine_pin.PYTHONS:
            abi = f"cp{py.replace('.', '')}"
            row = engine_pin.select_target(
                validated, abi=py, sys_platform=sys_plat, machine=mach, glibc=glibc
            )
            expected_key = f"0.2.3/{abi}/{expected_plat}"
            assert row["key"] == expected_key
            checked = engine_pin.verify_wheel(
                built_wheels[expected_key],
                validated,
                expected_key=expected_key,
                release_json=release_json,
                expected_tag="v0.2.3",
                require_sidecar=True,
            )
            assert checked["sha256"] == row["sha256"]

    # Historical v0.2.2 3-field release.json list format remains valid for 3-wheel floor checks
    legacy_rel = _make_d6_release_json(
        {"0.2.3/cp313/win_amd64": manifest["0.2.3/cp313/win_amd64"]},
        tag="v0.2.3",
        include_d6_fields=False,
    )
    engine_pin.verify_wheel(
        built_wheels["0.2.3/cp313/win_amd64"],
        {"0.2.3/cp313/win_amd64": manifest["0.2.3/cp313/win_amd64"]},
        release_json=legacy_rel,
        expected_tag="v0.2.3",
        require_sidecar=True,
    )

    # Negative controls on release.json, GitHub release assets, peeled tag, and sidecar
    with pytest.raises(ValueError, match="non-empty list"):
        engine_pin.verify_wheel(
            built_wheels["0.2.3/cp313/win_amd64"],
            validated,
            release_json={"commit": COMMIT, "tag": "v0.2.3", "wheels": manifest},
        )

    bad_d6_field = deepcopy(release_json)
    bad_d6_field["wheels"][0]["platform"] = "win_amd64"
    first_wheel_key = min(manifest)
    with pytest.raises(ValueError, match="field platform"):
        engine_pin.verify_wheel(built_wheels[first_wheel_key], validated, release_json=bad_d6_field)

    with pytest.raises(ValueError, match="differs from expected tag"):
        engine_pin.verify_wheel(
            built_wheels["0.2.3/cp313/win_amd64"],
            validated,
            release_json=release_json,
            expected_tag="v0.2.2",
        )

    (assets_dir / "release.json").write_text(json.dumps(release_json, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be a draft"):
        engine_pin.verify_manifest_release(
            manifest,
            release_json,
            complete=True,
            expected_tag="v0.2.3",
            peeled_commit=COMMIT,
            github_release={**github_release, "isDraft": True},
        )

    with pytest.raises(ValueError, match="peeled git tag commit"):
        engine_pin.verify_manifest_release(
            manifest,
            release_json,
            complete=True,
            expected_tag="v0.2.3",
            peeled_commit="0" * 40,
            github_release=github_release,
        )

    tampered_gh = deepcopy(github_release)
    tampered_gh["assets"][0]["digest"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="GitHub asset digest"):
        engine_pin.verify_manifest_release(
            manifest,
            release_json,
            complete=True,
            expected_tag="v0.2.3",
            peeled_commit=COMMIT,
            github_release=tampered_gh,
            assets_dir=assets_dir,
        )

    win_whl = built_wheels["0.2.3/cp313/win_amd64"]
    win_sidecar = win_whl.with_name(f"{win_whl.name}.sha256")
    win_sidecar.write_text("0" * 64 + f"  {win_whl.name}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 sidecar"):
        engine_pin.verify_wheel(win_whl, validated, require_sidecar=True)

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

    with pytest.raises(ValueError, match="does not match expected target"):
        engine_pin.verify_wheel(whl_312, manifest, expected_key="0.2.2/cp313/manylinux_2_28_x86_64")

    with pytest.raises(ValueError, match="does not match expected target"):
        engine_pin.verify_wheel(whl_312, manifest, expected_key="0.2.2/cp312/win_amd64")
    assert whl_313.is_file() and whl_win.is_file()

    tampered_whl, _ = _make_engine_wheel(
        tmp_path / "tampered",
        abi="cp312",
        platform_tag="manylinux_2_28_x86_64",
        extra_payload=b"tampered-native-binary",
    )
    with pytest.raises(ValueError, match="SHA-256 digest mismatch"):
        engine_pin.verify_wheel(tampered_whl, manifest, expected_key="0.2.2/cp312/manylinux_2_28_x86_64")

    corrupted_record = tmp_path / "corrupted" / whl_312.name
    corrupted_record.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(whl_312) as src, ZipFile(corrupted_record, "w") as dst:
        for name in src.namelist():
            dst.writestr(name, b"altered" if name == "epcsaft/__init__.py" else src.read(name))
    with pytest.raises(ValueError, match="incorrect RECORD entry"):
        engine_pin.verify_wheel(corrupted_record, manifest, expected_key="0.2.2/cp312/manylinux_2_28_x86_64")

    renamed = tmp_path / "renamed" / whl_312.name.replace("cp312", "cp313")
    renamed.parent.mkdir(parents=True, exist_ok=True)
    renamed.write_bytes(whl_312.read_bytes())
    with pytest.raises(ValueError, match="METADATA|WHEEL tags"):
        engine_pin.wheel_identity(renamed)

    with pytest.raises(ValueError, match="missing macOS deployment target"):
        engine_pin.normalize_wheel_target("epcsaft-0.2.2-cp313-cp313-macosx_arm64.whl")
    with pytest.raises(ValueError, match="unsupported"):
        engine_pin.host_abi("3.11")
    with pytest.raises(ValueError, match="unsupported"):
        engine_pin.host_abi("3.15")

    _, future_entry = _make_engine_wheel(tmp_path / "future", version="0.3.0", abi="cp313")
    with pytest.raises(ValueError, match="outside pyproject.toml compatibility bounds"):
        engine_pin.validate_manifest({"0.3.0/cp313/manylinux_2_28_x86_64": future_entry})

    bad_release = _make_d6_release_json(manifest, tag="v0.2.2", commit="0" * 40)
    with pytest.raises(ValueError, match=r"release\.json commit"):
        engine_pin.verify_wheel(whl_312, manifest, release_json=bad_release)
    bad_release_sha = _make_d6_release_json(manifest, tag="v0.2.2")
    bad_release_sha["wheels"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match=r"release\.json entry"):
        engine_pin.verify_wheel(whl_312, manifest, release_json=bad_release_sha)


def test_conda_packages_and_conda_meta_verification(tmp_path: Path) -> None:
    subdir = tmp_path / "osx-arm64"
    records = _make_conda_subdir(subdir, platform="osx-arm64", version="0.2.3", revision=COMMIT)

    selected = engine_pin.verify_conda_packages(subdir, platform="osx-arm64", python_version="3.14")
    assert selected["filename"] == records[2]["filename"]
    assert selected["sha256"] == records[2]["sha256"]

    # Standalone release-mode Conda recipes record revision as v<version>
    rel_subdir = tmp_path / "win-64"
    _make_conda_subdir(rel_subdir, platform="win-64", version="0.2.2", revision="v0.2.2")
    all_win = engine_pin.verify_conda_packages(rel_subdir, platform="win-64")
    assert len(all_win["packages"]) == 3

    # Unexpected file in Conda artifact subdir rejected
    (subdir / "stray.conda").write_bytes(b"stray")
    with pytest.raises(ValueError, match="unexpected Conda artifact layout"):
        engine_pin.verify_conda_packages(subdir, platform="osx-arm64")
    (subdir / "stray.conda").unlink()

    # Tampered .conda archive rejected
    target_pkg = subdir / records[1]["filename"]
    orig_bytes = target_pkg.read_bytes()
    target_pkg.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Conda archive digest mismatch"):
        engine_pin.verify_conda_packages(subdir, platform="osx-arm64")
    target_pkg.write_bytes(orig_bytes)

    # Missing Python variant rejected
    (subdir / "packages.json").write_text(json.dumps(records[:2]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete or duplicate Conda Python variants"):
        engine_pin.verify_conda_packages(subdir, platform="osx-arm64")

    # Unsupported future version in Conda packages.json rejected
    future_dir = tmp_path / "linux-64-future"
    _make_conda_subdir(future_dir, platform="linux-64", version="0.3.0")
    with pytest.raises(ValueError, match="incompatible"):
        engine_pin.verify_conda_packages(future_dir, platform="linux-64")

    # verify-env Conda record helper rejects missing, empty, or mismatched sha256 and wrong subdir
    check_joint_install._verify_conda_meta_record(
        {"subdir": "osx-arm64", "sha256": records[0]["sha256"]},
        conda_platform="osx-arm64",
        conda_sha256=records[0]["sha256"],
    )
    with pytest.raises(AssertionError, match="conda package sha256"):
        check_joint_install._verify_conda_meta_record(
            {"subdir": "osx-arm64"},
            conda_platform="osx-arm64",
            conda_sha256=records[0]["sha256"],
        )
    with pytest.raises(AssertionError, match="conda package sha256"):
        check_joint_install._verify_conda_meta_record(
            {"subdir": "osx-arm64", "sha256": "0" * 64},
            conda_platform="osx-arm64",
            conda_sha256=records[0]["sha256"],
        )
    with pytest.raises(AssertionError, match="conda package subdir"):
        check_joint_install._verify_conda_meta_record(
            {"subdir": "linux-64", "sha256": records[0]["sha256"]},
            conda_platform="osx-arm64",
            conda_sha256=records[0]["sha256"],
        )


def test_engine_pin_cli_subcommands(tmp_path: Path) -> None:
    script = str(ROOT / "scripts" / "engine_pin.py")

    res_py = subprocess.run(
        [sys.executable, script, "resolve", "--python", "3.13", "--platform", "manylinux_2_39_x86_64"],
        check=True,
        capture_output=True,
        text=True,
    )
    res_abi = subprocess.run(
        [sys.executable, script, "resolve", "--abi", "cp313", "--platform", "manylinux_2_39_x86_64"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload_py = json.loads(res_py.stdout)
    assert payload_py == json.loads(res_abi.stdout)
    assert payload_py["wheels"][0]["wheel_path"] == (
        "build/engine-wheels/v0.2.2/epcsaft-0.2.2-cp313-cp313-manylinux_2_39_x86_64.whl"
    )

    res_src = subprocess.run(
        [sys.executable, script, "resolve", "--source-only"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(res_src.stdout)["wheels"] == []

    whl, entry = _make_engine_wheel(tmp_path / "cli", version="0.2.3", abi="cp314", platform_tag="win_amd64", write_sidecar=True)
    manifest = {"0.2.3/cp314/win_amd64": entry}
    manifest_path = tmp_path / "cli" / "wheels.json"
    rel_path = tmp_path / "cli" / "release.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    rel_path.write_text(json.dumps(_make_d6_release_json(manifest, tag="v0.2.3")), encoding="utf-8")

    subprocess.run(
        [sys.executable, script, "verify-manifest", "--manifest", str(manifest_path), "--release-json", str(rel_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            sys.executable,
            script,
            "verify-wheel",
            str(whl),
            "--manifest",
            str(manifest_path),
            "--target",
            "0.2.3/cp314/win_amd64",
            "--release-json",
            str(rel_path),
            "--expected-tag",
            "v0.2.3",
            "--require-sidecar",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    conda_dir = tmp_path / "conda-linux"
    conda_rows = _make_conda_subdir(conda_dir, platform="linux-64", version="0.2.3")
    res_conda = subprocess.run(
        [sys.executable, script, "verify-conda", str(conda_dir), "--platform", "linux-64", "--python", "3.12"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(res_conda.stdout)["sha256"] == conda_rows[0]["sha256"]


def test_wheel_idaes_extra_and_pep440_version_checks(tmp_path: Path) -> None:
    good_whl, _ = _make_engine_wheel(tmp_path / "post542", version="0.2.3")
    assert check_joint_install._wheel_supports_joint_idaes_extra(good_whl)

    paren_whl, _ = _make_engine_wheel(
        tmp_path / "paren_good",
        version="0.2.3",
        extra_metadata_lines=(
            "Provides-Extra: idaes",
            'Requires-Dist: idaes-pse (>=2.12.0,<3); extra == "idaes"',
            'Requires-Dist: pyomo (>=6.10.1,<7); extra == "idaes"',
        ),
    )
    assert check_joint_install._wheel_supports_joint_idaes_extra(paren_whl)

    for label, lines in (
        ("no_extra", ()),
        (
            "pre542_exact",
            (
                "Provides-Extra: idaes",
                'Requires-Dist: idaes-pse==2.12.0; extra == "idaes"',
                'Requires-Dist: pyomo==6.10.1; extra == "idaes"',
            ),
        ),
        (
            "pep566_parens_212",
            (
                "Provides-Extra: idaes",
                'Requires-Dist: idaes-pse (==2.12.0); extra == "idaes"',
                'Requires-Dist: pyomo (>=6.10.1,<7); extra == "idaes"',
            ),
        ),
        (
            "upper_below_213",
            (
                "Provides-Extra: idaes",
                'Requires-Dist: idaes-pse>=2.12.0,<2.13; extra == "idaes"',
                'Requires-Dist: pyomo>=6.10.1,<7; extra == "idaes"',
            ),
        ),
        (
            "pinned_pyomo_only",
            (
                "Provides-Extra: idaes",
                'Requires-Dist: idaes-pse>=2.12.0,<3; extra == "idaes"',
                'Requires-Dist: pyomo==6.10.1; extra == "idaes"',
            ),
        ),
    ):
        bad_whl, _ = _make_engine_wheel(tmp_path / label, version="0.2.2", extra_metadata_lines=lines)
        assert not check_joint_install._wheel_supports_joint_idaes_extra(bad_whl), label

    # Pre-#542 wheel is refused when allow_pre542_floor=False
    pre542_dir = tmp_path / "refuse_pre542"
    pre542_whl, pre542_entry = _make_engine_wheel(
        pre542_dir,
        version="0.2.2",
        abi="cp313",
        extra_metadata_lines=(
            "Provides-Extra: idaes",
            'Requires-Dist: idaes-pse (==2.12.0); extra == "idaes"',
            'Requires-Dist: pyomo==6.10.1; extra == "idaes"',
        ),
        write_sidecar=True,
    )
    manifest_path = pre542_dir / "wheels.json"
    manifest_path.write_text(json.dumps({"0.2.2/cp313/manylinux_2_28_x86_64": pre542_entry}), encoding="utf-8")
    dummy_pse = pre542_dir / "epcsaft_pse-0.3.0-py3-none-any.whl"
    dummy_pse.write_bytes(b"placeholder")
    assert pre542_whl.is_file()
    with pytest.raises(RuntimeError, match="post-#542"):
        check_joint_install.install_and_verify_wheel(
            python_version="3.13",
            pse_wheel=dummy_pse,
            manifest_path=manifest_path,
            wheels_dir=pre542_dir,
            platform_tag="manylinux_2_28_x86_64",
            require_sidecar=True,
            require_engine_idaes_extra=True,
            allow_pre542_floor=False,
        )

    # Pre-release, post-release, and dev versions evaluate cleanly under PEP 440
    check_joint_install._verify_installed_versions(
        {"epcsaft": "0.2.3rc1", "idaes-pse": "2.14.0.dev1", "pyomo": "6.10.1.post1"}
    )
    check_joint_install._verify_installed_versions(
        {"epcsaft": "0.2.2", "idaes-pse": "2.13.1rc2", "pyomo": "6.10.2rc1"}
    )
    for bad_versions in (
        {"epcsaft": "0.2.2", "idaes-pse": "2.13.0rc1", "pyomo": "6.10.1"},
        {"epcsaft": "0.2.2", "idaes-pse": "3.0.0rc1", "pyomo": "6.10.1"},
        {"epcsaft": "0.2.2", "idaes-pse": "2.13.0", "pyomo": "6.10.1rc1"},
        {"epcsaft": "0.2.2", "idaes-pse": "2.13.0", "pyomo": "7.0.0.dev0"},
    ):
        with pytest.raises(AssertionError, match="violates pyproject.toml"):
            check_joint_install._verify_installed_versions(bad_versions)


def test_optional_extras_uses_fetched_packets_even_when_bundled_subset_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("EPCSAFT_SOURCE_DIR", raising=False)
    monkeypatch.delenv("EPCSAFT_PACKETS_DIR", raising=False)
    bundled = tmp_path / "site-packages" / "epcsaft" / "data" / "packets"
    (bundled / "feos-gross-sadowski-2001" / "1").mkdir(parents=True)
    fetched = tmp_path / "repo" / "build" / "engine-wheels" / "v0.2.3"
    (fetched / "data" / "packets" / "held-2014-strategy2" / "1").mkdir(parents=True)

    check_optional_extras._configure_fetched_engine_source("0.2.3", repo_root=tmp_path / "repo")
    assert Path(sys.modules["os"].environ["EPCSAFT_SOURCE_DIR"]) == fetched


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

    def write_pair(*, include_tests_in_sdist: bool = False, bad_dep: bool = False) -> None:
        active_meta = (
            meta_bytes.replace(b"idaes-pse<3,>=2.13", b"idaes-pse==2.12.0") if bad_dep else meta_bytes
        )
        whl_files = {
            "epcsaft_pse/__init__.py": b"",
            f"{info}/METADATA": active_meta,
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
            "PKG-INFO": active_meta,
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
    check_joint_install.check_distributions(tmp_path, expected_tag=f"refs/tags/v{version}")
    for ref in ("", "main", COMMIT, f"dry-run-v{version}-test", "v9.9.9", f"v{version}-rc1"):
        with pytest.raises(ValueError, match="does not match pyproject.toml version"):
            check_joint_install.check_distributions(tmp_path, expected_tag=ref)

    write_pair(bad_dep=True)
    with pytest.raises(ValueError, match="core Requires-Dist"):
        check_joint_install.check_distributions(tmp_path)

    write_pair(include_tests_in_sdist=True)
    with pytest.raises(ValueError, match="top-level tests/ leaked"):
        check_joint_install.check_distributions(tmp_path)
