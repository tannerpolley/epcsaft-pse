"""Resolve and verify Engine release pins and D1 wheel manifests (VERSION/ABI/PLATFORM)."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import platform as host_platform
import re
import sys
import tomllib
from collections.abc import Mapping
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ABIS = ("cp312", "cp313", "cp314")
PLATFORMS = (
    "manylinux_2_28_x86_64",
    "manylinux_2_28_aarch64",
    "win_amd64",
    "macosx_arm64",
    "macosx_x86_64",
)
HISTORICAL = "manylinux_2_39_x86_64"
CONDA_PLATFORMS = ("linux-64", "win-64", "osx-arm64", "osx-64")
_WHEEL_RE = re.compile(r"epcsaft-(\d+\.\d+\.\d+)-(cp\d+)-\2-([a-z0-9_.]+)\.whl")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")


def parse_version(text: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", text.strip())
    if not match:
        raise ValueError(f"invalid semantic version: {text!r}")
    a, b, c = (int(part) for part in match.groups())
    return a, b, c


def declared_engine_specifiers(pyproject_path: Path = ROOT / "pyproject.toml") -> list[tuple[str, tuple[int, int, int]]]:
    project = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["project"]
    deps = [dep for dep in project["dependencies"] if re.match(r"^epcsaft(?![A-Za-z0-9_-])", dep)]
    if len(deps) != 1:
        raise ValueError(f"expected one epcsaft dependency in {pyproject_path}, found {deps}")
    raw_spec = deps[0].removeprefix("epcsaft").strip()
    if not raw_spec:
        raise ValueError("epcsaft dependency must declare explicit version bounds")
    clauses: list[tuple[str, tuple[int, int, int]]] = []
    for clause in raw_spec.split(","):
        match = re.fullmatch(r"(==|>=|<=|>|<)\s*(\d+\.\d+(?:\.\d+)?)", clause.strip())
        if not match:
            raise ValueError(f"unsupported epcsaft version clause: {clause!r}")
        op, ver_text = match.groups()
        parts = [int(p) for p in ver_text.split(".")]
        while len(parts) < 3:
            parts.append(0)
        clauses.append((op, (parts[0], parts[1], parts[2])))
    return clauses


def engine_version_compatible(version: str, pyproject_path: Path = ROOT / "pyproject.toml") -> bool:
    ver = parse_version(version)
    for op, bound in declared_engine_specifiers(pyproject_path):
        if op == "==" and ver != bound:
            return False
        if op == ">=" and ver < bound:
            return False
        if op == "<=" and ver > bound:
            return False
        if op == ">" and ver <= bound:
            return False
        if op == "<" and ver >= bound:
            return False
    return True


def normalize_wheel_target(wheel_name: str, tags: list[str] | None = None) -> dict[str, Any]:
    """Normalize an Engine wheel filename and WHEEL tags to D1's VERSION/ABI/PLATFORM identity."""
    match = _WHEEL_RE.fullmatch(wheel_name)
    if not match:
        raise ValueError(f"invalid Engine wheel filename: {wheel_name}")
    version, abi, targets = match.groups()
    expected_tags = sorted(f"{abi}-{abi}-{t}" for t in targets.split("."))
    if len(set(expected_tags)) != len(expected_tags):
        raise ValueError(f"duplicate platform tags in {wheel_name}")
    if tags is None:
        checked_tags = expected_tags
    else:
        checked_tags = sorted(tags)
        if len(set(tags)) != len(tags) or checked_tags != expected_tags:
            raise ValueError(f"WHEEL tags differ from {wheel_name}: {tags}")
    platforms = {re.sub(r"^macosx_\d+_\d+_", "macosx_", t) for t in targets.split(".")}
    for floor in platforms.intersection(PLATFORMS):
        if floor.startswith("manylinux_2_28_"):
            arch = floor.removeprefix("manylinux_2_28_")
            aliases = {f"manylinux_2_{minor}_{arch}" for minor in range(5, 28)}
            aliases.add(f"manylinux2014_{arch}")
            if arch == "x86_64":
                aliases.update({"manylinux1_x86_64", "manylinux2010_x86_64"})
            platforms -= aliases
    if len(platforms) != 1 or abi not in ABIS or not platforms <= {*PLATFORMS, HISTORICAL}:
        raise ValueError(f"unsupported or mixed target: {wheel_name}")
    platform = platforms.pop()
    if platform.startswith("macosx") and platform in targets.split("."):
        raise ValueError(f"missing macOS deployment target: {wheel_name}")
    key = f"{version}/{abi}/{platform}"
    return {
        "key": key,
        "version": version,
        "abi": abi,
        "platform": platform,
        "wheel": wheel_name,
        "tags": checked_tags,
    }


def _record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _verify_record(archive: ZipFile) -> None:
    names = [name for name in archive.namelist() if not name.endswith("/")]
    records = [name for name in names if name.endswith(".dist-info/RECORD")]
    if len(records) != 1:
        raise ValueError("expected one .dist-info/RECORD member")
    record = records[0]
    rows = list(csv.reader(archive.read(record).decode("utf-8").splitlines()))
    if sorted(row[0] for row in rows) != sorted(names) or len(names) != len(set(names)):
        raise ValueError("duplicate or missing wheel RECORD members")
    for path, digest, size in rows:
        if path == record and not (digest or size):
            continue
        if "\\" in path or ":" in path or ".." in PurePosixPath(path).parts or path.startswith("/"):
            raise ValueError(f"invalid RECORD path: {path}")
        data = archive.read(path)
        if (digest, size) != (_record_hash(data), str(len(data))):
            raise ValueError(f"incorrect RECORD entry for {path}")


def wheel_identity(wheel_path: Path) -> dict[str, Any]:
    """Inspect a wheel archive's METADATA, WHEEL tags, RECORD hashes, and file SHA-256."""
    if not wheel_path.is_file():
        raise FileNotFoundError(wheel_path)
    prelim = normalize_wheel_target(wheel_path.name)
    version = prelim["version"]
    info = f"epcsaft-{version}.dist-info"
    with ZipFile(wheel_path) as archive:
        _verify_record(archive)
        metadata = BytesParser().parsebytes(archive.read(f"{info}/METADATA"))
        if metadata.get_all("Name") != ["epcsaft"] or metadata.get_all("Version") != [version]:
            raise ValueError(f"METADATA differs from {wheel_path.name}")
        tags = BytesParser().parsebytes(archive.read(f"{info}/WHEEL")).get_all("Tag", [])
    target = normalize_wheel_target(wheel_path.name, tags)
    with wheel_path.open("rb") as stream:
        target["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    return target


def validate_manifest(
    records: Mapping[str, Any],
    *,
    complete: bool = False,
    check_compatibility: bool = True,
    pyproject_path: Path = ROOT / "pyproject.toml",
) -> dict[str, dict[str, Any]]:
    """Validate a D1 wheel manifest keyed by VERSION/ABI/PLATFORM."""
    if not isinstance(records, Mapping) or not records:
        raise ValueError("expected a non-empty D1 wheel manifest")
    validated: dict[str, dict[str, Any]] = {}
    for key, raw in records.items():
        if not isinstance(raw, Mapping):
            raise TypeError(f"manifest entry {key!r} must be an object")
        wheel_name = raw.get("wheel")
        tags = raw.get("tags")
        sha256 = raw.get("sha256")
        if not isinstance(wheel_name, str) or not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError(f"manifest entry {key!r} is missing wheel or tags")
        if not isinstance(sha256, str) or not _SHA256_RE.fullmatch(sha256):
            raise ValueError(f"manifest entry {key!r} has invalid sha256: {sha256!r}")
        normalized = normalize_wheel_target(wheel_name, tags)
        if key != normalized["key"]:
            raise ValueError(f"manifest key {key!r} does not match wheel identity {normalized['key']!r}")
        for field in ("version", "abi", "platform"):
            if raw.get(field) != normalized[field]:
                raise ValueError(
                    f"manifest entry {key!r} field {field}={raw.get(field)!r} differs from {normalized[field]!r}"
                )
        commit = raw.get("commit")
        if commit is not None and (not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit)):
            raise ValueError(f"manifest entry {key!r} has invalid commit: {commit!r}")
        entry = dict(raw)
        entry["tags"] = normalized["tags"]
        validated[key] = entry

    identities = {(row["version"], row.get("commit")) for row in validated.values()}
    if len(identities) != 1:
        raise ValueError(f"mixed wheel versions or source commits in manifest: {sorted(map(str, identities))}")
    version = next(iter(validated.values()))["version"]
    if check_compatibility and not engine_version_compatible(version, pyproject_path):
        raise ValueError(f"Engine version {version} is outside pyproject.toml compatibility bounds")
    if complete:
        required = {f"{version}/{abi}/{platform}" for abi in ABIS for platform in PLATFORMS}
        if set(validated) != required:
            missing = sorted(required - set(validated))
            extra = sorted(set(validated) - required)
            raise ValueError(f"incomplete 15-wheel matrix: missing={missing}, unexpected={extra}")
    return validated


def load_pin(
    pin_path: Path = ROOT / "engine-pin.json",
    pyproject_path: Path = ROOT / "pyproject.toml",
) -> dict[str, Any]:
    """Load and validate engine-pin.json against pyproject.toml and the D1 manifest contract."""
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    releases = pin.get("releases")
    if not isinstance(releases, dict) or not releases:
        raise ValueError("engine-pin.json must contain a non-empty releases mapping")
    for version, release in releases.items():
        parse_version(version)
        if release.get("tag") != f"v{version}":
            raise ValueError(f"release {version} tag must be v{version}, found {release.get('tag')!r}")
        commit = release.get("commit")
        if not isinstance(commit, str) or not _COMMIT_RE.fullmatch(commit):
            raise ValueError(f"release {version} has invalid commit: {commit!r}")
        wheels = validate_manifest(release.get("wheels"), check_compatibility=True, pyproject_path=pyproject_path)
        for key, row in wheels.items():
            if row["version"] != version or row.get("commit") != commit:
                raise ValueError(f"release {version} entry {key} disagrees with release version or commit")
    for pointer in ("floor", "current"):
        target_ver = pin.get(pointer)
        if target_ver not in releases:
            raise ValueError(f"engine-pin.json {pointer}={target_ver!r} is not in releases")
    if parse_version(pin["floor"]) > parse_version(pin["current"]):
        raise ValueError("engine-pin.json floor cannot exceed current")

    replay = pin.get("historical_replay")
    if not isinstance(replay, dict):
        raise TypeError("engine-pin.json must retain historical_replay")
    replay_ver = replay.get("version")
    replay_key = replay.get("key")
    if replay_ver not in releases or replay_key not in releases[replay_ver]["wheels"]:
        raise ValueError("historical_replay must point to a pinned release wheel")
    pinned_wheel = releases[replay_ver]["wheels"][replay_key]
    if (
        replay.get("tag"),
        replay.get("commit"),
        replay.get("abi"),
        replay.get("platform"),
        replay.get("wheel"),
        replay.get("sha256"),
    ) != (
        releases[replay_ver]["tag"],
        releases[replay_ver]["commit"],
        pinned_wheel["abi"],
        pinned_wheel["platform"],
        pinned_wheel["wheel"],
        pinned_wheel["sha256"],
    ):
        raise ValueError("historical_replay disagrees with its release wheel record")
    asl_sha = replay.get("asl_library_sha256")
    if not isinstance(asl_sha, str) or not _SHA256_RE.fullmatch(asl_sha):
        raise ValueError("historical_replay has invalid asl_library_sha256")
    return pin


def host_abi(spec: str | None = None) -> str:
    if spec is None or spec == "":
        abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    elif spec.startswith("cp"):
        abi = spec
    else:
        match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?", spec.strip())
        if not match:
            raise ValueError(f"invalid Python or ABI selector: {spec!r}")
        abi = f"cp{match.group(1)}{match.group(2)}"
    if abi not in ABIS:
        raise ValueError(f"unsupported CPython ABI {abi!r}; expected one of {ABIS}")
    return abi


def _detect_glibc() -> tuple[int, int] | None:
    if hasattr(os, "confstr"):
        try:
            raw = os.confstr("CS_GNU_LIBC_VERSION")
        except (ValueError, OSError):
            raw = None
        if raw:
            match = re.search(r"(\d+)\.(\d+)", raw)
            if match:
                return int(match.group(1)), int(match.group(2))
    ver, num = host_platform.libc_ver()
    if ver == "glibc" and num:
        match = re.match(r"(\d+)\.(\d+)", num)
        if match:
            return int(match.group(1)), int(match.group(2))
    return None


def host_platforms(
    *,
    sys_platform: str | None = None,
    machine: str | None = None,
    glibc: tuple[int, int] | None = None,
) -> tuple[str, ...]:
    os_name = sys.platform if sys_platform is None else sys_platform
    arch = (host_platform.machine() if machine is None else machine).lower()
    if os_name.startswith("linux"):
        detected_glibc = _detect_glibc() if glibc is None else glibc
        if arch in {"x86_64", "amd64"}:
            if detected_glibc is not None and detected_glibc < (2, 28):
                raise ValueError(f"Linux glibc {detected_glibc[0]}.{detected_glibc[1]} is older than 2.28")
            if detected_glibc is None or detected_glibc >= (2, 39):
                return ("manylinux_2_28_x86_64", HISTORICAL)
            return ("manylinux_2_28_x86_64",)
        if arch in {"aarch64", "arm64"}:
            if detected_glibc is not None and detected_glibc < (2, 28):
                raise ValueError(f"Linux glibc {detected_glibc[0]}.{detected_glibc[1]} is older than 2.28")
            return ("manylinux_2_28_aarch64",)
    elif os_name in {"win32", "cygwin", "msys"}:
        if arch in {"amd64", "x86_64"}:
            return ("win_amd64",)
    elif os_name == "darwin":
        if arch in {"arm64", "aarch64"}:
            return ("macosx_arm64",)
        if arch == "x86_64":
            return ("macosx_x86_64",)
    raise ValueError(f"unsupported host platform ({os_name!r}, {arch!r})")


def select_target(
    manifest: Mapping[str, Any],
    *,
    abi: str | None = None,
    platform_tag: str | None = None,
    sys_platform: str | None = None,
    machine: str | None = None,
    glibc: tuple[int, int] | None = None,
    pyproject_path: Path = ROOT / "pyproject.toml",
) -> dict[str, Any]:
    validated = validate_manifest(manifest, pyproject_path=pyproject_path)
    version = next(iter(validated.values()))["version"]
    resolved_abi = host_abi(abi)
    candidates = (
        (platform_tag,)
        if platform_tag
        else host_platforms(sys_platform=sys_platform, machine=machine, glibc=glibc)
    )
    tried = [f"{version}/{resolved_abi}/{plat}" for plat in candidates]
    for key in tried:
        if key in validated:
            row = dict(validated[key])
            row["key"] = key
            return row
    raise LookupError(f"no wheel in manifest for {', '.join(tried)}; available: {sorted(validated)}")


def verify_release_metadata(
    release_json: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    expected_commit: str | None = None,
) -> None:
    commit = expected_commit or record.get("commit")
    if commit is not None and release_json.get("commit") != commit:
        raise ValueError(f"release.json commit {release_json.get('commit')!r} differs from {commit!r}")
    wheels = release_json.get("wheels")
    key = f"{record['version']}/{record['abi']}/{record['platform']}"
    if isinstance(wheels, Mapping):
        if key not in wheels:
            raise ValueError(f"release.json missing wheel target {key}")
        entry = wheels[key]
        if (entry.get("wheel"), entry.get("sha256"), sorted(entry.get("tags", []))) != (
            record["wheel"],
            record["sha256"],
            sorted(record["tags"]),
        ):
            raise ValueError(f"release.json entry for {key} differs from expected record")
        return
    if isinstance(wheels, list):
        matches = [row for row in wheels if isinstance(row, Mapping) and row.get("wheel") == record["wheel"]]
        if len(matches) != 1:
            raise ValueError(f"release.json missing unique wheel entry for {record['wheel']}")
        entry = matches[0]
        if entry.get("sha256") != record["sha256"] or sorted(entry.get("tags", [])) != sorted(record["tags"]):
            raise ValueError(f"release.json entry for {record['wheel']} differs from expected record")
        return
    raise ValueError("release.json has no valid wheels inventory")


def verify_wheel(
    wheel_path: Path,
    manifest: Mapping[str, Any],
    *,
    expected_key: str | None = None,
    release_json: Mapping[str, Any] | None = None,
    pyproject_path: Path = ROOT / "pyproject.toml",
) -> dict[str, Any]:
    validated = validate_manifest(manifest, pyproject_path=pyproject_path)
    actual = wheel_identity(wheel_path)
    if expected_key is not None and actual["key"] != expected_key:
        raise ValueError(f"wheel target {actual['key']} does not match expected target {expected_key}")
    if actual["key"] not in validated:
        raise ValueError(f"wheel target {actual['key']} is absent from manifest")
    expected = validated[actual["key"]]
    if actual["wheel"] != expected["wheel"] or actual["tags"] != expected["tags"]:
        raise ValueError(f"wheel metadata for {wheel_path.name} differs from manifest entry {actual['key']}")
    if actual["sha256"] != expected["sha256"]:
        raise ValueError(
            f"SHA-256 digest mismatch for {wheel_path.name}: got {actual['sha256']}, expected {expected['sha256']}"
        )
    if release_json is not None:
        verify_release_metadata(release_json, expected)
    result = dict(expected)
    result["key"] = actual["key"]
    return result


def resolve_release(pin: Mapping[str, Any], selector: str = "current") -> tuple[str, dict[str, Any]]:
    releases = pin["releases"]
    if selector in {"current", "floor"}:
        version = pin[selector]
        return version, releases[version]
    if selector == "replay":
        version = pin["historical_replay"]["version"]
        return version, releases[version]
    version = selector.removeprefix("v")
    if version not in releases:
        raise KeyError(f"Engine release {selector!r} is not in engine-pin.json (pinned: {sorted(releases)})")
    return version, releases[version]


def _cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("verify-manifest", help="validate engine-pin.json or a D1 wheels.json manifest")
    p_manifest.add_argument("--pin", type=Path, default=ROOT / "engine-pin.json")
    p_manifest.add_argument("--manifest", type=Path, help="external D1 wheels.json manifest")
    p_manifest.add_argument("--complete", action="store_true", help="require all 15 public wheel targets")

    p_resolve = sub.add_parser("resolve", help="resolve a release or candidate target record")
    p_resolve.add_argument("--pin", type=Path, default=ROOT / "engine-pin.json")
    p_resolve.add_argument("--release", default="current", help="current, floor, replay, or version/tag")
    p_resolve.add_argument("--manifest", type=Path, help="external D1 wheels.json manifest")
    p_resolve.add_argument("--abi", help="CPython ABI or version (cp312, 3.12, ...)")
    p_resolve.add_argument("--platform", help="normalized D1 platform")
    p_resolve.add_argument("--all-abis", action="store_true", help="resolve all ABIs available for the platform")
    p_resolve.add_argument("--source-only", action="store_true", help="resolve release tag and commit without a wheel")

    p_verify = sub.add_parser("verify-wheel", help="verify a wheel file against the pin or D1 manifest")
    p_verify.add_argument("wheel", type=Path)
    p_verify.add_argument("--pin", type=Path, default=ROOT / "engine-pin.json")
    p_verify.add_argument("--release", default="current")
    p_verify.add_argument("--manifest", type=Path)
    p_verify.add_argument("--target", help="required VERSION/ABI/PLATFORM key")
    p_verify.add_argument("--release-json", type=Path, help="release.json sidecar to cross-check")

    args = parser.parse_args()
    if args.command == "verify-manifest":
        if args.manifest is not None:
            records = validate_manifest(json.loads(args.manifest.read_text(encoding="utf-8")), complete=args.complete)
            print(f"Verified D1 manifest {args.manifest} ({len(records)} targets)")
        else:
            pin = load_pin(args.pin)
            if args.complete:
                for ver, rel in pin["releases"].items():
                    validate_manifest(rel["wheels"], complete=True)
                    print(f"Verified complete 15-wheel release {ver}")
            else:
                print(f"Verified {args.pin} (releases: {', '.join(sorted(pin['releases']))})")
        return 0

    if args.command == "resolve":
        if args.manifest is not None:
            manifest = validate_manifest(json.loads(args.manifest.read_text(encoding="utf-8")))
            sample = next(iter(manifest.values()))
            version = sample["version"]
            tag = f"v{version}"
            commit = sample.get("commit", "")
            repo = "tannerpolley/epcsaft"
        else:
            pin = load_pin(args.pin)
            repo = pin["repository"]
            version, rel = resolve_release(pin, args.release)
            tag = rel["tag"]
            commit = rel["commit"]
            manifest = rel["wheels"]
            if args.release == "replay" and not args.abi and not args.platform and not args.all_abis:
                args.abi = pin["historical_replay"]["abi"]
                args.platform = pin["historical_replay"]["platform"]

        wheel_dir = f"build/engine-wheels/{tag}"
        if args.source_only:
            payload: dict[str, Any] = {
                "repository": repo,
                "version": version,
                "tag": tag,
                "commit": commit,
                "wheel_dir": wheel_dir,
                "wheels": [],
            }
            print(json.dumps(payload))
            return 0

        abis = list(ABIS) if args.all_abis else [host_abi(args.abi)]
        selected = []
        for abi in abis:
            row = select_target(manifest, abi=abi, platform_tag=args.platform)
            row["wheel_path"] = f"{wheel_dir}/{row['wheel']}"
            selected.append(row)
        payload = {
            "repository": repo,
            "version": version,
            "tag": tag,
            "commit": commit,
            "wheel_dir": wheel_dir,
            "wheels": selected,
        }
        print(json.dumps(payload))
        return 0

    if args.command == "verify-wheel":
        if args.manifest is not None:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        else:
            pin = load_pin(args.pin)
            _, rel = resolve_release(pin, args.release)
            manifest = rel["wheels"]
        rel_json = (
            json.loads(args.release_json.read_text(encoding="utf-8")) if args.release_json is not None else None
        )
        checked = verify_wheel(args.wheel, manifest, expected_key=args.target, release_json=rel_json)
        print(f"Verified {args.wheel.name} ({checked['key']}, sha256={checked['sha256']})")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
