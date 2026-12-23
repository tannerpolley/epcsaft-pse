"""Resolve and verify Engine release pins, D1 wheel manifests, and D5/D6 Conda packages."""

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
from collections.abc import Mapping, Sequence
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
from typing import Any
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ABIS = ("cp312", "cp313", "cp314")
PYTHONS = ("3.12", "3.13", "3.14")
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
_PEP440_RE = re.compile(
    r"^\s*v?(?:(?P<epoch>\d+)!)?"
    r"(?P<release>\d+(?:\.\d+)*)"
    r"(?:[-_.]?(?P<pre_l>a|alpha|b|beta|c|rc|pre|preview)[-_.]?(?P<pre_n>\d+)?)?"
    r"(?:(?:-(?P<post_n1>\d+))|(?:[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?))?"
    r"(?:[-_.]?dev[-_.]?(?P<dev_n>\d+)?)?"
    r"(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?\s*$",
    re.IGNORECASE,
)
_PRE_MAP = {
    "a": "a",
    "alpha": "a",
    "b": "b",
    "beta": "b",
    "c": "rc",
    "rc": "rc",
    "pre": "rc",
    "preview": "rc",
}
_REQ_RE = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)\s*(.*?)\s*$")
_CLAUSE_RE = re.compile(r"^(==|!=|>=|<=|>|<|~=)\s*([^\s,()]+)$")


class _AutoGlibc:
    pass


_AUTO_GLIBC = _AutoGlibc()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_version(text: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", text.strip())
    if not match:
        raise ValueError(f"invalid semantic version: {text!r}")
    a, b, c = (int(part) for part in match.groups())
    return a, b, c


def _parse_pep440(text: str) -> dict[str, Any]:
    match = _PEP440_RE.fullmatch(text)
    if not match:
        raise ValueError(f"invalid PEP 440 version: {text!r}")
    epoch = int(match.group("epoch") or 0)
    raw_release = tuple(int(p) for p in match.group("release").split("."))
    trimmed = list(raw_release)
    while len(trimmed) > 1 and trimmed[-1] == 0:
        trimmed.pop()
    release = tuple(trimmed)

    pre: tuple[str, int] | None = None
    if match.group("pre_l") is not None:
        pre = (_PRE_MAP[match.group("pre_l").lower()], int(match.group("pre_n") or 0))

    post: int | None = None
    if match.group("post_n1") is not None:
        post = int(match.group("post_n1"))
    elif match.group("post_l") is not None:
        post = int(match.group("post_n2") or 0)

    dev: int | None = None
    if "dev" in text.lower().split("+")[0] and (
        match.group("dev_n") is not None or re.search(r"[-_.]?dev(?:\+|$|\s)", text, re.IGNORECASE)
    ):
        dev = int(match.group("dev_n") or 0)

    # PEP 440 ordering key: pure dev < pre (with optional post/dev) < final < post (with optional dev).
    if pre is None and post is None and dev is not None:
        stage: tuple[Any, ...] = (-2, "", -1, -1, dev)
    elif pre is not None:
        post_rank = (-1, -1) if post is None else (0, post)
        dev_rank = (0, dev) if dev is not None else (1, 0)
        stage = (-1, pre[0], pre[1], post_rank, dev_rank)
    elif post is None:
        stage = (0,)
    else:
        dev_rank = (0, dev) if dev is not None else (1, 0)
        stage = (1, post, dev_rank)

    return {
        "epoch": epoch,
        "raw_release": raw_release,
        "release": release,
        "pre": pre,
        "post": post,
        "dev": dev,
        "key": (epoch, release, stage),
    }


def normalize_package_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip()).lower()


def parse_requirement(raw: str) -> tuple[str, tuple[tuple[str, str], ...], str | None]:
    """Parse a PEP 508 / PEP 566 requirement string into (normalized_name, clauses, marker)."""
    req_part, sep, marker_part = raw.partition(";")
    marker = marker_part.strip() if sep else None
    if sep and not marker:
        raise ValueError(f"empty environment marker in requirement: {raw!r}")
    match = _REQ_RE.fullmatch(req_part)
    if not match:
        raise ValueError(f"invalid requirement syntax: {raw!r}")
    name, spec_part = match.groups()
    spec_part = spec_part.strip()
    if spec_part.startswith("("):
        if not spec_part.endswith(")"):
            raise ValueError(f"unbalanced parentheses in requirement: {raw!r}")
        spec_part = spec_part[1:-1].strip()
    elif ")" in spec_part:
        raise ValueError(f"unexpected parenthesis in requirement: {raw!r}")

    clauses: list[tuple[str, str]] = []
    if spec_part:
        for item in spec_part.split(","):
            cm = _CLAUSE_RE.fullmatch(item.strip())
            if not cm:
                raise ValueError(f"unsupported version clause {item!r} in {raw!r}")
            op, ver_str = cm.groups()
            _parse_pep440(ver_str)
            clauses.append((op, ver_str))
    return normalize_package_name(name), tuple(sorted(clauses)), marker


def version_satisfies(version: str, clauses: Sequence[tuple[str, str]]) -> bool:
    """Evaluate PEP 440 version clauses (including pre-release/post/dev versions)."""
    ver = _parse_pep440(version)
    for op, bound_text in clauses:
        bound = _parse_pep440(bound_text)
        if op == "==":
            if ver["key"] != bound["key"]:
                return False
        elif op == "!=":
            if ver["key"] == bound["key"]:
                return False
        elif op == ">=":
            if ver["key"] < bound["key"]:
                return False
        elif op == "<=":
            if ver["key"] > bound["key"]:
                return False
        elif op == "<":
            if ver["key"] >= bound["key"]:
                return False
            # PEP 440: <V excludes pre/dev releases of V unless V itself is a pre/dev release.
            if (
                bound["pre"] is None
                and bound["dev"] is None
                and bound["post"] is None
                and ver["epoch"] == bound["epoch"]
                and ver["release"] == bound["release"]
            ):
                return False
        elif op == ">":
            if ver["key"] <= bound["key"]:
                return False
            # PEP 440: >V excludes post-releases of V unless V itself is a post-release.
            if (
                bound["post"] is None
                and ver["epoch"] == bound["epoch"]
                and ver["release"] == bound["release"]
                and ver["post"] is not None
            ):
                return False
        elif op == "~=":
            if len(bound["raw_release"]) < 2:
                raise ValueError(f"compatible release ~= requires at least two segments: {bound_text!r}")
            upper_parts = list(bound["raw_release"][:-1])
            upper_parts[-1] += 1
            upper = f"{bound['epoch']}!{'.'.join(map(str, upper_parts))}" if bound["epoch"] else ".".join(map(str, upper_parts))
            if not version_satisfies(version, ((">=", bound_text), ("<", upper))):
                return False
        else:
            raise ValueError(f"unsupported version operator: {op!r}")
    return True


def declared_dependencies(
    pyproject_path: Path = ROOT / "pyproject.toml",
) -> dict[str, tuple[tuple[str, str], ...]]:
    project = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))["project"]
    resolved: dict[str, tuple[tuple[str, str], ...]] = {}
    for dep in project["dependencies"]:
        name, clauses, marker = parse_requirement(dep)
        if marker is not None:
            raise ValueError(f"unexpected marker on core dependency {dep!r}")
        if not clauses:
            raise ValueError(f"core dependency {dep!r} must declare explicit version bounds")
        if name in resolved:
            raise ValueError(f"duplicate core dependency {name!r} in {pyproject_path}")
        resolved[name] = clauses
    return resolved


def _engine_clauses(pyproject_path: Path) -> tuple[tuple[str, str], ...]:
    deps = declared_dependencies(pyproject_path)
    if "epcsaft" not in deps:
        raise ValueError(f"missing epcsaft dependency in {pyproject_path}")
    return deps["epcsaft"]


def declared_engine_requirement(pyproject_path: Path = ROOT / "pyproject.toml") -> str:
    """Render the validated core requirement with lower bounds first."""
    clauses = sorted(_engine_clauses(pyproject_path), key=lambda clause: clause[0].startswith("<"))
    return "epcsaft" + ",".join(op + bound for op, bound in clauses)


def engine_version_compatible(version: str, pyproject_path: Path = ROOT / "pyproject.toml") -> bool:
    parse_version(version)
    return version_satisfies(version, _engine_clauses(pyproject_path))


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
    target["sha256"] = _file_sha256(wheel_path)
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
    glibc: tuple[int, int] | None | _AutoGlibc = _AUTO_GLIBC,
) -> tuple[str, ...]:
    os_name = sys.platform if sys_platform is None else sys_platform
    arch = (host_platform.machine() if machine is None else machine).lower()
    if os_name.startswith("linux"):
        detected_glibc = _detect_glibc() if isinstance(glibc, _AutoGlibc) else glibc
        if arch in {"x86_64", "amd64", "aarch64", "arm64"}:
            if detected_glibc is None:
                raise ValueError("Linux host does not report GNU glibc; manylinux wheels require glibc >= 2.28")
            if detected_glibc < (2, 28):
                raise ValueError(f"Linux glibc {detected_glibc[0]}.{detected_glibc[1]} is older than 2.28")
            if arch in {"x86_64", "amd64"}:
                if detected_glibc >= (2, 39):
                    return ("manylinux_2_28_x86_64", HISTORICAL)
                return ("manylinux_2_28_x86_64",)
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
    glibc: tuple[int, int] | None | _AutoGlibc = _AUTO_GLIBC,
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


def verify_sha256_sidecar(
    wheel_path: Path,
    expected_sha256: str,
    sidecar_path: Path | None = None,
) -> Path:
    path = sidecar_path if sidecar_path is not None else wheel_path.with_name(f"{wheel_path.name}.sha256")
    if not path.is_file():
        raise FileNotFoundError(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    expected_line = f"{expected_sha256}  {wheel_path.name}"
    if lines != [expected_line]:
        raise ValueError(f"SHA-256 sidecar {path} disagrees with {expected_line!r}: {lines!r}")
    return path


def verify_release_metadata(
    release_json: Mapping[str, Any],
    record: Mapping[str, Any],
    *,
    expected_commit: str | None = None,
    expected_tag: str | None = None,
    require_d6_fields: bool = False,
) -> None:
    rel_commit = release_json.get("commit")
    if not isinstance(rel_commit, str) or not _COMMIT_RE.fullmatch(rel_commit):
        raise ValueError(f"release.json has invalid commit: {rel_commit!r}")
    commit = expected_commit or record.get("commit")
    if commit is not None and rel_commit != commit:
        raise ValueError(f"release.json commit {rel_commit!r} differs from {commit!r}")

    rel_tag = release_json.get("tag")
    valid_tags = {f"v{record['version']}", f"dry-run-v{record['version']}-{rel_commit}"}
    if not isinstance(rel_tag, str) or rel_tag not in valid_tags:
        raise ValueError(
            f"release.json tag {rel_tag!r} does not match version {record['version']!r} and commit {rel_commit!r}"
        )
    if expected_tag is not None and rel_tag != expected_tag:
        raise ValueError(f"release.json tag {rel_tag!r} differs from expected tag {expected_tag!r}")

    wheels = release_json.get("wheels")
    if not isinstance(wheels, list) or not wheels:
        raise ValueError("release.json wheels inventory must be a non-empty list")

    seen_names: set[str] = set()
    for row in wheels:
        if not isinstance(row, Mapping) or not isinstance(row.get("wheel"), str):
            raise TypeError("release.json wheels list contains an invalid entry")
        if row["wheel"] in seen_names:
            raise ValueError(f"release.json has duplicate wheel entry {row['wheel']!r}")
        seen_names.add(row["wheel"])

    matches = [row for row in wheels if row["wheel"] == record["wheel"]]
    if len(matches) != 1:
        raise ValueError(f"release.json missing unique wheel entry for {record['wheel']}")
    entry = matches[0]
    tags = entry.get("tags")
    if (
        entry.get("sha256") != record["sha256"]
        or not isinstance(tags, list)
        or not all(isinstance(t, str) for t in tags)
        or sorted(tags) != sorted(record["tags"])
    ):
        raise ValueError(f"release.json entry for {record['wheel']} differs from expected record")

    normalized = normalize_wheel_target(entry["wheel"], tags)
    if (normalized["version"], normalized["abi"], normalized["platform"]) != (
        record["version"],
        record["abi"],
        record["platform"],
    ):
        raise ValueError(f"release.json entry {record['wheel']} does not normalize to expected target")

    has_d6_fields = require_d6_fields or any(
        any(field in row for field in ("version", "abi", "platform")) for row in wheels
    )
    if has_d6_fields:
        for field in ("version", "abi", "platform"):
            if entry.get(field) != record[field]:
                raise ValueError(
                    f"release.json entry {record['wheel']} field {field}={entry.get(field)!r} "
                    f"differs from {record[field]!r}"
                )


def verify_manifest_release(
    manifest: Mapping[str, Any],
    release_json: Mapping[str, Any],
    *,
    complete: bool = False,
    expected_tag: str | None = None,
    peeled_commit: str | None = None,
    github_release: Mapping[str, Any] | None = None,
    assets_dir: Path | None = None,
    pyproject_path: Path = ROOT / "pyproject.toml",
) -> dict[str, dict[str, Any]]:
    """Cross-check a D1 wheels.json manifest against release.json, GitHub release assets, and peeled tag."""
    validated = validate_manifest(manifest, complete=complete, pyproject_path=pyproject_path)
    wheels_list = release_json.get("wheels")
    if not isinstance(wheels_list, list) or len(wheels_list) != len(validated):
        raise ValueError(
            f"release.json wheel count ({len(wheels_list) if isinstance(wheels_list, list) else 'invalid'}) "
            f"differs from manifest ({len(validated)})"
        )
    for row in validated.values():
        if row.get("commit") is None:
            raise ValueError(f"manifest entry {row['wheel']} is missing source commit")
        verify_release_metadata(
            release_json,
            row,
            expected_tag=expected_tag,
            require_d6_fields=complete,
        )

    rel_commit = release_json["commit"]
    rel_tag = release_json["tag"]
    if peeled_commit is not None and (not _COMMIT_RE.fullmatch(peeled_commit) or peeled_commit != rel_commit):
        raise ValueError(f"peeled git tag commit {peeled_commit!r} differs from release.json commit {rel_commit!r}")

    if github_release is not None:
        gh_tag = github_release.get("tagName") if "tagName" in github_release else github_release.get("tag_name")
        if gh_tag != rel_tag:
            raise ValueError(f"GitHub release tag {gh_tag!r} differs from release.json tag {rel_tag!r}")
        is_draft = github_release.get("isDraft") if "isDraft" in github_release else github_release.get("draft")
        if rel_tag.startswith("v"):
            if is_draft is not False:
                raise ValueError(f"published v* release {rel_tag!r} cannot be a draft (isDraft={is_draft!r})")
            if peeled_commit is None:
                raise ValueError(f"published v* release {rel_tag!r} requires peeled tag commit verification")
        else:
            target = (
                github_release.get("targetCommitish")
                if "targetCommitish" in github_release
                else github_release.get("target_commitish")
            )
            if isinstance(target, str) and _COMMIT_RE.fullmatch(target) and target != rel_commit:
                raise ValueError(f"draft release targetCommitish {target!r} differs from {rel_commit!r}")

        raw_assets = github_release.get("assets")
        if not isinstance(raw_assets, list) or not raw_assets:
            raise ValueError("GitHub release metadata is missing assets list")
        gh_assets: dict[str, str | None] = {}
        for item in raw_assets:
            if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
                raise TypeError("invalid GitHub release asset record")
            gh_assets[item["name"]] = item.get("digest")

        for row in validated.values():
            wheel_name = row["wheel"]
            want_wheel_digest = f"sha256:{row['sha256']}"
            if gh_assets.get(wheel_name) != want_wheel_digest:
                raise ValueError(
                    f"GitHub asset digest for {wheel_name} is {gh_assets.get(wheel_name)!r}, "
                    f"expected {want_wheel_digest!r}"
                )
            sidecar_name = f"{wheel_name}.sha256"
            sidecar_sha = hashlib.sha256(f"{row['sha256']}  {wheel_name}\n".encode()).hexdigest()
            want_sidecar_digest = f"sha256:{sidecar_sha}"
            if gh_assets.get(sidecar_name) != want_sidecar_digest:
                raise ValueError(
                    f"GitHub asset digest for {sidecar_name} is {gh_assets.get(sidecar_name)!r}, "
                    f"expected {want_sidecar_digest!r}"
                )

        if assets_dir is not None:
            for meta_file in ("wheels.json", "release.json"):
                meta_path = assets_dir / meta_file
                if not meta_path.is_file():
                    raise FileNotFoundError(meta_path)
                want_digest = f"sha256:{_file_sha256(meta_path)}"
                if gh_assets.get(meta_file) != want_digest:
                    raise ValueError(
                        f"GitHub asset digest for {meta_file} is {gh_assets.get(meta_file)!r}, "
                        f"expected {want_digest!r}"
                    )

    if assets_dir is not None:
        for key, row in validated.items():
            whl_path = assets_dir / row["wheel"]
            if whl_path.is_file():
                verify_wheel(
                    whl_path,
                    validated,
                    expected_key=key,
                    release_json=release_json,
                    expected_tag=expected_tag,
                    require_sidecar=True,
                    pyproject_path=pyproject_path,
                )

    return validated


def verify_wheel(
    wheel_path: Path,
    manifest: Mapping[str, Any],
    *,
    expected_key: str | None = None,
    release_json: Mapping[str, Any] | None = None,
    expected_tag: str | None = None,
    sidecar_path: Path | None = None,
    require_sidecar: bool = False,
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
    if sidecar_path is not None or require_sidecar:
        verify_sha256_sidecar(wheel_path, expected["sha256"], sidecar_path)
    if release_json is not None:
        verify_release_metadata(release_json, expected, expected_tag=expected_tag)
    result = dict(expected)
    result["key"] = actual["key"]
    return result


def verify_conda_packages(
    subdir: Path,
    *,
    platform: str,
    python_version: str | None = None,
    pyproject_path: Path = ROOT / "pyproject.toml",
) -> dict[str, Any]:
    """Verify an Engine D5/D6 Conda subdir's packages.json, SHA256SUMS, and .conda archives."""
    if platform not in CONDA_PLATFORMS:
        raise ValueError(f"unsupported Conda platform {platform!r}; expected one of {CONDA_PLATFORMS}")
    packages_path = subdir / "packages.json"
    sums_path = subdir / "SHA256SUMS"
    if not packages_path.is_file() or not sums_path.is_file():
        raise FileNotFoundError(f"expected packages.json and SHA256SUMS in {subdir}")

    rows = json.loads(packages_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not all(isinstance(r, Mapping) for r in rows):
        raise ValueError(f"invalid packages.json structure in {subdir}")
    found_pythons = sorted(str(r.get("python")) for r in rows)
    if found_pythons != sorted(PYTHONS):
        raise ValueError(f"incomplete or duplicate Conda Python variants for {platform}: {found_pythons}")

    filenames = [r.get("filename") for r in rows]
    if not all(isinstance(name, str) for name in filenames) or len(set(filenames)) != len(filenames):
        raise ValueError(f"duplicate or invalid Conda filenames in {packages_path}")

    actual_files = {p.name for p in subdir.iterdir()}
    expected_files = {"packages.json", "SHA256SUMS", *(str(name) for name in filenames)}
    if actual_files != expected_files:
        missing = sorted(expected_files - actual_files)
        unexpected = sorted(actual_files - expected_files)
        raise ValueError(f"unexpected Conda artifact layout for {platform}: missing={missing}, unexpected={unexpected}")

    sums_map: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        if not match:
            raise ValueError(f"malformed SHA256SUMS line in {sums_path}: {line!r}")
        sha, name = match.groups()
        if name in sums_map:
            raise ValueError(f"duplicate filename {name!r} in {sums_path}")
        sums_map[name] = sha

    validated_rows: list[dict[str, Any]] = []
    identities: set[tuple[str, str, str, str]] = set()
    for row in rows:
        version = row.get("version")
        if not isinstance(version, str) or not engine_version_compatible(version, pyproject_path):
            raise ValueError(f"Conda package version {version!r} is incompatible with {pyproject_path}")
        py = str(row["python"])
        digits = py.replace(".", "")
        name = str(row["filename"])
        if not re.fullmatch(rf"epcsaft-{re.escape(version)}-py{digits}h[\w.-]+\.conda", name):
            raise ValueError(f"incorrect Conda package filename for Python {py}: {name}")
        if row.get("platform") != platform:
            raise ValueError(f"Conda package {name} platform {row.get('platform')!r} != {platform!r}")
        revision = row.get("revision")
        if not isinstance(revision, str) or not (_COMMIT_RE.fullmatch(revision) or revision == f"v{version}"):
            raise ValueError(f"Conda package {name} has invalid source revision {revision!r}")
        archive_sha = row.get("archive_sha256")
        if not isinstance(archive_sha, str) or not _SHA256_RE.fullmatch(archive_sha):
            raise ValueError(f"Conda package {name} has invalid archive_sha256 {archive_sha!r}")
        pkg_sha = row.get("sha256")
        if not isinstance(pkg_sha, str) or not _SHA256_RE.fullmatch(pkg_sha):
            raise ValueError(f"Conda package {name} has invalid sha256 {pkg_sha!r}")
        if sums_map.get(name) != pkg_sha:
            raise ValueError(f"SHA256SUMS entry for {name} ({sums_map.get(name)!r}) != packages.json ({pkg_sha!r})")
        actual_sha = _file_sha256(subdir / name)
        if actual_sha != pkg_sha:
            raise ValueError(f"Conda archive digest mismatch for {name}: got {actual_sha}, expected {pkg_sha}")
        identities.add((version, platform, revision, archive_sha))
        validated_rows.append(dict(row))

    if set(sums_map) != {r["filename"] for r in validated_rows}:
        raise ValueError(f"SHA256SUMS filenames {sorted(sums_map)} disagree with packages.json")
    if len(identities) != 1:
        raise ValueError(f"mixed Conda source identities for {platform}: {sorted(identities)}")

    if python_version is not None:
        abi = host_abi(python_version)
        want_py = f"{abi[2]}.{abi[3:]}"
        selected = next(r for r in validated_rows if r["python"] == want_py)
        return selected
    return {"platform": platform, "packages": validated_rows}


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


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("verify-manifest", help="validate engine-pin.json or a D1 wheels.json manifest")
    p_manifest.add_argument("--pin", type=Path, default=ROOT / "engine-pin.json")
    p_manifest.add_argument("--manifest", type=Path, help="external D1 wheels.json manifest")
    p_manifest.add_argument("--release-json", type=Path, help="optional release.json to cross-check against --manifest")
    p_manifest.add_argument("--expected-tag", help="required release.json tag (vX.Y.Z or dry-run-vX.Y.Z-<sha>)")
    p_manifest.add_argument("--peeled-commit", help="peeled git commit SHA for a published v* tag")
    p_manifest.add_argument("--github-release", type=Path, help="GitHub release JSON metadata with asset digests")
    p_manifest.add_argument("--assets-dir", type=Path, help="directory containing downloaded candidate assets")
    p_manifest.add_argument("--complete", action="store_true", help="require all 15 public wheel targets")

    p_resolve = sub.add_parser("resolve", help="resolve a release or candidate target record")
    p_resolve.add_argument("--pin", type=Path, default=ROOT / "engine-pin.json")
    p_resolve.add_argument("--release", default="current", help="current, floor, replay, or version/tag")
    p_resolve.add_argument("--manifest", type=Path, help="external D1 wheels.json manifest")
    p_resolve.add_argument("--abi", "--python", dest="abi", help="CPython ABI or version (cp312, 3.12, ...)")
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
    p_verify.add_argument("--expected-tag", help="required tag in release.json")
    p_verify.add_argument("--sidecar", type=Path, help="explicit .whl.sha256 sidecar path")
    p_verify.add_argument("--require-sidecar", action="store_true", help="require matching <wheel>.sha256 sidecar")

    p_spec = sub.add_parser("engine-spec", help="print the declared Engine requirement")
    p_spec.add_argument("--pyproject", type=Path, default=ROOT / "pyproject.toml")

    p_conda = sub.add_parser("verify-conda", help="verify a D5/D6 Conda platform artifact directory")
    p_conda.add_argument("subdir", type=Path)
    p_conda.add_argument("--platform", choices=CONDA_PLATFORMS, required=True)
    p_conda.add_argument("--abi", "--python", dest="python_version", help="select verified record for Python version")

    args = parser.parse_args(argv)
    if args.command == "engine-spec":
        sys.stdout.write(declared_engine_requirement(args.pyproject))
        return 0

    if args.command == "verify-manifest":
        if args.manifest is not None:
            raw_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            if args.release_json is not None:
                rel_json = json.loads(args.release_json.read_text(encoding="utf-8"))
                gh_rel = (
                    json.loads(args.github_release.read_text(encoding="utf-8"))
                    if args.github_release is not None
                    else None
                )
                records = verify_manifest_release(
                    raw_manifest,
                    rel_json,
                    complete=args.complete,
                    expected_tag=args.expected_tag,
                    peeled_commit=args.peeled_commit,
                    github_release=gh_rel,
                    assets_dir=args.assets_dir,
                )
            else:
                records = validate_manifest(raw_manifest, complete=args.complete)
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
        expected_tag = args.expected_tag
        if args.manifest is not None:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        else:
            pin = load_pin(args.pin)
            _, rel = resolve_release(pin, args.release)
            manifest = rel["wheels"]
            if expected_tag is None:
                expected_tag = rel["tag"]
        rel_json = (
            json.loads(args.release_json.read_text(encoding="utf-8")) if args.release_json is not None else None
        )
        checked = verify_wheel(
            args.wheel,
            manifest,
            expected_key=args.target,
            release_json=rel_json,
            expected_tag=expected_tag,
            sidecar_path=args.sidecar,
            require_sidecar=args.require_sidecar,
        )
        print(f"Verified {args.wheel.name} ({checked['key']}, sha256={checked['sha256']})")
        return 0

    if args.command == "verify-conda":
        result = verify_conda_packages(
            args.subdir,
            platform=args.platform,
            python_version=args.python_version,
        )
        print(json.dumps(result))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
