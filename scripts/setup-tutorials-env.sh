#!/usr/bin/env bash
# Pass a local Engine wheel or checkout, leaving the pinned environment intact.
set -euo pipefail

main=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
python=.venv/bin/python
if [[ ! -x "$python" ]]; then
    python="$main/.venv/bin/python"
fi
default_engine=../epcsaft
if [[ ! -d "$default_engine" ]]; then
    default_engine="$main/../epcsaft"
fi
ENGINE=${1:-${ENGINE:-$default_engine}}
ENGINE=$(realpath "$ENGINE")
if ! "$python" -c 'import sys; sys.exit(sys.implementation.cache_tag != "cpython-313")'; then
    echo "Expected CPython 3.13 at $python." >&2
    exit 1
fi
if [[ -f "$ENGINE" && "$ENGINE" == *.whl ]]; then
    target=("$ENGINE")
elif [[ -f "$ENGINE/engine/pyproject.toml" ]]; then
    target=(-e "$ENGINE/engine")
else
    echo "Expected an Engine checkout or local wheel at $ENGINE." >&2
    exit 1
fi

export UV_PROJECT_ENVIRONMENT=build/tutorials-venv
base=$("$python" -c 'import sys; print(sys.base_prefix)')
uv venv --clear --python "$base/bin/python" --system-site-packages "$UV_PROJECT_ENVIRONMENT"
uv sync --locked
python="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip install --python "$python" --no-deps --reinstall "${target[@]}"
"$python" - "$ENGINE" <<'PYTHON'
import sys
from pathlib import Path

import epcsaft.ad
from epcsaft.idaes import asl_library
from epcsaft.regression import global_fit, profile_likelihood

target = Path(sys.argv[1])
origin, identity = epcsaft.provenance()
if target.is_file():
    assert origin == target and identity
else:
    assert Path(epcsaft.__file__).resolve().is_relative_to(target) and origin and identity is True
assert asl_library().is_file()
print("epcsaft source:", epcsaft.__file__, origin, identity)
print("ASL:", asl_library())
PYTHON
