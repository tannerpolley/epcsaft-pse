#!/usr/bin/env bash
# Reuse the Engine's editable build while keeping the pinned project environment intact.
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
loader="$ENGINE/.venv/lib/python3.13/site-packages"
if [[ ! -f "$loader/_epcsaft_editable_loader.py" || ! -f "$loader/epcsaft-editable.pth" ]]; then
    echo "Missing cp313 editable loader in $loader. Install the Engine in editable mode first." >&2
    exit 1
fi
ENGINE=$(realpath "$ENGINE")
for interpreter in "$python" "$ENGINE/.venv/bin/python"; do
    if ! "$interpreter" -c 'import sys; sys.exit(sys.implementation.cache_tag != "cpython-313")'; then
        echo "Expected CPython 3.13 at $interpreter." >&2
        exit 1
    fi
done

export UV_PROJECT_ENVIRONMENT=build/tutorials-venv
base=$("$python" -c 'import sys; print(sys.base_prefix)')
uv venv --clear --python "$base/bin/python" --system-site-packages "$UV_PROJECT_ENVIRONMENT"
uv sync --locked
python="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip uninstall --python "$python" epcsaft
site=$("$python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
cp "$loader/"{_epcsaft_editable_loader.py,epcsaft-editable.pth} "$site/"
# Engine reads its version via importlib.metadata at import time.
cp -R "$loader"/epcsaft-*.dist-info "$site/"
# mypy cannot see Meson's import hook. Mirror its source paths for static analysis.
mkdir -p "$site/epcsaft/examples"
ln -s "$ENGINE"/engine/src/epcsaft/* "$site/epcsaft/"
ln -s "$ENGINE/engine/tests/cases/li-bicarbonate" "$site/epcsaft/examples/li_bicarbonate"
EPCSAFT_SOURCE_DIR="$ENGINE" "$python" - <<'PY'
import epcsaft.ad
from epcsaft.regression import global_fit, profile_likelihood

print(epcsaft.__file__)
PY
