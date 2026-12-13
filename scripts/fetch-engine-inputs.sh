#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_bin="${EPCSAFT_PYTHON:-python3}"
if ! command -v "$python_bin" >/dev/null 2>&1; then
    python_bin="python"
fi

release="current"
abi=""
platform_tag=""
manifest=""
wheels_dir=""
all_abis=0
source_only=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --release) release="$2"; shift 2 ;;
        --abi|--python) abi="$2"; shift 2 ;;
        --platform) platform_tag="$2"; shift 2 ;;
        --manifest) manifest="$2"; shift 2 ;;
        --wheels-dir) wheels_dir="$2"; shift 2 ;;
        --all-abis) all_abis=1; shift ;;
        --source-only) source_only=1; shift ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

resolve_args=(scripts/engine_pin.py resolve --release "$release")
[[ -n "$abi" ]] && resolve_args+=(--abi "$abi")
[[ -n "$platform_tag" ]] && resolve_args+=(--platform "$platform_tag")
[[ -n "$manifest" ]] && resolve_args+=(--manifest "$manifest")
(( all_abis )) && resolve_args+=(--all-abis)
(( source_only )) && resolve_args+=(--source-only)

resolved=$("$python_bin" "${resolve_args[@]}")
release_repo=$(jq -er '.repository' <<<"$resolved")
tag=$(jq -er '.tag' <<<"$resolved")
commit=$(jq -er '.commit' <<<"$resolved")
wheel_dir=$(jq -er '.wheel_dir' <<<"$resolved")
mkdir -p -- "$wheel_dir"

download=$(mktemp -d "$wheel_dir/.download.XXXXXX")
trap 'rm -rf -- "$download"' EXIT

if [[ -z "$manifest" ]]; then
    # Release tags are annotated; the commits endpoint peels them to their commit.
    [[ "$tag" == v* ]]
    [[ $(gh api "repos/$release_repo/commits/refs/tags/$tag" --jq .sha) == "$commit" ]]
fi

if (( ! source_only )); then
    mapfile -t wheel_rows < <(jq -c '.wheels[]' <<<"$resolved")
    if [[ -n "$manifest" ]]; then
        if [[ -z "$wheels_dir" ]]; then
            echo "--wheels-dir is required with --manifest unless --source-only is set" >&2
            exit 2
        fi
        cp -- "$manifest" "$download/wheels.json"
        assets=(wheels.json)
        release_json_args=()
        if [[ -f "$wheels_dir/release.json" ]]; then
            cp -- "$wheels_dir/release.json" "$download/release.json"
            release_json_args+=(--release-json "$download/release.json")
            assets+=(release.json)
        fi
        for row in "${wheel_rows[@]}"; do
            key=$(jq -er '.key' <<<"$row")
            wheel=$(jq -er '.wheel' <<<"$row")
            cp -- "$wheels_dir/$wheel" "$download/$wheel"
            assets+=("$wheel")
            sidecar_args=()
            if [[ -f "$wheels_dir/$wheel.sha256" ]]; then
                cp -- "$wheels_dir/$wheel.sha256" "$download/$wheel.sha256"
                sidecar_args+=(--sidecar "$download/$wheel.sha256")
                assets+=("$wheel.sha256")
            fi
            "$python_bin" scripts/engine_pin.py verify-wheel "$download/$wheel" \
                --manifest "$download/wheels.json" --target "$key" \
                "${release_json_args[@]}" "${sidecar_args[@]}"
        done
        for asset in "${assets[@]}"; do
            if [[ -e "$wheel_dir/$asset" ]]; then
                cmp -- "$download/$asset" "$wheel_dir/$asset"
            else
                mv -- "$download/$asset" "$wheel_dir/$asset"
            fi
        done
    else
        patterns=(--pattern release.json)
        for row in "${wheel_rows[@]}"; do
            wheel=$(jq -er '.wheel' <<<"$row")
            patterns+=(--pattern "$wheel" --pattern "$wheel.sha256")
        done
        gh release download "$tag" --repo "$release_repo" --dir "$download" "${patterns[@]}"
        release_api=$(gh api "repos/$release_repo/releases/tags/$tag")

        for row in "${wheel_rows[@]}"; do
            key=$(jq -er '.key' <<<"$row")
            wheel=$(jq -er '.wheel' <<<"$row")
            sha256=$(jq -er '.sha256' <<<"$row")
            jq -e --arg wheel "$wheel" --arg digest "sha256:$sha256" \
                'any(.assets[]; .name == $wheel and .digest == $digest)' <<<"$release_api" >/dev/null
            "$python_bin" scripts/engine_pin.py verify-wheel "$download/$wheel" \
                --release "$release" --target "$key" \
                --release-json "$download/release.json" \
                --sidecar "$download/$wheel.sha256"
        done

        assets=(release.json)
        for row in "${wheel_rows[@]}"; do
            wheel=$(jq -er '.wheel' <<<"$row")
            assets+=("$wheel" "$wheel.sha256")
        done
        for asset in "${assets[@]}"; do
            if [[ -e "$wheel_dir/$asset" ]]; then
                cmp -- "$download/$asset" "$wheel_dir/$asset"
            else
                mv -- "$download/$asset" "$wheel_dir/$asset"
            fi
        done
    fi
fi

if [[ -n "$commit" ]]; then
    # Source packets and test reference inputs ship separately from historical wheels, at the pinned commit.
    fetch_source_file() {
        local path="$1"
        mkdir -p -- "$(dirname -- "$wheel_dir/$path")"
        curl --fail --silent --show-error --location \
            "https://raw.githubusercontent.com/$release_repo/$commit/$path" --output "$download/packet-file"
        if ! cmp --silent -- "$download/packet-file" "$wheel_dir/$path"; then
            mv -- "$download/packet-file" "$wheel_dir/$path"
        fi
    }
    fetch_packet_file() { fetch_source_file "data/packets/$1/$2"; }
    for packet in sodium-acetate-butanol-reacting-lle/1 gross-2001-methane-ethane/3 \
        held-cameretti-sadowski-2008/3 held-2014-strategy2/1 held-2014-strategy2/2 \
        nist-janaf-1998-halite/1 nist-janaf-1998-halite/2 khudaida-2026-figure-2-electrolyte-lle/7; do
        fetch_packet_file "$packet" packet.toml
        fetch_packet_file "$packet" parameters/parameters.json
    done
    for file in parameters/reactions.json provenance/source-origin.toml; do
        fetch_packet_file sodium-acetate-butanol-reacting-lle/1 "$file"
    done
    # Mohammad et al. (2016) SI tie lines and their reported uncertainty.
    for file in table-s1-ch3coona.csv source-values.json; do
        fetch_source_file "engine/tests/cases/sodium-acetate-butanol-reacting-lle/inputs/source/$file"
    done
    for file in packet.toml observations/hamer-wu-1972-aqueous-alkali-halides.csv sources/hamer-wu-1972-aqueous-alkali-halides.yaml; do
        fetch_packet_file hamer-wu-1972-aqueous-alkali-halides/1 "$file"
    done
    # Water ideal-gas reference used by the Engine's halite enthalpy case.
    fetch_source_file engine/data/reference/mea-zero-inventory/ideal-calorics.json
fi
