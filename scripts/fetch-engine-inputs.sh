#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
read_pin() { jq -er --arg key "$1" '.[$key]' engine-pin.json; }

release_repo=tannerpolley/epcsaft
tag=$(read_pin tag)
commit=$(read_pin commit)
wheel=$(read_pin filename)
sha256=$(read_pin sha256)
wheel_dir=$(dirname -- "$(read_pin wheel_path)")
mkdir -p -- "$wheel_dir"

download=$(mktemp -d "$wheel_dir/.download.XXXXXX")
trap 'rm -r -- "$download"' EXIT
gh release download "$tag" --repo "$release_repo" --dir "$download" \
    --pattern "$wheel" --pattern "$wheel.sha256" --pattern release.json

printf '%s  %s\n' "$sha256" "$wheel" | cmp - "$download/$wheel.sha256"
(cd -- "$download" && sha256sum --check --strict "$wheel.sha256")
gh api "repos/$release_repo/releases/tags/$tag" \
    | jq -e --arg wheel "$wheel" --arg digest "sha256:$sha256" \
        'any(.assets[]; .name == $wheel and .digest == $digest)' >/dev/null
# Release tags are annotated; the commits endpoint peels them to their commit.
[[ $tag == v* ]]
[[ $(gh api "repos/$release_repo/commits/refs/tags/$tag" --jq .sha) == "$commit" ]]
jq -e --arg commit "$commit" --arg wheel "$wheel" --arg sha256 "$sha256" \
    '.commit == $commit and .wheel == $wheel and .sha256 == $sha256' \
    "$download/release.json" >/dev/null

for asset in "$wheel" "$wheel.sha256" release.json; do
    if [[ -e "$wheel_dir/$asset" ]]; then
        cmp -- "$download/$asset" "$wheel_dir/$asset"
    fi
done
for asset in "$wheel" "$wheel.sha256" release.json; do
    if [[ ! -e "$wheel_dir/$asset" ]]; then
        mv -- "$download/$asset" "$wheel_dir/$asset"
    fi
done

# Source packets ship separately from the wheel, at the same pinned commit.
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
