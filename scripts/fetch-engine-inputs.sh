#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
read_pin() { jq -er --arg key "$1" '.[$key]' engine-pin.json; }

release_repo=tannerpolley/epcsaft-dev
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
gh api "repos/$release_repo/git/ref/tags/$tag" \
    | jq -e --arg commit "$commit" \
        '.object.type == "commit" and .object.sha == $commit' >/dev/null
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

# The Engine publishes D1 as a separate data packet at the same source commit.
packet=data/packets/sodium-acetate-butanol-reacting-lle/1
packet_url="https://raw.githubusercontent.com/tannerpolley/epcsaft/$commit/$packet"
for file in packet.toml parameters/parameters.json parameters/reactions.json provenance/source-origin.toml; do
    target="$wheel_dir/$packet/$file"
    mkdir -p -- "$(dirname -- "$target")"
    curl --fail --silent --show-error --location "$packet_url/$file" --output "$download/packet-file"
    mv -- "$download/packet-file" "$target"
done
