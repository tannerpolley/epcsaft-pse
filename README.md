# ePC-SAFT PSE

This package is the interface layer for using ePC-SAFT in Pyomo, IDAES, WaterTAP
and PrOMMiS. It owns model declarations, linear maps, Pyomo algebra and
framework adapters. The native [ePC-SAFT Engine](https://github.com/tannerpolley/epcsaft)
owns all thermodynamic equations, property and equilibrium calculations, and
their derivatives. Applications own their chemistry, parameter adoption and
process models.

The package is licensed under [GNU GPLv3](LICENSE). The current Engine pin
requires CPython 3.13 on Linux x86-64 with glibc 2.39 or newer
(`manylinux_2_39`).

## Access

Outside users should wait for the next public ePC-SAFT Engine release
containing commit `a30fb90db7e4000efd99affc01570f878714ae40`. The current pin
uses a private release in `tannerpolley/epcsaft-dev`. GitHub withholds its
download secret from fork pull requests, so a maintainer runs the full CI
job from a branch in this repository for those contributions.

## Maintainer setup

Install Bash, GitHub CLI, jq, curl, uv and Conda with conda-forge. From the
repository root, authenticate with `gh auth login` using an account that can
read the private release, then run:

```sh
scripts/fetch-engine-inputs.sh
conda create --yes --override-channels -c conda-forge -n epcsaft-pse-native python=3.13 cyipopt reaktoro
conda activate epcsaft-pse-native
uv venv --python "$CONDA_PREFIX/bin/python" --system-site-packages
uv sync --locked
export IDAES_DATA="$PWD/build/idaes"
.venv/bin/idaes get-extensions --distro ubuntu2404
.venv/bin/ruff check
.venv/bin/mypy src tests
.venv/bin/pytest --fail-on-skip
```

The fetch script checks the downloaded SHA-256 sidecar, computes the wheel's
checksum, compares GitHub's asset digest, verifies the tag target and checks
the release manifest against [engine-pin.json](engine-pin.json). It keeps the
verified wheel under `build/engine-wheels/` because the installed Engine
hashes its local wheel file to report provenance. The script fetches the
sodium acetate/water/1-butanol data packet from the public Engine source at the
same commit. The packet ships separately from the wheel.

Conda supplies the native cyipopt and Reaktoro modules. The virtual environment
inherits those modules from its Conda interpreter and uv installs the locked
Python packages, including reaktoro-pse. IDAES supplies the PyNumero ASL library.

In this repository's GitHub settings, add the Actions secret
`EPCSAFT_DEV_WHEEL_TOKEN` with a token scoped to read-only Contents access on
`tannerpolley/epcsaft-dev`. CI uses it to download and verify the three release
assets. Keep the wheel local to the checkout or CI runner.
