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

## Homogeneous pressure properties

Attach an EpcsaftBlock to a Pyomo model or IDAES flowsheet. Supply an Engine
Mixture with the desired parameter and thermochemistry records. This example
binds osmotic pressure to an existing variable on a liquid brine flowsheet.

```python
from epcsaft_pse import EpcsaftBlock

m.brine = EpcsaftBlock(
    model=mixture,
    state={"temperature": sb.temperature, "pressure": sb.pressure},
    composition=sb.flow_mol_phase_comp, index=("Liq",),
    species={"H2O": "water", "Na_+": "sodium-cation", "Cl_-": "chloride-anion"},
    counter_ion="Cl_-",
    outputs={("osmotic_pressure", None): m.osmotic_pressure, ("water_activity", None): None},
)
m.brine.initialize()
water_activity = m.brine.outputs["water_activity", None]
audit = m.brine.audit()
```

Composition can also be a mapping from flowsheet species names to expressions.
The block converts unit-bearing flows and concentrations to mole weights. Use
the explicit basis "mol/s", "kg/s", "mol/m³", "kg/m³" or "mol/kg" for bare
inputs. Mass bases use molar_masses keyed by flowsheet species, the property's mw_comp, or
Engine masses in kg/mol. The Held 2008 packet requires flowsheet masses for its
ions. For molality, supply the solutes and, for solvents other than water, the
flowsheet solvent name. Bare state inputs use K and Pa. By default ion_floor
(1e-20) sets positive lower bounds on directly supplied ion variables in their
flowsheet units (pass ion_floor=None to leave bounds unchanged).

The outputs density (mol/m³), molar_enthalpy (J/mol, requires thermochemistry),
ln_fugacity_coefficient (by flowsheet species), water_activity, ln_water_activity
and osmotic_pressure (Pa) use the declared phase, liquid by default. For
saturation_index, supply Engine solids and their neutral_reference and index the
output by solid name. Its natural-log convention equals the Engine's
solid_saturation. The default derivatives="exact" supplies the full Hessian.
Select derivatives="first_order" for a limited-memory solve. initialize() sets
the output values and scales. update_scaling() refreshes scales after a state
change, and audit() reports the density-root and charge checks.

## Coupled cyipopt solves

Call `get_coupled_cyipopt_solver(m).solve(m)` after initializing the blocks.
Import the helper from `epcsaft_pse`. It accepts the solver options of
reaktoro-pse’s `get_cyipopt_watertap_solver`, with a default tolerance of
1e-8. It preserves positive ion bounds and disables Ipopt’s acceptable-level
termination.

Use the same derivative order for every active EpcsaftBlock. The helper selects
exact Hessians for `derivatives="exact"` and limited-memory for
`derivatives="first_order"`. A grey box without a Hessian requires first-order
blocks. By default, reaktoro-pse 0.4.0 supplies an L-BFGS Hessian approximation
that can run alongside exact Engine Hessians. Pyomo uses its standard NLP
interface for coupled solves, without equilibrium derivative deferral.
The helper registers the Engine
ASL library alongside existing libraries. Install the PyNumero ASL library
with `idaes get-extensions` if needed.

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
sodium acetate/water/1-butanol, methane/ethane, aqueous electrolyte and halite
test packets from the public Engine source at the same commit. These packets
ship separately from the wheel.

Conda supplies the native cyipopt and Reaktoro modules. The virtual environment
inherits those modules from its Conda interpreter and uv installs the locked
Python packages, including reaktoro-pse. IDAES supplies the PyNumero ASL library.

In this repository's GitHub settings, add the Actions secret
`EPCSAFT_DEV_WHEEL_TOKEN` with a token scoped to read-only Contents access on
`tannerpolley/epcsaft-dev`. CI uses it to download and verify the three release
assets. Keep the wheel local to the checkout or CI runner.
