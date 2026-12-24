# ePC-SAFT PSE

This package is the interface layer for using ePC-SAFT in Pyomo, IDAES, WaterTAP
and PrOMMiS. It owns model declarations, linear maps, Pyomo algebra and
framework adapters. The native [ePC-SAFT Engine](https://github.com/tannerpolley/epcsaft)
owns all thermodynamic equations, property and equilibrium calculations, and
their derivatives. Applications own their chemistry, parameter adoption and
process models.

The package is licensed under the [BSD 3-Clause License](LICENSE). Releases
0.2.0 and 0.3.0 were published under GPL-3.0-only with an additional permission
under GPL section 7 for linking with Ipopt, and keep those terms. The Engine and
other dependencies carry their own licenses; the Engine 0.2.2 used below is
GPL-3.0-only with the same kind of Ipopt linking permission. [NOTICE](NOTICE)
states third-party terms.

The package supports CPython 3.12–3.14 (`>=3.12,<3.15`) with `epcsaft>=0.2.2,<0.3`,
`idaes-pse>=2.13,<3` and `pyomo>=6.10.1,<7`. Install the currently published
Engine 0.2.2 with Conda and the interface with pip on Linux (`linux-64`) or
Windows (`win-64`):

```sh
conda create -n epcsaft -c tannerwpolley -c conda-forge python=3.13 epcsaft=0.2.2
conda activate epcsaft
pip install epcsaft-pse==0.3.0
```

Published Engine 0.2.2 PyPI wheels currently cover CPython 3.12–3.14 on Linux x86-64
with glibc 2.39 or newer (`manylinux_2_39_x86_64`). Additional wheel and Conda
platforms enter support only after qualified candidate and release verification.

## Tutorials

1. [ePC-SAFT PSE capabilities](tutorials/01_epcsaft_pse_capabilities.ipynb)
   covers property models and process solves, including the optional
   `watertap`, `prommis` and `reaktoro` integrations.
2. [Parameter regression](tutorials/02_parameter_regression.ipynb)
   covers fitting parameters and assessing identifiability.

Both notebooks target local Engine HEAD. The pinned 0.2.2 release lacks
`epcsaft.ad`, `global_fit` and `profile_likelihood`. On that release, pytest
checks the saved notebooks and expects both execution tests to fail on import.

After [maintainer setup](#maintainer-setup), point `ENGINE` at an Engine checkout
with a CPython 3.13 editable install in its own `.venv`. From the PSE root, run
the following in a subshell to keep the tutorial environment separate from
the pinned one. The setup script recreates `build/tutorials-venv`.

```sh
(
  set -e
  main=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
  export ENGINE="$(realpath "${ENGINE:-$main/../epcsaft}")"
  scripts/setup-tutorials-env.sh
  export UV_PROJECT_ENVIRONMENT=build/tutorials-venv
  export EPCSAFT_SOURCE_DIR="$ENGINE" IDAES_DATA="$PWD/build/idaes"
  uv run --no-sync --with jupyterlab jupyter nbconvert --to notebook --execute --inplace tutorials/01_epcsaft_pse_capabilities.ipynb tutorials/02_parameter_regression.ipynb
  build/tutorials-venv/bin/pytest --fail-on-skip tests/test_tutorials.py
)
```

## Homogeneous pressure properties

Attach an EpcsaftBlock to a Pyomo model or IDAES flowsheet. Supply an Engine
Mixture with the desired parameter and thermochemistry records. This example
binds the constant-volume osmotic pressure estimate to an existing variable
on a liquid brine flowsheet at 1 bar.

```python
from epcsaft_pse import EpcsaftBlock

m.brine = EpcsaftBlock(
    model=mixture,
    state={"temperature": sb.temperature, "pressure": sb.pressure},
    composition=sb.flow_mol_phase_comp, index=("Liq",),
    species={"H2O": "water", "Na_+": "sodium-cation", "Cl_-": "chloride-anion"},
    counter_ion="Cl_-", solvent="H2O",
    outputs={
        ("osmotic_pressure_constant_volume", None): m.osmotic_pressure,
        ("water_activity", None): None,
    },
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

The outputs density (mol/m³), molar_enthalpy (J/mol, requires thermochemistry)
and ln_fugacity_coefficient (by flowsheet species) use the declared phase,
liquid by default. On Engines exposing the native dielectric row,
`("bulk_relative_permittivity", None)` returns dimensionless bulk relative
permittivity in both `exact` and `first_order` modes. The model must declare
a permittivity law. Engine 0.2.2 raises `NotImplementedError` for this output.
For saturation_index, supply Engine solids and their neutral_reference and index the
output by solid name. Its natural-log convention equals the Engine's
solid_saturation. The default derivatives="exact" supplies the full Hessian.
Select derivatives="first_order" for a limited-memory solve. initialize() sets
the output values and scales. update_scaling() refreshes scales after a state
change, and audit() reports the density-root and charge checks.

### Solvent and response outputs

Use index None for each scalar. Declare `solvent` by its flowsheet key for
solvent outputs. The mapped Engine component must be neutral and present at
positive mole fraction in a liquid. The same key sets the molality basis
and ionic reference. The aliases `water_activity` and `ln_water_activity`
require the selected Engine component to be water.

- `osmotic_pressure` (Pa) now requests the exact native result. The state
  pressure P is on the solution side. The Engine equates the solvent chemical
  potential to that of pure liquid at P − Π. A branch limit (PressureLimit),
  no crossing (NoCrossing) or unresolved closure (Unresolved) propagates to
  the caller. Concentrated brine at 1 bar can have no admitted solution.
- `osmotic_pressure_constant_volume` (Pa) requests the common-pressure
  estimate −RT ln(aₛ)/vₛ* with pure liquid molar volume at T, P. Request
  this name explicitly to reproduce the earlier approximation.
- `ln_solvent_activity` and `solvent_activity` give the dimensionless natural
  log activity and activity at T, P. These and the estimate can be evaluated
  independently of the exact pressure solve.

Either phase can supply `compressibility_factor` (dimensionless),
`isothermal_compressibility` (1/Pa), `isobaric_expansivity` (1/K),
`speed_of_sound` (m/s) and `joule_thomson_coefficient` (K/Pa) without a
solvent declaration. The last two require thermochemistry.

These native selectors require an Engine with the pressure-property row map.
With the published 0.2.2 wheel, the water aliases and explicitly requested
constant-volume estimate for water still use the original fugacity and density
callbacks. Requesting exact pressure, general solvent outputs or response rows
on that wheel raises NotImplementedError.

### Aqueous activities

A liquid block with one neutral solvent (water, or the configured solvent) and
only ionic solutes also reports molality-scale activities. The reference is
the ion at infinite dilution in the pure solvent at (T, P° = 1e5 Pa):

- ln_activity_coefficient[i] = ln φ_i(T, P, x) − ln φ_i^∞(T, P°) + ln x_w + ln(P/P°)
- ln_activity[i] = ln γ_i + ln(m_i / 1 mol/kg), with m_i = n_i/(n_w M_w) and M_w
  from the Engine record; activity[i] = exp(ln_activity[i])
- ln_mean_activity_coefficient[(cation, anion)] = (ν₊ ln γ₊ + ν₋ ln γ₋)/ν, with
  the formula counts taken from the charges
- ln_activity_ratio[(i, j)] = ln a_i − ln a_j

```python
m.brine = EpcsaftBlock(
    ...,  # as above, with Li_+ added and a fixed temperature
    outputs={
        ("ln_mean_activity_coefficient", ("Na_+", "Cl_-")): None,
        ("activity", "Na_+"): None,
        ("ln_activity_ratio", ("Li_+", "Na_+")): None,
    },
)
```

γ_i → 1 as m → 0 only at P°. Away from P° the dilute limit is
ln φ_i^∞(T, P) − ln φ_i^∞(T, P°) + ln(P/P°), so a_i is a fugacity ratio to a
fixed reference and pressure can be a free variable with exact derivatives.
Single-ion values carry the Engine's single-ion convention. Only neutral
combinations, such as γ± and ratios of ions with the same charge, are free of it.
At P° the mean coefficient equals the Engine's
`Reference.activity(...).mean_ionic_log_molality_scale`. The log outputs scale at
1 and activity at 1/|a|.

When the Engine provides `ionic_reference_asl_record`, the reference follows
the live state temperature at 100000 Pa. Its derivatives enter the activity
rows automatically. Refresh calls leave these live expressions unchanged.

On Engine 0.2.2 the reference is frozen at the fixed build temperature.
After changing it, call `m.brine.refresh_activity_reference()` or
`refresh_activity_references(m)`. Initialization, scaling and the coupled
solver raise `ActivityReferenceError` for an unfixed temperature or a change
larger than 1e-12·T. Before a raw SolverFactory solve, call
`check_activity_reference(m)` explicitly.

### WaterTAP nanofiltration and PrOMMiS ion exchange

`adapt_nanofiltration_dspmde(unit, model=..., species=..., counter_ion=...)`
(extra `watertap`) replaces the MCAS activity coefficients of a WaterTAP 1.8.0
`NanofiltrationDSPMDE0D` with Engine activities on its electroneutral states.
The `locations` are `"bulk"` (feed inlet and retentate), `"interface"` and
`"permeate"` (permeate side and mixed permeate). The pore entrance and exit are
not electroneutral, so passing them raises `ValueError`.

- Each adapted MCAS state gets `epcsaft_activity` and the rows
  `eq_act_coeff_epcsaft[p, j]`: act_coeff·c = a_j·1000 mol/m³. The matching
  MCAS `eq_act_coeff_phase_comp` rows are deactivated, so each state keeps
  DOF = 0 in WaterTAP's own state-block initialization, and the unit DOF is
  unchanged.
- The pore states keep WaterTAP's Davies or ideal coefficients. In this first
  slice, each partition equation pairs an Engine activity at the interface or
  permeate with a WaterTAP coefficient in the pore. The 1000 mol/m³ factor
  cancels in these ratios.
- The activities use the feed inlet temperature, which can vary with live
  reference support. No WaterTAP temperature variable is fixed, unfixed or
  constrained. WaterTAP defines no interface pressure, so the interface states
  use the inlet pressure, which enters only through the small Poynting term.
- The adapter wraps `unit.initialize`. The wrapper first runs the read-only
  `check_activity_reference(unit)` and then calls WaterTAP's own `initialize`.
  For a frozen reference, call `refresh_activity_references(unit)` after a temperature change.
- With `permittivity=True`, Engines exposing the native row supply live bulk
  permittivity to Born partitioning and Davies equations at each time point.
  The inlet temperature, pressure and composition can vary independently across
  time points, even with `locations=()`. The adapter leaves the shared MCAS
  `dielectric_constant` unchanged. Free temperature requires live activity
  references when adapting activities. Refreshing those references leaves
  live permittivity alone. `audit()["permittivity"]` reports `mode="live"`
  and `points[t]` with current `temperature` (K), `pressure` (Pa), Engine mole
  fractions `x` and dimensionless `value`.
- On Engine 0.2.2 the adapter sets a dedicated MCAS parameter block's
  `dielectric_constant` from the first inlet. All inlet temperatures must be
  fixed and equal. Call `refresh_activity_references(unit)` after changing
  the inlet conditions. The audit reports `mode="value_only"`, the same four
  point fields at the top level and the `original` dielectric constant.
- `detach()` removes everything the adapter built, including MCAS properties it
  constructed on demand. It reactivates the MCAS rows and restores the bounds,
  `dielectric_constant` and `initialize`. The model then has WaterTAP's own
  constraints and values again.

`adapt_ion_exchange(unit, model=..., species=..., counter_ion=..., outputs=..., solvent=None, **options)`
(extra `prommis`, which also pins WaterTAP 1.8.0 for MCAS) binds the inlet state
of a PrOMMiS `IonExchangeMultiComp`. For water activity, `adapt_mcas` infers the
solvent when MCAS declares exactly one and it appears in `species`.
The adapter reports a_i, γ± and activity ratios on
`process_flow.properties_in[t].epcsaft_activity`. The isotherms stay in PrOMMiS.
Each output row defines only its own variable, so the unit's DOF and solution
are unchanged. Ions that do not exchange, such as Cl⁻, stay in PrOMMiS's `inert_set`.

`import epcsaft_pse` works without either extra. The adapters then raise
`ModuleNotFoundError` naming `epcsaft-pse[watertap]` or `epcsaft-pse[prommis]`.

## Declared phase equilibrium

Use an Engine equilibrium Problem to declare the phase names, species supports,
reactions and solid laws. This example binds the precipitated halite amount to
a flowsheet variable and creates a dissolved sodium amount in mol.

```python
m.crystal = EpcsaftBlock(
    mode="equilibrium", model=mixture, problem=halite_problem,
    state={"temperature": m.T, "pressure": m.P},
    composition=m.feed_mol, counter_ion="chloride-anion",
    outputs={("solid_amount", "halite"): m.precipitate,
             ("phase_comp_amount", ("brine", "sodium-cation")): None},
)
m.crystal.initialize()
record = m.crystal.audit()
```

State and feed values at construction anchor the native record. Amounts can use
mol directly or the composition bases above. Each numeric mole weight becomes
mol on the selected basis (for example one second of a mol/s stream or one kg
of solvent for molality). Output keys use the declared phase and flowsheet
species names. Request ("system_enthalpy", None) for J when all required
caloric records are available. Bound output variables retain their own units.

For two fluid phases, set identity_component to the species richer in the first
phase. Supply minimum_gap for a required mole-fraction separation (the default
is one machine epsilon). Pass an Engine Continuation to set continuation controls.
The default v9 record requires declared solids to remain present. With a
compatible Engine, request `("phase_enthalpy", phase)` or
`("solid_enthalpy", solid)` for extensive contributions in J and
`("solid_saturation_index", solid)` for the base-10 saturation index.
These callbacks load only when requested.

Set `candidate_solids=True` on the equilibrium block, conserved property
package or VL contactor to request a v10 record. Declare uniquely
named free solids and disable warm starts. A single liquid or a liquid and
neutral vapor can coexist with these candidates. Each strictly absent solid
has zero amount and zero amount derivatives. At a switch a smooth derivative
can be unavailable. The cold audit compares each bound amount to a new
native solve and multiplies the native index by ln 10 to check log
supersaturation and its product with the solid amount.

A charged model derives the counter-ion feed from the independent species
totals. A neutral model uses all species totals or an explicit feed_offset
and feed_matrix, in Engine species order. For rectangular dosing maps, pass
feed_controls in matrix-column order in place of composition. Each column
is mol per declared control unit and the offset is mol.

The cold audit compares all phase and solid amounts at relative tolerance
1e-6, including trace amounts. A structural zero compares exactly. Bound
amounts are read from the flowsheet. The stability record reports a native
descent witness, a finite search without a witness, or the reason for refusal.
Warm starts default to false. Setting warm_start=True opts a reactive two-liquid
record into branch reuse and requires a post-solve audit. The coupled solver
stores this record on the block as last_audit. With another solver, call audit()
after each solve. A failed audit preserves the solved output variables.

## Conserved-inventory property packages

`ConservedEquilibriumParameterBlock` is an IDAES property package whose ports carry
independent inventories (`flow_mol_comp`, mol/s) and, unless the package fixes
them, `temperature` (K) and `pressure` (Pa). Configure it with the Engine `model`
and `problem`, the `inventories` (inventory → {Engine species or solid:
coefficient}), the ordered `engine_controls`, a signed `feed_matrix` (Engine
species → one coefficient per control), the `phases` map (Engine phase or solid →
IDAES phase name) and any `dependent_inventories` (inventory → the one phase that
carries it). Build checks that every feed-matrix column is electroneutral, that
each control's inventory reads exactly that column, and that a dependent
inventory appears in no other phase. With `water_basis=(inventory, kg/mol)` the
Engine reads controls per kg water and the results are scaled back by the water
mass.

The parameter block compiles one equilibrium record at its problem feed.
Every state block shares that record. States
built with `has_phase_equilibrium` bind the Engine's true phase and solid amounts
to `flow_mol_phase_comp_true` and project them onto `flow_mol_phase_comp`. A
dependent inventory takes its flow term from its own state variable, so every
balance row has its own pivot. These states also carry the liquid `dens_mol_liq`
and `flow_vol_phase`. `set_volume_basis(state)` fixes `vol_mol_liq` for the
sensible liquid enthalpy of states with a live temperature (4.18 MJ/(m³ K)
relative to 298.15 K).

`initialize()` refuses a stream whose dependent inventory differs from its
electroneutral value by more than 1e-10 of the charge scale. Engine 0.2.2
requires strictly positive controls. Engines with conserved trace insertion
allow zero controls at the anchor and in the state when the absent species
has one admitting phase and participates in no reaction or solid. Total feed
and any water divisor must stay positive. `audit()` reports charge residuals
and the Engine audit for active equilibrium rows.

`carbonation_sle(model, solid, temperature=...)` returns these options for the
Li₂CO₃ carbonation SLE: port inventories H2O, Li, Na, Cl and C, Engine controls
(H2O, Li, Cl, C) per kg water, and Na⁺ = Cl + 2C − Li as the dependent liquid
inventory. The package is isothermal, so ports carry flows only. The record is
anchored at 1.30 mol/kg Li, 1 mol/kg NaCl and 1.15 mol/kg C. A model without
chloride-anion gives the chloride-free package. Its `initialize()` checks the
NaCl-equivalent molality with `check_salt_domain`, against `MAX_NACL_MOL_KG` = 6
mol/kg water (PrOMMiS a2d8904, the last grid point below halite saturation at
343.15 K).

A package with one liquid and one free solid chooses its branch at
`initialize()`. If the liquid saturation index of the solid at the state's
inventories exceeds 1e-8, the solid is free. Otherwise its flow is fixed at
exactly 0, the liquid equals the inventories through linear rows and no
equilibrium call remains in the model. `check_saturation_branch(m)` re-evaluates
the index after a solve with the same threshold and raises `SaturationBranchError`
if the solved inlet crossed it. The coupled solver runs it after optimal termination.

Standard IDAES initializers, such as `unit.default_initializer().initialize(unit)`,
run the same charge, control, admission and enthalpy checks and seed the
equilibrium. They restore every active flag they found, so they cannot switch the
saturation branch. A state that needs the other branch raises
`SaturationBranchError`. Call the unit's own `initialize()` first to choose
the branch of its inlet and outlet together, or the state block's own if it stands
alone. A new state starts on the saturated branch. The standard
initializer also keeps outlet values that already exist, and a new state holds the
package anchor. For a feed away from the anchor, pass
`always_estimate_states=True` to the initializer to start each control-volume
outlet from its inlet, as the unit's own `initialize()` does. Pass it too when a feed may
have crossed saturation: an outlet that keeps its old values also keeps its old branch.
Run `check_saturation_branch(m)` after the solve.

### System enthalpy (`enthalpy="system"`)

With `enthalpy="system"` each state carries `enth_flow` (W), the Engine record's
total equilibrium system enthalpy of one second of its inventories, defined by one
row on the record's `system_enthalpy` callback. Build refuses the option with
`EnthalpyBasisError` and the Engine reason when the record cannot evaluate it, for
example `missing_thermochemistry` on a model without ideal-gas calorics or with a
solid that has no enthalpy record. The `li_bicarbonate` and carbonation packages
keep the Phase 1 sensible liquid basis.

This is a total balance only. `get_enthalpy_flow_terms(p)` returns `enth_flow` on
the package's liquid phase and 0 on every other phase, and
`default_energy_balance_type()` is `enthalpyTotal`. `enth_flow` is never a state
or port variable, so an ideal-separation split partitions only flows,
temperature and pressure. The state defines no `enth_mol`, `enth_mol_phase` or
`enth_flow_phase`; reading one raises `EnthalpyBasisError`, which refuses
`Separator(energy_split_basis=equal_molar_enthalpy)`.

`check_enthalpy_consumers(m)` is read-only. It finds every active constraint that
uses a package `enth_flow` and accepts only the state's own defining row,
`ControlVolume0DBlockData.enthalpy_balances` (`Heater`, `Flash`) and
`MixerData.enthalpy_mixing_equations`. Anything else, such as the
`molar_enthalpy_splitting_eqn` of `Separator(energy_split_basis=enthalpy_split)`,
raises `EnthalpyBasisError` naming the constraint. State `initialize()` and the
coupled solver run it; call it yourself before a raw `SolverFactory` solve.

The pinned IDAES phase-routing build (tannerpolley/idaes-pse `ebea0f54`) adds
`Flash(phase_outlet_map=...)`. With released IDAES 2.13.0, use a
phase-equilibrium control volume and an ideal `phaseFlow` Separator, or the
PrOMMiS `Precipitator` linked to an equilibrium state.

### Phase enthalpy (`enthalpy="phase"`)

With Engine v10 and a record that supplies calorics for every fluid and solid,
equilibrium states expose `enth_flow_phase[p]` in W. Each fluid contributes its
own enthalpy and each solid outlet sums the solids mapped to that IDAES phase.
Use these terms for the outlets of a `Flash` with `phase_outlet_map`. States
without phase equilibrium, including standard `HeatExchanger` sides, use the
system total and its consumer restrictions. Neither mode defines molar enthalpy.
For one liquid with free solids, set `candidate_solids=True` so absent solids
have zero enthalpy and the equilibrium rows remain active.

## MSContactor equilibrium stages

For steady stages, use two liquid–liquid or vapor–liquid streams with distinct
property-package phases and at least one boundary feed. Use either
`MaterialFlowBasis.molar` or `MaterialFlowBasis.mass`. Disable both stream energy balances and enable a
pressure balance on at most one stream (which must carry a feed). When one
stream owns the stage pressure balance, omit the adapter's `pressure` argument
and specify any pressure change on the contactor. With both pressure balances
disabled, supply `pressure` in Pa or with compatible units, as a scalar or indexed
by `(time, element)`. Set the boundary feeds and initialize the material flows on
interior and side states before attaching the adapter.

```python
from epcsaft_pse import adapt_mscontactor
from idaes.core.solvers import get_solver

stages = adapt_mscontactor(
    m.fs.contactor, model=mixture, problem=problem,
    temperature=m.fs.stage_temperature,  # scalar or indexed by (time, element)
    counter_ion="acetate-anion", identity_component="water",
    reaction_keys={"HAc": "hydrogen-cation", "H2O": "hydroxide-anion"},
)
result = get_solver("ipopt").solve(m)
audits = stages.audit()
```

Each element equilibrates one second of incoming material at the specified
temperature and its pressure-owning outlet or specified pressure. Mass-flow
stages convert `kg/s` and `mol/s` through species molar masses (`mw_comp` on the
streams, `molar_masses`, or Engine packet values in `kg/mol`). Reactive
mass-flow stages require those declared molar masses to conserve mass across
each reaction within `1e-12` of its mass turnover; when a packet stores rounded
molar masses, supply mass-consistent `molar_masses` or stream `mw_comp`. The
adapter binds outlet temperature and pressure when the state blocks declare
them, and sets and scales component-flow variables from native values in one
sweep. For states that expose derived flow expressions, initialize their
underlying state variables; the stage equations bind the flow expressions
directly.

For two steady liquids identified by the stream or Engine phase names
`aqueous` and `organic`, or by the explicit `aqueous=` and `organic=` stream
arguments, each `stages.stages[t, e]` exposes Pyomo expressions
`molar_density[stream]` (mol/m³), `mass_density[stream]` (kg/m³),
`Q_a` and `Q_o` (m³/s), and `settled_oa` (Q_o/Q_a). The Engine evaluates
liquid density at the stage temperature, pressure and outlet composition.
Mass density uses the same species molar masses as mass-flow conversion.
If a molar stream lacks species molar masses, the volumetric expressions
remain available. Supply `molar_masses=` in kg/mol to obtain `mass_density`.
On Engine 0.2.2, outlets containing only some of the model's ions use a
density record restricted to the outlet species for safe derivatives.
This requires parameters loaded from a retained source.

After solving, inspect `stages.audit()[t, e]["settling"]` for both mass
densities and the ordering status. Call `stages.require_light_organic()`
to raise a stage-specific error if organic density equals or exceeds aqueous
density. The guard also raises if settling is unavailable or evaluation
failed. The audit records these states as `unavailable` or `failed` with
a diagnostic message when settling was attached. This check leaves the solved phase identities and flows intact.

For identified liquid pairs, initialization tests the organic outlet at
each stage temperature and pressure. Call `check_third_phase(stages)` again
after solving. A resolved liquid split raises a stage-specific error with
the dimensionless tangent-plane distance (TPD/RT). An undecided search or
refused calculation also raises. A finite search without a witness cannot
certify global stability. Restricted organic supports use a fixed-species
split, retaining every positive trace amount.

Before stage construction, steady two-liquid contacts with packet salt bounds
require two external feeds and no side feeds. The adapter calls
`Mixture.outside_domains` on the aqueous inlet mole fractions (requiring
positive solvent flow for applicable salt records) and refuses native
`solute_molality` or `ionic_strength` violations.
A packet domain can add `organic_loading`, `solute` and `carrier` for the organic feed.

For additional limits, pass `salt_domain=SaltDomain(...)` or put the same
fields in a `salt_domain` mapping on a retained packet domain.
Use Engine component IDs and inclusive pairs of bounds.
`ion_molalities` maps every aqueous ion to its mol/kg solvent interval.
`ionic_strength` bounds half the sum of molality times squared charge
in the same units. `solvent` defaults to water. `organic_loading` bounds
the inlet mole ratio of `solute` to `carrier` in the organic stream.
The scalar `check_salt_domain(salt)` keeps the carbonation limit of
0–6 mol NaCl equivalent per kg water.

Stream names identify Engine phases unless mapped by `engine_phases` (or selected
via `streams` or `aqueous`/`organic`), and `species` maps flowsheet components to
Engine IDs. A flat map must be one-to-one. For different names of a shared
species, give each stream its own complete map, for example
`species={"aqueous": {"H2O_aq": "water", "BuOH": "1-butanol"}, "organic": {"H2O_org": "water", "BuOH": "1-butanol"}}`.
Each stream must cover its declared phase support exactly once. The adapter
sums both water feeds into one Engine amount and binds the two outlets
separately. Either alias can identify a species in `identity_component` or
`counter_ion`. Keep `molar_masses` keyed by flowsheet name. Resolved molar masses of aliases
of the same Engine species must agree to a relative tolerance of `1e-12`.
Different names for a shared species are supported only in steady isothermal
fluid–fluid stages without solids.

IDAES handles same-name transfers. The heterogeneous package adds one
`transfer:<Engine ID>` extent per shared species with different names, positive
into the primary stream. These extents cannot be selected in `reaction_keys`.
Each shared species defaults its imposed interphase-transfer row to
the secondary stream. Optional `reaction_keys` maps reaction names to a
participating flowsheet species or explicit `(stream, component)` pair; when an
explicit pair claims a shared species' secondary port, transfer shifts to its
primary port, and omitted reactions select independent participating rows
automatically. With disjoint component lists, IDAES needs
`heterogeneous_reactions` at construction. Pass
`mscontactor_reactions(problem, model=mixture, phases=phase_names, species=species, flow_basis=..., molar_masses=...)`,
where `phase_names` maps Engine phases to property-package phases. For this
constructor, key nested `species` by Engine phase. For `adapt_mscontactor`,
key it by stream, even when `engine_phases` renames the streams. IDAES retains
its generation variables in that construction. Direct attachment to a contactor
with common components substitutes those generation terms into its balances.

For PrOMMiS, pass the same generated package as
`heterogeneous_reaction_package` when constructing `SolventExtraction`. Pass
the extraction unit directly to `adapt_mscontactor` with `pressure` when using
the default stream configuration. ePC-SAFT equilibrium supplies the phase split.
Deactivate any existing `distribution_extent_constraint` rows before attaching.
The `prommis` extra installs PrOMMiS. This path uses standard IDAES Ipopt.

The audit returns the native charge, cold-solve and stability checks per
element, plus actual and callback mol/s for each balance-determined outlet.
A disagreement identifies the affected phase and component.

### Vapor–liquid stages with solid removal

By default declare one `Free()` solid in the Engine problem with a ln K(T) correlation,
a neutral reference and all nonzero formula species in the liquid support.
Dissolution coefficients must be finite and nonnegative, with at least one
positive coefficient. The adapter checks that the formula is charge neutral
against the model before selecting a branch.

Each `stage.solid_removal` is the outlet rate in mol/s of formula units.
Pass `incoming_solids={(0, 1, "halite"): {"flow": 0.5, "temperature": 320}}`
for a solid feed to element 1 at time 0 with `energy=True`. The liquid loses
νᵢ times the outlet minus inlet rate, multiplied by Mᵢ on mass ports. Negative
net removal represents dissolution. Omit thermal inputs for isothermal stages.

Energy balances require Engine v10 and qualified calorics for all solids.
The Engine evaluates the inlet solid molar enthalpy at the specified temperature
(K) and optional pressure (Pa, default `problem.P`) using the declared problem
feed, which must yield a positive amount of that solid at those conditions.
Alternatively supply `enthalpy` (W) on the Engine reference instead of temperature
and pressure. Both `flow` (mol/s) and `enthalpy` can be live Pyomo expressions.
For recycle, link initialized variables to the source stage's `solid_removal`
and `solid_enthalpy` by constraints after attachment. Use nonnegative flow bounds.
The stage routes only the corresponding `phase_enthalpy[stream]` to each next
fluid inlet. External liquid inlet states must be fixed. Dynamic solids inventory,
two liquids with solids and user-pinned solid amounts remain unsupported.

With `candidate_solids=True`, `stage.solid_removal[name]` tracks each
candidate in mol/s. A species shared by several formulas loses the sum of
their stoichiometric sinks in one liquid balance. A change of active solids
is allowed when native replay confirms complementarity and outlet flows.
The following rules apply when `candidate_solids=False`. For an absent solid,
a thermal stage retains a v10 record for the caloric reference while fixing both
solid outlet variables at zero. Replay rejects any change to the occupied branch.

At attachment the adapter first solves the declared fluid pair without the
solid. A natural-log saturation index above 1e-8 on the equilibrated liquid
selects precipitation. Otherwise removal is fixed at exactly zero. A missing
formula species gives zero activity product and a limiting index of −∞.
Live zero feeds require the conserved trace support described above.

If a fluid disappears in the solid-free calculation, precipitation may still
retain both fluids. Only this topology event permits trying the free solid
after a failed fluid calculation. Both routes to precipitation require two
fluids, a positive solid amount, a liquid index within 1e-8 of zero and
agreement with the initialized ASL record.

Branches stay fixed. The coupled solver calls `check_solid_branches(m)` after
optimal termination. With other solvers, call it on the loaded solution or
inspect `stages.audit()[time, element]["solid"]` for the branch, removal,
index and replay. An absent branch uses the solved liquid outlet. A present
branch requires agreement with a fresh free-solid solve at the solved feed.
On `SaturationBranchError`, rebuild using the solved flows as guesses, including
interstage flows for countercurrent contact.

The Li₂CO₃ tests at 293.15 K and 500 kPa check the numerical balances outside
the record's 298.15 K and 100 kPa source conditions. They do not validate
solubilities. The Engine refuses stability trials with solids, so the result
applies only to the declared phases and leaves global stability untested.

### Non-isothermal stages (`energy=True`)

`adapt_mscontactor(..., energy=True)` frees each stage temperature (the primary
liquid outlet temperature, started at `temperature`) and adds `stage.heat_duty`
(W), fixed at 0 for an adiabatic stage. Both molar and mass stream flow bases
are supported on LL and VL stages. Reactive LL requires phase enthalpy callbacks. The streams
keep `has_energy_balance=False`, because the Engine owns one `SystemEnthalpy`
basis across all admitted inlets, side feeds and outlets, with `heat_duty`
counted once:

Σ_inlets H_in + heat_duty = system_enthalpy(T, P, stage feed),

where `stage.system_enthalpy` is the stage record's equilibrium system enthalpy
(without an added reaction-heat term or arbitrary phase enthalpy split). Fix a
stage temperature after attachment and free its `heat_duty` to compute the duty
of an isothermal stage. The model needs thermochemistry on every required
species; a missing inlet or stage caloric basis refuses attachment.

- On nonreactive liquid streams without solids, H_in = Σ_j n_j h_row1(T_in, P_in, x_in) on the
  liquid record, which matches `SystemEnthalpy` (Engine G3).
- On vapor streams, H_in evaluates the compatible neutral vapor record for the
  declared vapor support on `phase="vapor"`, avoiding a two-phase branch on a
  single-phase gas.
- On reactive or solid-bearing stages, boundary and side liquid feeds must have fixed positive
  temperature and pressure and fixed nonnegative species flows with positive
  total flow, electroneutrality within `charge_tolerance`, and nonnegative
  eliminated counter-ion weight. Their validated electroneutral weights map
  directly to native `eq.Amounts` for single-phase reactive liquid
  `SystemEnthalpy` at attachment, admitting fixed zero-inventory species (such
  as unloaded lean amine with zero liquid CO₂) and conserved spectator ions
  balanced by their counter-ions without introducing live zero ASL controls.
  `check_reactive_inlets` verifies read-only before coupled solves that fixed
  temperature, pressure, electroneutrality and all inlet weights and flows
  remain unmutated. Solid-bearing VL stages pin all solids to zero in the external
  liquid calculation to retain their reference. Each fluid carries only its own
  phase enthalpy between elements. In reactive VL without solids the interstage liquid carries the upstream
  `system_enthalpy − H_vapor`. In reactive LL each interstage inlet uses
  the upstream `phase_enthalpy[stream]` directly, including in countercurrent
  cascades. The stage balance uses the sum of both outlet enthalpies.
  The audit checks this sum against the independent system row.

With zero-weight property support, inlet enthalpy records retain zero flows.
A live ionic insertion at zero ionic strength remains singular. Engine 0.2.2
omits fixed zeros and refuses live zero coordinates and mixed structural-zero
and live ions. The vendored MEA
reactive VL stage check verifies the declared L+V adapter topology only:
provider-source `DomainWarning` messages remain visible, and unrestricted
stability reports a descending second-liquid trial (~98.9 wt% unloaded-basis
MEA, outside the 30 wt% qualification). The `examples.reactive_ll` fixture uses an unsalted
hydronium model, temperature-dependent acid and water dissociation and three
neutral caloric anchors. Its 293.15–323.15 K window tests numerical closure
on the declared branch. The packet's fixed permittivity and the hydrated
proton convention limit claims about experimental accuracy.

### Fixed-volume dynamics (`volume` and `energy=True`)

For neutral nonreactive LL or VL stages and reactive VL stages, build a
`FlowsheetBlock(dynamic=True, time_set=grid, time_units=...)` with **every**
time point. Build the `MSContactor` on it with `dynamic=False, has_holdup=False`
and both pressure and energy balances disabled on both streams. This leaves
one set of differential inventories per stage. Initialize the boundary and
side feeds at each time. Both outlets need free temperature and pressure
variables. PyNumero ASL is required at attachment for the scaled rank check.

For example, with streams named `liquid` and `vapor`, the caller can supply a
residence time, a valve coefficient in mol/(s Pa) and a downstream pressure.
These three inputs carry Pyomo units.

```python
import pyomo.environ as p
from epcsaft_pse import adapt_mscontactor, get_coupled_cyipopt_solver

def outlets(stage, t, e):
    return (
        stage.outlet_rate["liquid"] == stage.phase_amount["liquid"] / residence_time,
        stage.outlet_rate["vapor"] == valve_coefficient * (stage.pressure - downstream_pressure),
    )

adapter = adapt_mscontactor(
    m.fs.contactor, model=mixture, problem=problem, identity_component="ethane",
    temperature=T0, pressure=pressure_guess, energy=True, volume=V,
    initial_holdup=species_moles, outlet_closure=outlets, initial="state",
)
d = m.fs.contactor.equilibrium_dynamics
for (t, e), duty in d.heat_duty.items():
    duty.fix(heat_input_watts[t, e])
time = m.fs.time
p.TransformationFactory("dae.finite_difference").apply_to(
    m, wrt=time, nfe=len(time) - 1, scheme="BACKWARD",
)
result = get_coupled_cyipopt_solver(m).solve(m)
```

Supply a positive `volume` (m³) and an `initial_holdup` mapping from flowsheet
species to mol, each common to all stages or indexed by element. With
`initial="state"`, the adapter fixes the initial conserved inventories
and energy. With `initial="steady"`, it fixes their derivatives to zero
and uses the supplied amounts and temperature as guesses. Pressure remains
free in both cases. Neutral nonreactive stages require positive species
amounts and use the native fixed-temperature, fixed-volume flash.

For **reactive VL**, include every species in `initial_holdup`, with
nonnegative amounts. For electrolytes supply a charged flowsheet species as
`counter_ion`. The initial amounts and fixed liquid feed must meet
`charge_tolerance` with nonnegative eliminated weight. At each time, fix
the external liquid feed temperature, pressure and species flows before
attachment. The same `check_reactive_inlets` guard as for steady stages
applies. Rebuild after changing that feed. Reactive liquid side feeds are
unsupported. Mass ports require reaction-consistent species molar masses.

The reactive differential states are independent conserved amounts M and
energy. With charged species the number of material states equals the
species count minus one for charge and one per independent reaction.
The adapter selects one neutral feed basis B for all stages. It
tries neutral species first, then charge-balanced cation–anion pairs in
Engine order. It keeps the first basis that completes the independent
reactions and gives strictly positive M = A n at every initial holdup.
The projection satisfies Aν = 0 and A B = I, with zero counter-ion weight.
The equilibrium record receives B M. The balances apply A to the net species
flows. The adapter rejects dependent reactions and `reaction_keys` and
introduces no reaction extents. For reactive stages, `d.inventory_columns[k]`
gives the species coefficients of the neutral column for the zero-based
index k of `d.material_holdup[t, e, k]`. Nonreactive stages retain their
species indices. A fixed CO₂-free liquid feed is admissible on the MEA
stage. A CO₂-free initial inventory has no strictly positive basis.

For reactions, supply a `pressure` guess where both phases exist at the
initial temperature and inventory. The coupled solver determines P(0),
the split and U(0) from each element's equations at the initial time, holding
T(0), M(0) and volume fixed. It propagates a phase-boundary refusal without
searching for a different pressure. The liquid density calculation eliminates
the counter-ion at the true equilibrium composition.

The callback returns exactly two algebraic equalities per stage and time.
It can use `temperature`, `pressure`, `phase_amount[stream]` (mol),
`phase_volume[stream]` (m³) and `outlet_rate[stream]` (mol/s). It owns
the outlet policy and its operating range. The adapter checks the algebraic
Jacobian at the initial point and the steady Jacobian for a steady start.
Both checks hold caller inputs constant, including free variables the
callback adds to the stage. Prescribing level instead of determining
both rates can increase the differential index and is refused. Two constant
rates can pass the state check and fail the steady check. The coupled solver
calls `check_dynamic_contactor(m)` before solving. Call it directly before
using another solver. A changed grid, missing backward differences,
missing or inactive closures or balances, or altered initial conditions
require correction.
If the attached Engine omits a fixed zero from a boundary or side-feed
enthalpy record, rebuild before changing that flow. The dynamic guard
checks only omitted coordinates. Fixed reactive inlet guards still apply.

Each stage uses the Engine split of its inventory at its own T and P.
The phase volumes sum to V. The stored energy is **U = H − P V**, with
`system_enthalpy` and `energy_holdup` in MJ. The pressure term changes even
at constant volume. For a rigid vessel use the mechanical `SystemVolume`.
Engine 0.2.2's reactive `SystemInternalEnergy` uses the volume from the
pressure-dependent Gibbs reference. On the [MEA test trajectory](https://github.com/tannerpolley/epcsaft/issues/476#issuecomment-7669924906)
the two energies differ by about 24–27 J in 1.2 × 10⁸ J.

Outlet species rates equal phase mole fractions times the outlet molar rate,
converted to mass on mass ports. The second phase's
molar enthalpy comes from its property record and the first follows from
`(H − N₂ h₂) / N₁`. Each outlet carries its own rate times molar enthalpy,
reused by the receiving stage. Boundary and side feeds use their own inlet
states. Heat duty is positive into the stage and defaults to zero W. There
is no shaft or hydraulic work. The original stream material balances are
inactive and transfer variables are fixed to zero.

The balances convert amounts and MJ per flowsheet time unit to rates per
second. Reactive phase-amount equations are scaled by their initial amounts
so that large vessels can use the default solver tolerances.
Pyomo generates difference equations with a unitless time interval,
so whole-model unit checks flag those rows. The tests check the remaining
rows and compare seconds with minutes. Choose and refine the grid for the
problem. The [40 s heat-step checks](tests/test_mscontactor_dynamics.py)
use constant heat capacities for numerical verification. Water/isobutanol
runs exceed the source temperature and can exceed its pressure. Source
warnings remain visible. These checks establish neither experimental accuracy
nor unrestricted phase stability. The declared two phases must persist.
The [reactive MEA checks](tests/test_mscontactor_reactive_dynamics.py)
retain the declared L + V limit and source warnings above. For a 20 kW
step over 40 s, the largest estimated error across temperature, pressure
and both outlet rates at common 5 s points was 0.642% of the final
response at 64 backward steps. This grid result applies to that test
only. Removing the carbamate reaction adds an MEAH⁺–carbamate⁻ inventory.
That check uses zero-valued test calorics for the spectator freedom and
does not predict physical heats. Phase switching, charged nonreactive
stages, reactive LL, solids and prebuilt reaction packages remain outside
this dynamic model.

## Reaktoro bridge

Install `epcsaft-pse[reaktoro]` and the conda-forge `reaktoro` package in the
same environment. The bridge imports without either dependency.

`epcsaft_pse.reaktoro.stream_amounts(state, names)` maps source component keys
to Reaktoro species names. Pass the result to `aqueous_phase(parent, amounts)`
as the `aqueous_phase` option of a `ReaktoroBlock`. The bridge exchanges mol/s,
using the source molar masses for mass flows. Expressions get scaled equality
links. Use `initialize_coupled(*blocks)` before the coupled solve below.
The [hybrid brine example](src/epcsaft_pse/examples/hybrid_brine.py) shows how
`species_map` validates Engine IDs and charges and how `closure` separates
fixed-pH adjustments from dosing balances. Pass `water=mapping.water` to
report the water molar-mass difference.

`compile_network` takes a Reaktoro database, mappings from Reaktoro species
and minerals to Engine IDs, and independent element inventories. For example,

```python
from epcsaft_pse.reaktoro import compile_network

network = compile_network(
    database,  # reaktoro.PhreeqcDatabase("pitzer.dat")
    species={"H2O": "water", "Na+": "sodium-cation", "Cl-": "chloride-anion"},
    minerals={"Halite": "halite"}, inventories=["O", "Na"],
    temperature_range=(273.15, 423.15),
)
problem = network.problem(T=298.15, P=101325, feed=feed)  # Engine species amounts
config = network.parameter_block_config(model=mixture, problem=problem)
```

Pass `**config` to `ConservedEquilibriumParameterBlock`. Candidate solids
require Engine v10. The polynomial path uses the declared temperature range
in kelvin and the database reference pressure. For absolute Gibbs models such
as SUPCRT, supply explicit `primary` names and a fixed `temperature` in kelvin.
Default `solute_molality_ratios` sum the non-solvent mineral formulas; supply
explicit `solute_molality_ratios` whenever any selected non-solvent species is
not covered by a mineral (or no minerals are selected). Supply
`solid_molar_volumes` (m³/mol, keyed by Reaktoro mineral name) for database
minerals without a positive `V0`, and `database_file` for custom database
provenance. Inspect `network.provenance` for source parameters, versions,
reference conditions and conversion details.

## Solid and fluid onset in square flowsheets

Use `SolidOnsetBlock` for declared pure solids in one liquid. Supply a positive,
charge-balanced feed in mol for every species. The example uses a mixed chloride
mixture, 1 kg of water and a free KCl dose in mol.

```python
import pyomo.environ as p
from epcsaft_pse import SolidOnsetBlock, solve_onset
from epcsaft_pse.examples._salt_inputs import CL, K, NA, WATER, mixed_salt_declaration

m = p.ConcreteModel()
m.dose = p.Var(initialize=4, bounds=(1e-6, None))
m.crystal = SolidOnsetBlock(
    model=mixture, state={"temperature": 298.15, "pressure": 101325},
    feed={WATER: 1 / mixture.parameters.molar_masses[0],
          NA: 2 * m.dose, K: m.dose, CL: 3 * m.dose},
    counter_ion=CL, **mixed_salt_declaration(),
)
m.target = p.Constraint(expr=m.crystal.solid_amount["sylvite"] == 2)
result = solve_onset(m, method="exact")
```

Use a separate equality for a specification and leave solid amounts and
saturation indices free. For a known feed, omit the target and fix the dose.
The default Fischer–Burmeister continuation smooths precipitation and
dissolution. Exact mode follows it with a fixed-branch solve. Each new solve
releases those fixes. Check `result.converged` before using `result.solids`.
When `result.regular` is false, local sensitivities can reflect the smoothed
transition or a branch change. The stability gap is −ln(IAP/K).

### Neutral fluid trials

With the native [P12 phase-margin export](https://github.com/tannerpolley/epcsaft/issues/726),
the same block accepts fluid candidates alone or alongside solids. The released
Engine 0.2.2 supports solid onset and raises `NotImplementedError` for any
nonempty `fluid_phases`. Fixed-branch contactors are unchanged. Onset solves
require a square model with no active objective.

For example, to test water vapor over the mixed brine above, add this argument
to the block after importing `FluidOnsetPhase` from `epcsaft_pse`.

```python
fluid_phases=(FluidOnsetPhase("steam", "vapor", {WATER: 1.0}),),
```

The parent `phase="liquid"` supports bubble and second-liquid trials. For dew
onset use `phase="vapor"` with a liquid trial and no ions or solids. Supply at
least one candidate, with unique names and at most one fluid per kind. A
trial's `composition` gives positive starting weights for a stationary search.
Ions are excluded from fluid trials. Include every neutral species or name excluded
neutrals in `omit`, for example `omit=("carbon-dioxide",)` for a water-only
trial in a mixture containing dissolved carbon dioxide. This tests onset of a
phase without those species.

Leave `fluid_amount` (mol), `phase_margin` and `trial_fraction` free. If the
phase rule leaves amounts undetermined at fixed temperature and pressure,
free one state variable and specify an amount with a separate equality such
as `m.crystal.fluid_amount["steam"] == target`. The solver does not diagnose
a phase-rule violation from nonconvergence.

Read each `FluidOnsetState` in `result.fluids` for its branch, amount, margin,
composition and row residuals. At a regular solution the candidate is present
at zero margin or absent at nonnegative margin, up to smoothing and numerical
tolerance. At onset, sensitivities can change branch. A `no_trial` result means
only that the declared start found no separate stationary trial. Its amount
is zero and its margin and composition are undefined. Neither `converged` nor
`regular` certifies that candidate or global stability. Check `result.message`
for the candidate and native status. An unresolved trial fails the solve.
`result.history` includes unsuccessful continuation attempts and any second
pass needed when a held trial becomes favorable in the solved flowsheet.

## Coupled cyipopt solves

Install native `cyipopt` and the PyNumero ASL library (`idaes get-extensions`) for
coupled solves. Engine-only and generic `ExternalGreyBoxBlock` models run directly
through Pyomo and PyNumero without Reaktoro. Install the `reaktoro` extra
(`epcsaft-pse[reaktoro]`) only for hybrid models with active Reaktoro blocks or
when passing `reaktoro=True`; requesting it without the extra raises
`ModuleNotFoundError`. The `watertap` extra installs WaterTAP for its
property-package examples.

Call `get_coupled_cyipopt_solver(m).solve(m)` after initializing the blocks.
Import the helper from `epcsaft_pse`. It accepts `max_iter`, `linear_solver`,
`limited_memory`, `solver_options`, `scalar_type`, `dual_inf_tol`,
`constr_viol_tol`, `tol`, `pivtol`, `pivtolmax` and keyword `reaktoro`, with a
default tolerance of 1e-8. It preserves positive ion bounds, disables Ipopt’s
acceptable-level termination, forwards full or partial Pyomo `scaling_factor`
suffixes to cyipopt `user-scaling`, and registers the Engine ASL library alongside
existing libraries. Its solve first runs the read-only
`check_activity_reference(m)`, `check_enthalpy_consumers(m)` and
`check_reactive_inlets(m)`, and afterwards the read-only
`check_saturation_branch(m)`.

Use the same derivative order for every active EpcsaftBlock. The helper selects
exact Hessians for `derivatives="exact"` and limited-memory for
`derivatives="first_order"`. A grey box without a Hessian requires first-order
blocks. By default, reaktoro-pse 0.4.0 supplies an L-BFGS Hessian approximation
that can run alongside exact Engine Hessians. For exact equilibrium NL models
without active grey boxes, the solver passes `epcsaft.pynumero.EquilibriumPyomoNLP`
to Pyomo’s `CyIpoptNLP` interface so objective/constraint values and Jacobians use
separate value and first-order ASL readers while the exact Lagrangian Hessian is
evaluated at the current point only when requested (`CyIpoptNLP` probes Jacobian
and Hessian sparsity once at initialization). Non-equilibrium, first-order and
grey-box models retain `PyomoNLP` and `PyomoNLPWithGreyBoxBlocks`.
`ConservedEquilibriumParameterBlock` flowsheets use the same split ASL readers
and exact Hessians through `get_coupled_cyipopt_solver(m)`.

## Runnable examples

Each module exposes a `main()` and runs directly with `python -m` in the
configured environment. Run `pytest --pyargs epcsaft_pse` to check the
installed templates (add `--fail-on-skip` when running from the repository
root). The MCAS and crystallizer solves below use
exact derivatives, `tol=1e-12` and `constr_viol_tol=1e-12`. Their tests require
optimal termination, native replay of every bound output, and species and
outlet charge closure to relative tolerance 1e-10. Saturation indices use
an absolute replay tolerance of 1e-10 in natural-log units.

### High-salinity MCAS brine (S8a)

Run `python -m epcsaft_pse.examples.mcas_brine`. Starting with 1 kg/s of water
and 3 mol/s of NaCl at 298.15 K and 1 bar, the flowsheet withdraws 25% of the
water and retains the salt. Species balances are scaled by inlet flow.
`adapt_mcas` binds the MCAS concentrate to a property-mode block using Held,
Cameretti and Sadowski (2008), packet v3. At 4 mol/kg the osmotic pressure is
230.68 bar, water activity is 0.84523, and molar density is 57,712 mol/m³.
Enthalpy requires an additional thermochemistry record.

Against Hamer and Wu (1972), Table 16, the same mixture gives a 2.58% mean
absolute relative deviation in the **molality-scale mean ionic activity
coefficient** over all 21 NaCl rows from 0.001 through 2 mol/kg, within the
10% screen. The module prints every signed deviation from 2.5 through 6 mol/kg
without an accuracy gate. The largest is +5.64% at 4.5 mol/kg.

### NaCl–KCl–water crystallizer (S8b)

Run `python -m epcsaft_pse.examples.crystallizer`. At 298.15 K and 101,325 Pa,
dose NaCl and KCl in a 2:1 mole ratio into 1 kg water. An equilibrium block
with halite and sylvite declared present solves for the dose that yields 2 mol
sylvite. It takes 7.71172 mol NaCl and 3.85586 mol KCl, yielding 2.08529 mol
halite. Along the same dosing line, the flowsheet separately sets sylvite's
property-mode `saturation_index` (the `solid_saturation` equation) to zero.
This predicts onset at 2.27562 mol KCl, where halite remains undersaturated
(ln(IAP/K) = −0.43439). The block scales amount rows by initialized values
and uses unit scale for saturation indices.

| Invariant, mol/kg water | Held 2014 strategy 2 v2 | Lovera 2019 Table 3 | Deviation | PHREEQC pitzer.dat | Deviation |
|---|---:|---:|---:|---:|---:|
| NaCl | 5.62643 | 5.105 | +10.21% | 5.1065 | +10.18% |
| KCl | 1.85586 | 2.183 | −14.99% | 2.0902 | −11.21% |

Both salts miss the 10% Lovera screen. The single-salt packet was assessed
through 4.5 mol/kg at 1 bar. Its mixed-salt parameter bias limits this
example to checking numerical coupling and conservation. The mixed-salt
solubilities remain unvalidated. The cold audit checks the declared solid
amounts. The Engine excludes solid-bearing states from its stability search.

Energy closure is demonstrated separately for **halite only**. A homogeneous
inlet containing 7 mol NaCl in 1 kg water precipitates 0.38734 mol halite
isothermally with a computed enthalpy change of −1.9812 kJ (heat release).
This duty checks enthalpy-basis consistency and coupling only and is **not** a
validated heat of crystallization: `held-2014-strategy2/2` covers 298.15 K
only (with fixed water permittivity 78.09 and no validated temperature
derivatives) and the batch (7 to 6.613 mol/kg) exceeds its 4.5 mol/kg
single-salt domain. Both enthalpies use the same NIST–JANAF
halite v1 record, Clarke–Glew dissolution law and Engine ideal-water reference.
Water inventory and temperature are equal across the batch, so the ideal-water
enthalpy cancels in the duty. The inlet is held all liquid for its enthalpy
calculation. The sylvite
declaration provides its dissolution law and molar volume only.

### Reactive countercurrent solvent extraction (S8c)

Run `python -m epcsaft_pse.examples.reactive_sx`. Five isothermal
`MSContactor` stages use the published sodium acetate/water/1-butanol D1
packet v1. The two inlets carry 1 mol/s combined, on the species basis
of an equal-mass blend of the first measured tie-line endpoints. The aqueous
inlet carries 85% of the water, 5% of the 1-butanol and 99% of the sodium
acetate. The organic inlet carries the balance. Both phases admit all
seven species. The reaction constants use the water infinite-dilution
molality standard state at 1 mol/kg.

`adapt_mscontactor` scales bound flow variables and their equations by
the inverse initialized flow magnitude. The solver uses exact Engine ASL
derivatives with `tol=1e-12` and `constr_viol_tol=1e-12`. The five-stage
solve terminates optimal, with at most 3.84e-16 scaled inventory residual,
3.78e-16 charge residual relative to absolute charge flow, and 5.33e-13
relative error against direct native replay. The acceptance limit for
each check is 1e-10. Inventory scales use the inlet inventory or the sum of
absolute balance terms when the inlet inventory is zero. All five stage
audits recover the same cold split and find no stability witness in the
trial set.

The raffinate and extract are 0.701423 and 0.298577 mol/s. The extract
contains 1.0343% of the inlet sodium acetate on a sodium basis and 1.0366%
of the total inlet acetate on an acetate plus acetic acid basis. The
cascade forms 5.336e-7 mol/s acetic acid, of which 65.59% leaves in the
extract. The raffinate carries 0.003104 mol/s of 1-butanol, 1.8788% of the
combined inlet. The extract carries 0.136181 mol/s of water, 16.9195% of
the combined inlet. Subtracting the same-phase inlet flows gives a net
aqueous 1-butanol transfer of −0.005156 mol/s and a net organic water
transfer of +0.015450 mol/s. The module prints all stage compositions.

Four single-stage comparisons use the CH₃COONa tie lines from
**Mohammad et al. (2016), supporting information Table S1**. Ascani et al.
(2022) supplies the acetic acid inputs in D1. The comparison uses the Engine's
ternary mass-fraction basis with sodium as the analytical salt marker. The
mean absolute mass-fraction deviation is 0.010400 over both phases, beside
the source's Table 4 value of 0.01793. Twenty-three of 24 deviations exceed
the reported measurement standard uncertainty. Aqueous 1-butanol is
underpredicted in all four rows, by up to 0.025437 in mass fraction. Organic
salt is also underpredicted in all four rows. The module prints every signed
deviation. These discrepancies limit the example to numerical verification
of the flowsheet coupling. [Mohammad et al. (2016)](https://doi.org/10.1016/j.fluid.2016.05.001)
[Ascani et al. (2022)](https://doi.org/10.1039/D2CC02943J)

The domain is **298.15 K and 1 bar only**. A vanishing liquid phase is
outside the domain. D1 sets unprinted pair `k_ij` and `l_ij` to zero and
uses uncorrected Wolbach–Sandler rules for unprinted acetic acid
cross-association pairs.

### Hybrid brine concentration (S8d)

Run `python -m epcsaft_pse.examples.hybrid_brine` in the configured environment.
At 298.15 K and 1 bar the example optimizes water recovery and HCl dose subject
to calcite scaling tendency ≤ 1. Reaktoro supplies the tendency and outlet pH.
ePC-SAFT supplies the NaCl concentrate's osmotic pressure. The objective weights
are illustrative and carry no real-plant claim.

The importable `main(initial_recovery=0.3, derivatives="exact")` returns the
optimum, block audit, and signed balance residuals in mol/s. The separator
balances use analytical feed and outlet flows. Reaktoro reconstructs the
undosed concentrate at pH 7.5. This adjusts H, O, and Cl, including about
+0.000133 mol/s of Cl at the optimum. The result reports each adjustment.
Across subsequent HCl dosing, all six elements close on the speciated basis.

The model divides each separator balance by its feed rate and scales the HCl
dose by 1,000 s/mol. The solver uses `tol=1e-10`, `constr_viol_tol=1e-10`, and
`dual_inf_tol=1e-8`. Run `pytest --pyargs epcsaft_pse.examples` to check both
starting recoveries and both Hessian modes against the pinned optimum, standalone
Reaktoro, and native ePC-SAFT.

## Example inputs

The examples read Engine packets and reference inputs at run time, not at
import. They look in `EPCSAFT_PACKETS_DIR` for packets and in
`EPCSAFT_SOURCE_DIR` for an epcsaft checkout or extracted GitHub release
archive (`epcsaft-<version>.tar.gz` from the matching `v<version>` tag on
[tannerpolley/epcsaft releases](https://github.com/tannerpolley/epcsaft/releases/tag/v0.2.2)).
The public `epcsaft` PyPI wheel and PyPI sdist do not ship these example
packets or `engine/` reference files, so PyPI wheel users must extract the
GitHub release archive and set `EPCSAFT_SOURCE_DIR` before running the
examples. Without either variable, a local wheel pin supplies the files
fetched beside it, and installed packages fall back to
`epcsaft.installed_packet_root()`.

## Maintainer setup

The source distribution omits `tests/`, so work from a git checkout. Install
Bash, GitHub CLI, jq, curl, uv and Conda with conda-forge. From the
repository root, authenticate with `gh auth login`, then run:

```sh
scripts/fetch-engine-inputs.sh --python 3.13
conda create --yes --override-channels -c conda-forge -n epcsaft-pse-native python=3.13 cyipopt reaktoro
conda activate epcsaft-pse-native
uv venv --python "$CONDA_PREFIX/bin/python" --system-site-packages
uv sync --locked
uv pip install --python .venv/bin/python --no-deps "$(python3 scripts/engine_pin.py resolve --python 3.13 | jq -er '.wheels[0].wheel_path')"
export IDAES_DATA="$PWD/build/idaes"
.venv/bin/idaes get-extensions --distro ubuntu2404
.venv/bin/ruff check
.venv/bin/mypy src tests
.venv/bin/pytest --fail-on-skip
```

`uv.lock` resolves across CPython 3.12–3.14 without a platform-restricted or
local-path wheel pin. [engine-pin.json](engine-pin.json) records compatible
released Engine tags using the Engine's `VERSION/ABI/PLATFORM` wheel manifest
keys and per-wheel SHA-256 digests, while retaining the `v0.2.2` `cp313` replay
record for `epcsaft-pse#5` parity checks. `scripts/fetch-engine-inputs.sh`
selects the host `VERSION/ABI/PLATFORM` wheel (or `--source-only` when Conda
supplies the Engine, or `--manifest` for a candidate `wheels.json`), verifies
that the annotated `v*` release tag in `tannerpolley/epcsaft` peels to the
pinned commit, compares GitHub's asset digest, `.sha256` sidecar, `release.json`
and wheel archive digest, and keeps the verified wheel under
`build/engine-wheels/` so `epcsaft.provenance()` hashes its local wheel file.
The script fetches the sodium acetate/water/1-butanol, water/isobutanol,
methane/ethane, aqueous electrolyte and halite test packets and the S8c Table S1
comparison inputs from the public Engine source at the same commit.

Conda supplies the native cyipopt and Reaktoro modules. The virtual environment
inherits them from its Conda interpreter. The default uv dev group installs
all three extras for the full test suite. For optional-framework environments,
`watertap`, `prommis` and `reaktoro` remain separately resolvable (for example
`uv sync --locked --no-dev --extra prommis`). IDAES supplies the Ipopt executable
and the PyNumero ASL library. The CI `optional-extras` job builds isolated
`base`, `watertap`, `reaktoro` and `prommis` environments and runs
`scripts/check_optional_extras.py`; a base import never qualifies optional
solvers.

`scripts/check_joint_install.py` verifies built `epcsaft-pse` distributions and
clean-environment joint installs (`pip check`, installed provenance, native ASL
`fgh=2` evaluation, and `EpcsaftBlock` initialization and audit). Routine CI
runs the `0.2.2` wheel floor across CPython 3.12, 3.13 and 3.14 alongside the
released (`2.13.0`) and pinned (`ebea0f54`) IDAES full-dependency jobs and
`optional-extras`. For candidate or release checks, use `workflow_dispatch` or
`workflow_call`. The `candidate-wheels` job checks all 15 `epcsaft[idaes]` +
`epcsaft-pse` pairs (CPython 3.12–3.14 × five wheel platforms). The
`candidate-conda` job retains the Conda Engine on `linux-64`, `win-64`,
`osx-arm64` and `osx-64`.

For dry runs, prefer `engine_run_id` and `conda_run_id` with
`ENGINE_CANDIDATE_TOKEN` scoped to **Actions read** on `tannerpolley/epcsaft`.
This downloads `release-assets` and `conda-packages-*` without write access.
A published `v*` tag uses the workflow token. To fetch a `dry-run-v*` draft
by `engine_tag`, [GitHub requires push access](https://docs.github.com/en/rest/releases/releases#list-releases).
Use that route only with a push-authorized identity and **Contents write**
on the Engine repository.

The full-dependency job also runs on the pinned phase-routing IDAES
(`uv pip install --no-deps "idaes-pse @ git+https://github.com/tannerpolley/idaes-pse@ebea0f5442c8339d2732a30cf125d43329e43f08"`).
Tests that need `Flash(phase_outlet_map=...)` are strict expected failures on
IDAES 2.13.0, so `--fail-on-skip` passes on both.

CI fetches the public release with the workflow's own read-only token, so the
full job also runs on fork pull requests. Keep the wheel local to the checkout
or CI runner.
