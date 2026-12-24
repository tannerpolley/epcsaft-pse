"""Engine activities on the electroneutral states of a WaterTAP DSPM-DE nanofiltration unit (S4a)."""

import importlib
from collections.abc import Iterable, Mapping
from typing import Any

from epcsaft import Mixture
from idaes.core import MaterialFlowBasis, StateBlockData  # type: ignore[import-untyped]
from pyomo.common.collections import ComponentMap  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import replace_expressions  # type: ignore[import-untyped]
from pyomo.environ import Constraint, Expression, value  # type: ignore[import-untyped]
from pyomo.environ import units as u

from ._capabilities import supports_bulk_relative_permittivity
from .adapters import adapt_mcas
from .block import ActivityReferenceError, check_activity_reference
from .composition import elimination_coefficients

_STATES = {
    "bulk": lambda unit: (unit.feed_side.properties_in, unit.feed_side.properties_out),
    "interface": lambda unit: (unit.feed_side.properties_interface,),
    "permeate": lambda unit: (unit.permeate_side, unit.mixed_permeate),
}


def _require(module: str, extra: str) -> Any:
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"{module} is not installed. Install epcsaft-pse[{extra}].", name=error.name
        ) from error


def _inside(block: Any, ancestor: Any) -> bool:
    while block is not None:
        if block is ancestor:
            return True
        block = block.parent_block()
    return False


class NanofiltrationAdapter:
    """Engine activity rows on a DSPM-DE unit. Read audit(); call detach() to restore the unit."""

    def __init__(
        self,
        unit: Any,
        model: Mixture,
        species: Mapping[str, str],
        counter_ion: str,
        locations: Iterable[str],
        permittivity: bool,
    ) -> None:
        self.unit = unit
        self.model = model
        self.species = dict(species)
        self.counter_ion = counter_ion
        self.states: list[Any] = []
        # (state, its component names before adapting, the names the completed adaptation added)
        self._built: list[tuple[Any, set[str], list[str]]] = []
        self._deactivated: list[Any] = []
        self._solvation: list[tuple[Any, Any]] = []
        self._eps: dict[Any, Any] = {}
        self._bounds = ComponentMap()
        self._dielectric: float | None = None
        self.permittivity: dict[str, Any] | None = None

        params = unit.config.property_package
        if set(self.species) != set(params.component_list):
            raise ValueError("species must map every MCAS component to an Engine component")
        live = permittivity and supports_bulk_relative_permittivity()
        if permittivity and not live:
            for b in unit.model().block_data_objects(descend_into=True):
                if isinstance(b, StateBlockData) and b.params is params and not _inside(b, unit):
                    raise ValueError(
                        f"MCAS parameter block {params.name} is shared with {b.name}. Give the "
                        "nanofiltration unit a dedicated parameter block to adapt its permittivity."
                    )
        try:
            for location in locations:
                for indexed in _STATES[location](unit):
                    for key, state in indexed.items():
                        self._adapt(state, key[0] if isinstance(key, tuple) else key, location == "interface")
            if live:
                self._attach_permittivity(params)
            elif permittivity:
                self._dielectric = value(params.dielectric_constant)
                self._refresh_permittivity()
        except Exception:
            self._restore()  # a refused adaptation leaves the unit as it was
            raise
        if permittivity and not live:
            unit._epcsaft_check = self._check_permittivity
            unit._epcsaft_refresh = self._refresh_permittivity
        original = unit.initialize

        def initialize(*args: Any, **kwargs: Any) -> Any:
            check_activity_reference(unit)  # read-only; raises before any WaterTAP work
            return original(*args, **kwargs)

        unit.initialize = initialize

    def _adapt(self, state: Any, t: Any, interface: bool) -> None:
        inlet = self.unit.feed_side.properties_in[t]
        before = set(state.component_map())
        added: list[str] = []
        self._built.append((state, before, added))
        _ = state.act_coeff_phase_comp  # build on demand; detach() removes what the adapter built
        ions = list(state.params.solute_set)
        for var in state.flow_mol_phase_comp.values():
            self._bounds.setdefault(var, var.lb)
        state.epcsaft_activity = adapt_mcas(
            state,
            model=self.model,
            species=self.species,
            counter_ion=self.counter_ion,
            composition="flow_mol_phase_comp",
            temperature=inlet.temperature,
            # WaterTAP defines no interface pressure; the fixed inlet pressure keeps DOF unchanged.
            pressure=inlet.pressure if interface else None,
            outputs={("activity", j): None for j in ions},
        )
        activity = state.epcsaft_activity.outputs
        for p in state.phase_list:
            for j in ions:
                row = state.eq_act_coeff_phase_comp[p, j]
                row.deactivate()
                self._deactivated.append(row)
        state.eq_act_coeff_epcsaft = Constraint(
            state.phase_list,
            ions,
            rule=lambda b, p, j: b.act_coeff_phase_comp[p, j] * b.conc_mol_phase_comp[p, j]
            == activity["activity", j] * 1000 * u.mol / u.m**3,
        )
        added.extend(n for n in state.component_map() if n not in before)
        self.states.append(state)

    def _attach_permittivity(self, params: Any) -> None:
        unit = self.unit
        key = ("bulk_relative_permittivity", None)
        for t in unit.flowsheet().time:
            inlet = unit.feed_side.properties_in[t]
            before = set(inlet.component_map())
            added: list[str] = []
            self._built.append((inlet, before, added))
            flows = (
                inlet.flow_mass_phase_comp
                if inlet.get_material_flow_basis() == MaterialFlowBasis.mass
                else inlet.flow_mol_phase_comp
            )
            for var in flows.values():
                self._bounds.setdefault(var, var.lb)
            inlet.epcsaft_permittivity = adapt_mcas(
                inlet, model=self.model, species=self.species, counter_ion=self.counter_ion, outputs={key: None}
            )
            block = inlet.epcsaft_permittivity
            # Use the expression across state boundaries so local initialization needs no extra free Var.
            block.value_expression = Expression(expr=block._expressions[key])
            block._refresh_outputs(initialize=True)
            self._eps[t] = block.value_expression
            added.extend(n for n in inlet.component_map() if n not in before)

        def substitute(expr: Any, t: Any) -> Any:
            return replace_expressions(
                expr, {id(params.dielectric_constant): self._eps[t]}, remove_named_expressions=False
            )

        for (t, _), energy in unit.gibbs_solvation_comp.items():
            self._solvation.append((energy, energy.expr))
            energy.set_value(substitute(energy.expr, t))
        for state in unit.block_data_objects(descend_into=True):
            if not isinstance(state, StateBlockData) or state.params is not params:
                continue
            row = state.component("eq_debye_huckel_constant")
            if row is None:
                continue
            idx = state.index()
            t = idx[0] if isinstance(idx, tuple) else idx
            added = []
            self._built.append((state, set(state.component_map()), added))
            # Substitute in the scaled equation itself, including any WaterTAP scaling transform.
            state.eq_debye_huckel_constant_epcsaft = Constraint(expr=substitute(row.expr, t))
            row.deactivate()
            self._deactivated.append(row)
            added.append("eq_debye_huckel_constant_epcsaft")

    def _fixed_inlet(self) -> Any:
        inlets = [self.unit.feed_side.properties_in[t] for t in self.unit.flowsheet().time]
        for inlet in inlets:
            if not inlet.temperature.fixed:
                raise ActivityReferenceError(
                    f"{self.unit.name}: the Engine permittivity is value-only and needs a fixed inlet temperature."
                )
        first = inlets[0]
        base = value(first.temperature)
        for inlet in inlets[1:]:
            temperature = value(inlet.temperature)
            if abs(temperature - base) > 1e-12 * max(abs(temperature), abs(base), 1.0):
                raise ActivityReferenceError(
                    f"{self.unit.name}: inlet temperatures ({base} K, {temperature} K) differ across time points "
                    f"for shared value-only permittivity."
                )
        return first

    def _check_permittivity(self) -> None:
        temperature = value(self._fixed_inlet().temperature)
        assert self.permittivity is not None
        frozen = self.permittivity["temperature"]
        if abs(temperature - frozen) > 1e-12 * max(abs(temperature), abs(frozen), 1.0):
            raise ActivityReferenceError(
                f"{self.unit.name}: inlet temperature {temperature} K differs from the permittivity "
                f"reference {frozen} K. Call refresh_activity_references()."
            )

    def _refresh_permittivity(self) -> None:
        inlet = self._fixed_inlet()
        inverse = {j: k for k, j in self.species.items()}
        flows = {k: value(inlet.flow_mol_phase_comp["Liq", k]) for k in self.species}
        charges = dict(zip(self.model.component_ids, self.model.parameters.charge_numbers, strict=True))
        coefficients = elimination_coefficients({k: charges[j] for k, j in self.species.items()}, self.counter_ion)
        flows[self.counter_ion] = sum(a * flows[k] for k, a in coefficients.items())
        total = sum(flows.values())
        x = [flows[inverse[j]] / total for j in self.model.component_ids]
        T, P = value(inlet.temperature), value(inlet.pressure)
        permittivity = self.model.state(T, P=P, x=x, phase="liquid").bulk_relative_permittivity
        self.unit.config.property_package.dielectric_constant.set_value(permittivity)
        self.permittivity = {
            "mode": "value_only",
            "temperature": T,
            "pressure": P,
            "x": dict(zip(self.model.component_ids, x, strict=True)),
            "value": permittivity,
            "original": self._dielectric,
        }

    def audit(self) -> dict[str, Any]:
        permittivity = self.permittivity
        if self._eps:
            points = {}
            for t, expr in self._eps.items():
                inlet = self.unit.feed_side.properties_in[t]
                weights = [value(w) for w in inlet.epcsaft_permittivity._composition.weights.values()]
                total = sum(weights)
                points[t] = {
                    "temperature": value(inlet.temperature),
                    "pressure": value(inlet.pressure),
                    "x": dict(zip(self.model.component_ids, (w / total for w in weights), strict=True)),
                    "value": value(expr),
                }
            permittivity = {"mode": "live", "points": points}
        return {
            "states": {s.name: s.epcsaft_activity.audit() for s in self.states},
            "permittivity": permittivity,
        }

    def detach(self) -> None:
        """Remove the adapter rows and blocks, reactivate the MCAS rows and restore permittivity and initialize."""
        del self.unit.initialize
        self.unit.__dict__.pop("_epcsaft_check", None)
        self.unit.__dict__.pop("_epcsaft_refresh", None)
        self._restore()

    def _restore(self) -> None:
        for energy, original in reversed(self._solvation):
            energy.set_value(original)
        self._solvation.clear()
        self._eps.clear()
        for row in self._deactivated:
            row.activate()
        for state, before, added in reversed(self._built):
            # A failed adaptation recorded no names; remove what it built before failing.
            for name in reversed(added or [n for n in state.component_map() if n not in before]):
                state.del_component(name)
        for var, lb in self._bounds.items():
            var.setlb(lb)
        if self._dielectric is not None:
            self.unit.config.property_package.dielectric_constant.set_value(self._dielectric)
        self.states, self._built, self._deactivated, self._bounds = [], [], [], ComponentMap()
        self.permittivity = None


def adapt_nanofiltration_dspmde(
    unit: Any,
    *,
    model: Mixture,
    species: Mapping[str, str],
    counter_ion: str,
    locations: Iterable[str] = ("bulk", "interface", "permeate"),
    permittivity: bool = False,
) -> NanofiltrationAdapter:
    """Replace the MCAS activity coefficients of electroneutral DSPM-DE states with Engine activities.

    In each adapted state, act_coeff·c = a_j·1000 mol/m³ replaces the MCAS row, which is
    deactivated, so per-state DOF stays 0. Pore states keep WaterTAP's coefficients.
    `permittivity=True` uses live inlet permittivity per time point when supported.
    Older Engines require fixed inlet temperature and a dedicated MCAS parameter block.
    """
    nf = _require("watertap.unit_models.nanofiltration_DSPMDE_0D", "watertap")
    if not isinstance(unit, nf.NanofiltrationData):
        raise TypeError("unit must be a WaterTAP NanofiltrationDSPMDE0D")
    locations = tuple(locations)
    if unknown := [loc for loc in locations if loc not in _STATES]:
        raise ValueError(
            f"Unsupported location(s) {unknown}. Choose from {tuple(_STATES)}; pore states keep "
            "WaterTAP's activity coefficients."
        )
    return NanofiltrationAdapter(unit, model, species, counter_ion, locations, permittivity)
