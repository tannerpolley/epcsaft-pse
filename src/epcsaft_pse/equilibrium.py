"""Bind the pinned Engine's declared-support equilibrium record to Pyomo."""

from dataclasses import replace
from math import isclose, ulp
from typing import Any

from epcsaft import equilibrium as eq
from epcsaft.idaes import PropertyExternalFunction, asl_library
from pyomo.environ import units as u  # type: ignore[import-untyped]
from pyomo.environ import value

from .composition import Composition, elimination_coefficients, magnitude

type OutputKey = tuple[str, tuple[str, str] | str | None]
AMOUNT_RTOL = 1e-6
EQUILIBRIUM_UNITS = {
    "phase_comp_amount": u.mol,
    "solid_amount": u.mol,
    "system_enthalpy": u.J,
}
_SYMBOLS = {
    "phase_comp_amount": "phase_component_amount",
    "solid_amount": "solid_amount",
    "system_enthalpy": "system_enthalpy",
}


def feed_amounts(ids: Any, offset: Any, matrix: Any, controls: Any) -> dict[str, float]:
    """Species amounts of the affine feed map, offset + matrix·controls."""
    amounts: dict[str, float] = {}
    # Match C++ AslFeedMap::amounts sequential accumulation. Python sum() compensates
    # rounding, and a record whose anchor feed differs in the last bit refuses its own
    # anchor ("central result does not match the compiled system").
    for species, base, row in zip(ids, offset, matrix, strict=True):
        total = float(base)
        for a, v in zip(row, controls, strict=True):
            total += a * v
        amounts[species] = total
    return amounts


def compile_record(
    model: Any,
    problem: eq.Problem,
    continuation: Any,
    offset: Any,
    matrix: Any,
    controls: Any,
    identity: int,
    minimum_gap: float,
    *,
    warm_start: bool | None = None,
) -> str:
    """Compile the declared-support ASL record anchored at the feed map's value at controls."""
    anchor = replace(problem, feed=eq.Amounts(feed_amounts(model.component_ids, offset, matrix, controls)))
    return eq.asl_record(
        model,
        anchor,
        continuation if continuation is not None else eq.Continuation(),
        offset,
        matrix,
        controls,
        identity,
        minimum_gap,
        warm_start=warm_start,
    )


class EquilibriumRows:
    def __init__(self, block: Any, composition: Composition, state: tuple[Any, Any]):
        cfg = block.config
        if not isinstance(cfg.problem, eq.Problem):
            raise TypeError("Equilibrium mode requires an epcsaft.equilibrium.Problem as problem")
        self.model = cfg.model
        self.state = state
        self.keys = composition.keys
        self.ids = self.model.component_ids
        ion = composition.counter_ion
        if ion is not None and (cfg.feed_matrix is not None or cfg.feed_offset is not None):
            raise ValueError("A charged equilibrium uses the counter_ion feed map")
        controls = [k for k in self.keys if k != ion]
        if cfg.feed_controls is None:
            self.controls = tuple(composition.weights[k] for k in controls)
        else:
            # The columns carry mol per declared control unit.
            self.controls = tuple(x / u.get_units(x) for x in cfg.feed_controls)
        eliminated = elimination_coefficients(composition.charges, ion)
        self.matrix = (
            tuple(tuple(row) for row in cfg.feed_matrix)
            if cfg.feed_matrix is not None
            else [
                [eliminated.get(k, 0.0) if i == ion else float(i == k) for k in controls] for i in self.keys
            ]
        )
        self.offset = tuple(cfg.feed_offset) if cfg.feed_offset is not None else [0.0] * len(self.ids)
        anchor = self.problem_at_inputs(cfg.problem)
        self.problem = anchor
        if isinstance(anchor.phases, eq.Discover):
            raise TypeError("Equilibrium ASL requires declared phases")
        self.phases = [p.name for p in anchor.phases]
        self.solids = [s.name for s in anchor.solids]
        if len(set(self.phases)) != len(self.phases) or len(set(self.solids)) != len(self.solids):
            raise ValueError("Equilibrium phase names and solid names must each be unique")
        identity = cfg.identity_component
        if identity is None and len(self.phases) == 2:
            raise ValueError("Two phases require identity_component, richer in the first declared phase")
        if isinstance(identity, str):
            identity = self.keys.index(identity) if identity in self.keys else self.ids.index(identity)
        self.minimum_gap = cfg.minimum_gap if cfg.minimum_gap is not None else (ulp(1.0) if len(self.phases) == 2 else 0.0)
        # A prebuilt record (ConservedEquilibriumParameterBlock) is shared by every state block.
        record = cfg.record if "record" in cfg else None
        if record is None:
            record = compile_record(
                self.model,
                anchor,
                cfg.continuation,
                self.offset,
                self.matrix,
                [value(c) for c in self.controls],
                identity or 0,
                self.minimum_gap,
                warm_start=cfg.warm_start,
            )
        self.record = record
        self.args = (
            *state,
            *self.controls,
            *self.model.active_parameter_values,
            record,
        )
        self.functions = {}
        suffix = "_first_order" if block.derivatives == "first_order" else ""
        for name, symbol in _SYMBOLS.items():
            callback = PropertyExternalFunction(
                library=str(asl_library()),
                function="epcsaft_equilibrium_" + symbol + suffix,
            )
            block.add_component(name, callback)
            self.functions[name] = callback

    def problem_at_inputs(self, problem: eq.Problem) -> eq.Problem:
        amounts = feed_amounts(self.ids, self.offset, self.matrix, [value(c) for c in self.controls])
        return replace(
            problem,
            T=value(self.state[0]),
            P=value(self.state[1]),
            feed=eq.Amounts(amounts),
        )

    def row(self, key: OutputKey) -> Any:
        name, index = key
        selectors = []
        if name == "phase_comp_amount":
            if not isinstance(index, tuple) or len(index) != 2:
                raise ValueError("phase_comp_amount takes (phase name, flowsheet species)")
            phase, species = index
            selectors = [self.phases.index(phase), self.keys.index(species)]
        elif name == "solid_amount":
            if not isinstance(index, str) or index not in self.solids:
                raise ValueError(f"Unknown equilibrium solid {index!r}")
            selectors = [self.solids.index(index)]
        elif index is not None:
            raise ValueError(f"{name} takes index None")
        return self.functions[name](*self.args, *map(str, selectors))

    def _amounts(self, result: eq.EquilibriumResult) -> dict[OutputKey, float]:
        if result.phase_count != len(self.phases) or len(result.solid_amounts) != len(self.solids):
            raise ValueError("Native equilibrium changed the declared phase set: " + result.message)
        amounts: dict[OutputKey, float] = {}
        for p, name in enumerate(self.phases):
            for k, x in zip(self.keys, result.phase_mole_fractions(p), strict=True):
                amounts["phase_comp_amount", (name, k)] = result.amounts[p] * x
        for name, n in zip(self.solids, result.solid_amounts, strict=True):
            amounts["solid_amount", name] = n
        return amounts

    def audit(self, outputs: dict[OutputKey, Any]) -> dict[str, Any]:
        try:
            problem = self.problem_at_inputs(self.problem)
        except (RuntimeError, ValueError) as error:
            return {
                "cold": {"status": "failed", "message": str(error)},
                "stability": {"status": "refused", "message": str(error)},
            }
        keys: list[OutputKey] = [("phase_comp_amount", (p, k)) for p in self.phases for k in self.keys]
        keys += [("solid_amount", s) for s in self.solids]
        cold = None
        try:
            cold = eq.solve_equilibrium(self.model, problem)
            if not cold.success:
                raise ValueError(cold.message)
            expected = self._amounts(cold)
            # A trace gets the same relative check as a major component. Structural zeros stay zero.
            differences = []
            for k, n in expected.items():
                actual = value(magnitude(outputs[k], u.mol)) if k in outputs else value(self.row(k))
                if not isclose(n, actual, rel_tol=AMOUNT_RTOL):
                    differences.append(k)
            check = {
                "status": "different" if differences else "same",
                "differences": differences,
            }
        except (RuntimeError, ValueError) as error:
            check = {"status": "failed", "message": str(error)}

        try:
            # Stability requires a native result at the ASL split, even if a bound Var
            # was edited or the cold solve landed at a different stationary point.
            amounts = {k: value(self.row(k)) for k in keys}

            def matches(result: eq.EquilibriumResult) -> bool:
                return result.success and all(
                    isclose(n, amounts[k], rel_tol=AMOUNT_RTOL) for k, n in self._amounts(result).items()
                )

            central = cold
            if central is None or not matches(central):
                assert not isinstance(problem.phases, eq.Discover)
                phases = []
                for phase in problem.phases:
                    ns = {
                        species: amounts["phase_comp_amount", (phase.name, k)]
                        for k, species in zip(self.keys, self.ids, strict=True)
                        if species in (phase.support or ())
                    }
                    total = sum(ns.values())
                    phases.append(
                        replace(
                            phase,
                            composition_guess={k: n / total for k, n in ns.items()},
                        )
                    )
                problem = replace(problem, phases=phases)
                central = eq.solve_equilibrium(self.model, problem)
                if not matches(central):
                    raise ValueError("Native replay did not recover the ASL phases: " + central.message)
            report = eq.stability_test(eq.compile_problem(self.model, problem), central)
            status = {
                "resolved_descent": "witness found",
                "no_witness": "none found (not a certificate)",
            }.get(report.descent, "refused")
            stability = {"status": status, "message": report.message}
        except (RuntimeError, ValueError) as error:
            stability = {"status": "refused", "message": str(error)}
        return {"cold": check, "stability": stability}
