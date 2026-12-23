"""Open steady SX recycles, solve the sections in order, then close the flowsheet."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal

import pyomo.environ as p  # type: ignore[import-untyped]
from idaes.core.solvers import get_solver  # type: ignore[import-untyped]
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from idaes.core.util.model_statistics import degrees_of_freedom  # type: ignore[import-untyped]
from pyomo.util.subsystems import TemporarySubsystemManager  # type: ignore[import-untyped]

from .stages import ContactorEquilibrium


@dataclass(frozen=True)
class SXSection:
    """One adapt_mscontactor result and its feed-forward scalar connection constraints."""

    equilibrium: ContactorEquilibrium
    feeds: Sequence[Any] = ()

    def reanchor(self) -> None:
        for stage in self.equilibrium.stages.values():
            stage.equilibrium.reanchor()


@dataclass(frozen=True)
class SXCircuitResult:
    """Coupled solver result and the final open-loop sweep's scaled tear mismatch."""

    solution: Any
    iterations: int
    tear_residual: float


def _diagnostics(block: Any) -> str:
    residuals = []
    unavailable = []
    for row in block.component_data_objects(p.Constraint, active=True):
        try:
            slack = row.slack()
            if not isfinite(slack):
                unavailable.append(row.name)
                continue
            violation = max(0.0, -slack)
        except (ValueError, RuntimeError, ArithmeticError, TypeError):
            unavailable.append(row.name)
            continue
        scale = iscale.get_scaling_factor(row, default=1.0)
        residuals.append((scale * violation, row.name, violation, scale))
    worst = ", ".join(
        f"{name}={scaled:.6g} (violation={raw:.6g}, scale={scale:g})"
        for scaled, name, raw, scale in sorted(residuals, reverse=True)[:3]
    )
    detail = f"DOF={degrees_of_freedom(block)}, worst scaled residuals: {worst}"
    if unavailable:
        detail += f", unavailable: {', '.join(unavailable[:3])}"
    return detail


@contextmanager
def _diagnose(block: Any, name: str, residual: float | None) -> Iterator[None]:
    # Evaluate while the failing system still has the fixity and active rows it solved with.
    try:
        yield
    except Exception as error:
        mismatch = "not evaluated" if residual is None else f"{residual:.6g}"
        raise RuntimeError(
            f"SX initialization failed at {name}: {error}; tear mismatch={mismatch}; {_diagnostics(block)}"
        ) from error


def _solver(model: Any, name: str, options: Mapping[str, Any]) -> Any:
    from ..solver import (
        _derivative_order,
        _guard_coupled_solver,
        get_coupled_cyipopt_solver,
    )

    if name == "cyipopt":
        return get_coupled_cyipopt_solver(model, solver_options=options)
    if name != "ipopt":
        raise ValueError("solver must be ipopt or cyipopt")
    limited = _derivative_order(model) == "first_order"
    mode = "limited-memory" if limited else "exact"
    solver = get_solver("ipopt", solver_options={"hessian_approximation": mode, **options})
    solver = _guard_coupled_solver(solver, limited)
    # The ASL executable accepts acceptable_iter only through its options file.
    solver.options["OF_acceptable_iter"] = solver.options.pop("acceptable_iter")
    return solver


def _solve(solver: Any, block: Any) -> Any:
    if degrees_of_freedom(block) != 0:
        raise RuntimeError("expected a square system")
    result = solver.solve(block)
    if not p.check_optimal_termination(result):
        raise RuntimeError(f"termination={result.solver.termination_condition}")
    return result


def initialize_sx_circuit(
    model: Any,
    sections: Sequence[SXSection],
    *,
    tears: Sequence[Any],
    solver: Literal["ipopt", "cyipopt"] = "cyipopt",
    solver_options: Mapping[str, Any] | None = None,
    damping: float = 0.8,
    tolerance: float = 1e-9,
    max_iterations: int = 50,
) -> SXCircuitResult:
    """Initialize a square, connected steady-state solvent extraction flowsheet.

    Adapt each unit with its own Engine Problem, in open-loop solve order. Supply
    existing active scalar equalities written as inlet_var == upstream_expr
    (same units) in section feeds or, for organic and aqueous recycles, in tears.
    Initialize tear inlets with guesses and leave all connected inlets unfixed.
    Each section must be square with those inputs fixed. The stopping test is
    max(abs(inlet - upstream) * constraint scaling factor), before damping.
    All connection constraints and inlet fixity are restored even on failure.
    """
    if not sections or not tears:
        raise ValueError("Specify SX sections and at least one tear")
    if not 0 < damping <= 1 or not isfinite(tolerance) or tolerance <= 0 or max_iterations < 1:
        raise ValueError("Require 0 < damping <= 1, finite positive tolerance and max_iterations >= 1")
    links = [*tears, *(row for section in sections for row in section.feeds)]
    inlets: list[Any] = []
    for row in links:
        if not row.active or not row.equality or not row.expr.arg(0).is_variable_type():
            raise ValueError(f"{row.name}: expected an active inlet_var == upstream_expr connection")
        inlet = row.expr.arg(0)
        if inlet.fixed or any(inlet is var for var in inlets):
            raise ValueError(f"{inlet.name}: connected inlet must be unfixed and unique")
        inlets.append(inlet)
    engine = _solver(model, solver, solver_options or {})
    residual = None
    with TemporarySubsystemManager(to_fix=inlets, to_deactivate=links):
        for iteration in range(1, max_iterations + 1):
            for section in sections:
                block = section.equilibrium.stages.parent_block()
                with _diagnose(block, block.name, residual):
                    for row in section.feeds:
                        row.expr.arg(0).set_value(p.value(row.expr.arg(1)))
                    section.reanchor()
                    _solve(engine, block)
            changes = [p.value(row.expr.arg(1)) - p.value(row.expr.arg(0)) for row in tears]
            mismatch = [
                abs(change) * iscale.get_scaling_factor(row, default=1.0)
                for row, change in zip(tears, changes, strict=True)
            ]
            residual = max(mismatch) if all(map(isfinite, mismatch)) else float("inf")
            if not isfinite(residual):
                break
            if residual <= tolerance or iteration == max_iterations:
                break
            for row, change in zip(tears, changes, strict=True):
                inlet = row.expr.arg(0)
                inlet.set_value(inlet.value + damping * change)

    assert residual is not None
    with _diagnose(model, "coupled flowsheet", residual):
        if not isfinite(residual):
            raise RuntimeError("nonfinite tear residual")
        if residual > tolerance:
            raise RuntimeError(f"tear iteration limit ({iteration})")
        for section in sections:
            section.reanchor()
        solution = _solve(engine, model)
    return SXCircuitResult(solution, iteration, residual)
