"""Configure cyipopt for the derivative callbacks on a coupled Pyomo model."""

import os
import sys
from collections.abc import Mapping
from typing import Any

import numpy as np
from epcsaft.idaes import asl_library
from pyomo.common.collections import Bunch  # type: ignore[import-untyped]
from pyomo.common.modeling import unique_component_name  # type: ignore[import-untyped]
from pyomo.common.tee import capture_output  # type: ignore[import-untyped]
from pyomo.common.timing import TicTocTimer  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.algorithms.solvers.cyipopt_solver import (  # type: ignore[import-untyped]
    PyomoCyIpoptSolver,
    _cyipopt_status_enum,
    _ipopt_term_cond,
)
from pyomo.contrib.pynumero.asl import AmplInterface  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces import cyipopt_interface  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.external_grey_box import (  # type: ignore[import-untyped]
    ExternalGreyBoxBlock,
    ExternalGreyBoxModel,
)
from pyomo.contrib.pynumero.interfaces.pyomo_grey_box_nlp import (  # type: ignore[import-untyped]
    PyomoNLPWithGreyBoxBlocks,
)
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP  # type: ignore[import-untyped]
from pyomo.core.base import Block, Constraint, Objective, minimize  # type: ignore[import-untyped]
from pyomo.core.expr.numeric_expr import ExternalFunctionExpression  # type: ignore[import-untyped]
from pyomo.core.expr.visitor import (  # type: ignore[import-untyped]
    identify_components,
    identify_variables,
)
from pyomo.opt import SolverResults, TerminationCondition  # type: ignore[import-untyped]
from pyomo.opt.results.solution import Solution  # type: ignore[import-untyped]
from pyomo.solvers.amplfunc_merge import amplfunc_merge  # type: ignore[import-untyped]

from ._contactor.dynamics import check_dynamic_contactor
from ._contactor.energy import check_reactive_inlets
from ._contactor.solids import check_solid_branches
from .block import EpcsaftBlockData, check_activity_reference
from .properties import check_enthalpy_consumers, check_saturation_branch
from .watertap import _require

_EXACT_EQUILIBRIUM_FUNCTIONS = frozenset({
    "epcsaft_equilibrium_phase_component_amount",
    "epcsaft_equilibrium_solid_amount",
    "epcsaft_equilibrium_system_enthalpy",
    "epcsaft_equilibrium_phase_enthalpy",
    "epcsaft_equilibrium_solid_enthalpy",
    "epcsaft_equilibrium_solid_saturation_index",
})


def _supports_hessian(grey: ExternalGreyBoxModel) -> bool:
    # Pyomo 6.10.1 checks for a callback only for terms present in the model.
    return (
        (not grey.n_equality_constraints() or hasattr(grey, "evaluate_hessian_equality_constraints"))
        and (not grey.n_outputs() or hasattr(grey, "evaluate_hessian_outputs"))
        and (not grey.has_objective() or hasattr(grey, "evaluate_hessian_objective"))
    )


def _check_active_grey_boxes(model: Any) -> list[Any]:
    active_grey_boxes = list(model.component_data_objects(ExternalGreyBoxBlock, active=True))
    if active_grey_boxes:
        active_ids = {id(block) for block in active_grey_boxes}
        for container in model.component_objects(ExternalGreyBoxBlock, descend_into=True):
            for data in container.values():
                if data.active and id(data) not in active_ids:
                    raise ValueError(
                        f"{data.name} is still active under a deactivated parent block; "
                        f"Pyomo includes it in coupled grey-box solves. Deactivate {data.name} directly."
                    )
    return active_grey_boxes


def _has_reaktoro(model: Any, active_grey_boxes: list[Any]) -> bool:
    if any(type(g.get_external_model()).__module__.startswith("reaktoro_pse") for g in active_grey_boxes):
        return True
    rkt_module = sys.modules.get("reaktoro_pse.reaktoro_block")
    if rkt_module is None:
        return False
    block_type = getattr(rkt_module, "ReaktoroBlockData", None)
    return block_type is not None and any(
        isinstance(b, block_type) for b in model.block_data_objects(active=True, descend_into=True)
    )


def _has_exact_equilibrium(model: Any) -> bool:
    roots = [
        *(row.body for row in model.component_data_objects(Constraint, active=True, descend_into=True)),
        *(obj.expr for obj in model.component_data_objects(Objective, active=True, descend_into=True)),
    ]
    for root in roots:
        for call in identify_components(root, {ExternalFunctionExpression}):
            if call._fcn._function in _EXACT_EQUILIBRIUM_FUNCTIONS and any(
                True for _ in identify_variables(call, include_fixed=False)
            ):
                return True
    return False


class _CoupledPyomoCyIpoptSolver(PyomoCyIpoptSolver):  # type: ignore[misc]
    """Pyomo/PyNumero cyipopt solver wiring EquilibriumPyomoNLP for exact equilibrium NL models."""

    def __init__(self, **kwds: Any) -> None:
        super().__init__(**kwds)
        self.options = Bunch()
        for key, val in self.config.options.items():
            self.options[key] = val

    def solve(self, model: Any, **kwds: Any) -> Any:
        call_options = kwds.pop("options", None)
        config = self.config(kwds, preserve_implicit=True)
        merged_options: dict[str, Any] = dict(self.options)
        if call_options is not None:
            merged_options.update(call_options)
        for key, val in merged_options.items():
            config.options[key] = val

        if not isinstance(model, Block):
            raise TypeError("PyomoCyIpoptSolver.solve(model): model must be a Pyomo Block")

        os.environ["AMPLFUNC"] = amplfunc_merge(os.environ, str(asl_library()))
        grey_box_blocks = _check_active_grey_boxes(model)
        objectives = list(model.component_data_objects(Objective, active=True))
        grey_objectives = sum(1 for gbb in grey_box_blocks if gbb.get_external_model().has_objective())
        hessian_approx = merged_options.get("hessian_approximation", "exact")

        existing_objectives = {id(obj) for obj in model.component_objects(Objective, descend_into=False)}
        temp_objective: Any = None
        if len(objectives) + grey_objectives == 0:
            temp_objective = Objective(expr=0.0)
            model.add_component(unique_component_name(model, "_obj"), temp_objective)
        try:
            if grey_box_blocks:
                nlp: Any = PyomoNLPWithGreyBoxBlocks(model)
            elif hessian_approx == "exact" and _has_exact_equilibrium(model):
                from epcsaft.pynumero import EquilibriumPyomoNLP

                nlp = EquilibriumPyomoNLP(model)
            else:
                nlp = PyomoNLP(model)

            problem = cyipopt_interface.CyIpoptNLP(
                nlp,
                intermediate_callback=config.intermediate_callback,
                halt_on_evaluation_error=config.halt_on_evaluation_error,
            )
            try:
                ng = len(problem.g_lb())
                nx = len(problem.x_lb())
                obj_scaling, x_scaling, g_scaling = problem.scaling_factors()
                if obj_scaling is None and grey_box_blocks:
                    obj_scaling = nlp._pyomo_nlp.get_obj_scaling()
                if any(scale is not None for scale in (obj_scaling, x_scaling, g_scaling)):
                    problem.set_problem_scaling(
                        1.0 if obj_scaling is None else float(obj_scaling),
                        np.ones(nx, dtype=float) if x_scaling is None else x_scaling,
                        np.ones(ng, dtype=float) if g_scaling is None else g_scaling,
                    )
                    if "nlp_scaling_method" not in merged_options:
                        config.options["nlp_scaling_method"] = "user-scaling"

                if grey_box_blocks and not nlp.has_hessian_support():
                    config.options["hessian_approximation"] = "limited-memory"

                add_option = getattr(problem, "add_option", None) or problem.addOption
                for key, val in config.options.items():
                    add_option(key, val)

                timer = TicTocTimer()
                with capture_output(sys.stdout if config.tee else None, capture_fd=True):
                    x, info = problem.solve(problem.x_init())
                wall_time = timer.toc(None)
            finally:
                problem.close()

            results = SolverResults()
            if config.load_solutions:
                nlp.set_primals(x)
                nlp.set_duals(info["mult_g"])
                nlp.load_state_into_pyomo(bound_multipliers=(info["mult_x_L"], info["mult_x_U"]))
            else:
                soln = Solution()
                sm = nlp.symbol_map
                soln.variable.update(
                    (sm.getSymbol(var), {"Value": val, "ipopt_zL_out": zl, "ipopt_zU_out": zu})
                    for var, val, zl, zu in zip(
                        nlp.get_pyomo_variables(), x, info["mult_x_L"], info["mult_x_U"], strict=True
                    )
                )
                soln.constraint.update(
                    (sm.getSymbol(con), {"Dual": dual})
                    for con, dual in zip(nlp.get_pyomo_constraints(), info["mult_g"], strict=True)
                )
                model.solutions.add_symbol_map(sm)
                results._smap_id = id(sm)
                results.solution.insert(soln)
        finally:
            if temp_objective is not None:
                model.del_component(temp_objective)
            for candidate in list(model.component_objects(Objective, descend_into=False)):
                if id(candidate) not in existing_objectives:
                    model.del_component(candidate)

        results.problem.name = model.name
        sense = objectives[0].sense if objectives else minimize
        results.problem.sense = sense
        if sense == minimize:
            results.problem.upper_bound = info["obj_val"]
        else:
            results.problem.lower_bound = info["obj_val"]
        results.problem.number_of_objectives = len(objectives) + grey_objectives
        results.problem.number_of_constraints = ng
        results.problem.number_of_variables = nx
        results.problem.number_of_binary_variables = 0
        results.problem.number_of_integer_variables = 0
        results.problem.number_of_continuous_variables = nx

        results.solver.name = "cyipopt"
        results.solver.return_code = info["status"]
        results.solver.message = info["status_msg"]
        results.solver.wallclock_time = wall_time
        status_enum = _cyipopt_status_enum[info["status_msg"]]
        results.solver.termination_condition = _ipopt_term_cond[status_enum]
        results.solver.status = TerminationCondition.to_solver_status(results.solver.termination_condition)

        if config.return_nlp:
            return results, nlp
        return results


def _derivative_order(model: Any) -> str | None:
    blocks = [block for block in model.block_data_objects(active=True) if isinstance(block, EpcsaftBlockData)]
    orders = {block.derivatives for block in blocks}
    if len(orders) > 1:
        raise ValueError('Mixed EpcsaftBlock derivatives ("exact" and "first_order") on the same model')
    return orders.pop() if orders else None


def get_coupled_cyipopt_solver(
    model: Any,
    max_iter: int = 500,
    linear_solver: str = "mumps",
    limited_memory: bool | None = None,
    solver_options: Mapping[str, Any] | None = None,
    scalar_type: str = "scalar1",
    dual_inf_tol: float = 0.1,
    constr_viol_tol: float = 1e-8,
    tol: float = 1e-8,
    pivtol: float | None = None,
    pivtolmax: float | None = None,
    *,
    reaktoro: bool | None = None,
) -> Any:
    """Configure cyipopt for active EpcsaftBlocks and optional grey-box or Reaktoro blocks."""
    active_grey_boxes = _check_active_grey_boxes(model)
    order = _derivative_order(model)
    if order is not None:
        if order == "exact":
            for block in active_grey_boxes:
                if not _supports_hessian(block.get_external_model()):
                    raise ValueError(
                        f'{block.name} lacks a Hessian. Rebuild the EpcsaftBlocks with derivatives="first_order".'
                    )
        required = order == "first_order"
        if limited_memory is not None and limited_memory != required:
            raise ValueError(f'derivatives="{order}" requires limited_memory={required}')
        limited_memory = required

    use_reaktoro = _has_reaktoro(model, active_grey_boxes) if reaktoro is None else reaktoro
    if use_reaktoro:
        _require("reaktoro_pse", "reaktoro")
        factory = _require("reaktoro_pse.core.util_classes.cyipopt_solver", "reaktoro").get_cyipopt_watertap_solver
        solver = factory(
            max_iter=max_iter,
            linear_solver=linear_solver,
            limited_memory=bool(limited_memory),
            solver_options=dict(solver_options) if solver_options is not None else None,
            scalar_type=scalar_type,
            dual_inf_tol=dual_inf_tol,
            constr_viol_tol=constr_viol_tol,
            tol=tol,
            pivtol=pivtol,
            pivtolmax=pivtolmax,
        )
    else:
        solver = _CoupledPyomoCyIpoptSolver()
        solver.options["max_iter"] = max_iter
        solver.options["print_user_options"] = "yes"
        solver.options["diverging_iterates_tol"] = 1e30
        solver.options["linear_solver"] = linear_solver
        if pivtol is not None:
            solver.options[f"{linear_solver}_pivtol"] = float(pivtol)
        if pivtolmax is not None:
            solver.options[f"{linear_solver}_pivtolmax"] = float(pivtolmax)
        if limited_memory:
            solver.options["hessian_approximation"] = "limited-memory"
            solver.options["limited_memory_initialization"] = scalar_type
        solver.options["dual_inf_tol"] = dual_inf_tol
        solver.options["constr_viol_tol"] = constr_viol_tol
        solver.options["tol"] = tol
        solver.options["acceptable_dual_inf_tol"] = dual_inf_tol / 10
        solver.options["acceptable_tol"] = tol / 10
        solver.options["acceptable_constr_viol_tol"] = constr_viol_tol / 10
        if solver_options is not None:
            for opt, val in solver_options.items():
                solver.options[opt] = val

    solver = _guard_coupled_solver(solver, limited_memory)
    if not AmplInterface.available():
        raise RuntimeError("Missing libpynumero_ASL. Run idaes get-extensions.")
    # The NL writer replaces PYOMO_AMPLFUNC when writing the model. Preserve
    # caller libraries in AMPLFUNC, which Pyomo merges back at ASL load time.
    os.environ["AMPLFUNC"] = amplfunc_merge(os.environ, str(asl_library()))
    return solver


def _guard_coupled_solver(solver: Any, limited_memory: bool | None) -> Any:
    """Apply the same derivative, bound, branch and audit guards to both IPOPT interfaces."""
    if limited_memory is not None:
        mode = "limited-memory" if limited_memory else "exact"
        if solver.options.get("hessian_approximation", "exact") != mode:
            raise ValueError(f'limited_memory={limited_memory} requires hessian_approximation="{mode}"')
    for option, zero in (("bound_relax_factor", 0.0), ("acceptable_iter", 0)):
        if solver.options.get(option, 0) != 0:
            raise ValueError(f"{option} must be zero for a coupled solve")
        solver.options[option] = zero
    solve = solver.solve

    def checked_solve(blk: Any, *args: Any, **kwargs: Any) -> Any:
        check_dynamic_contactor(blk)
        check_activity_reference(blk)
        check_enthalpy_consumers(blk)
        check_reactive_inlets(blk)
        result = solve(blk, *args, **kwargs)
        # Read-only: a saturation branch chosen at initialize() must still hold at the solution.
        results = result[0] if isinstance(result, tuple) else result
        if results.solver.termination_condition != TerminationCondition.optimal:
            return result
        # With load_solutions=False the ports still hold the starting guess.
        primals = []
        if len(results.solution):
            symbols = blk.solutions.symbol_map[results._smap_id]
            primals = [(symbols.getObject(k), v["Value"]) for k, v in results.solution[0].variable.items()]
        saved = [(var, var.value, var.stale) for var, _ in primals]
        try:
            for var, val in primals:
                # Updating a current variable can mark every other Pyomo variable stale.
                var.stale = True
                var.set_value(val, skip_validation=True)
            check_saturation_branch(blk)
            check_solid_branches(blk)
            for b in blk.block_data_objects(active=True):
                if isinstance(b, EpcsaftBlockData) and b.config.warm_start:
                    b.last_audit = b.audit()
        finally:
            for var, initial, stale in saved:
                var.stale = True
                var.set_value(initial, skip_validation=True)
                var.stale = stale
        return result

    solver.solve = checked_solve
    return solver
