"""Configure cyipopt for the derivative callbacks on a coupled Pyomo model."""

import os
from inspect import Parameter, Signature, signature
from typing import Any

from epcsaft.idaes import asl_library
from pyomo.contrib.pynumero.asl import AmplInterface  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.external_grey_box import (  # type: ignore[import-untyped]
    ExternalGreyBoxBlock,
    ExternalGreyBoxModel,
)
from pyomo.solvers.amplfunc_merge import amplfunc_merge  # type: ignore[import-untyped]

from .block import EpcsaftBlockData, check_activity_reference
from .properties import check_enthalpy_consumers, check_saturation_branch


def _supports_hessian(grey: ExternalGreyBoxModel) -> bool:
    # Pyomo 6.10.1 checks for a callback only for terms present in the model.
    return (
        (not grey.n_equality_constraints() or hasattr(grey, "evaluate_hessian_equality_constraints"))
        and (not grey.n_outputs() or hasattr(grey, "evaluate_hessian_outputs"))
        and (not grey.has_objective() or hasattr(grey, "evaluate_hessian_objective"))
    )


def _reaktoro_solver() -> Any:
    from reaktoro_pse.core.util_classes.cyipopt_solver import (  # type: ignore[import-untyped]
        get_cyipopt_watertap_solver,
    )

    return get_cyipopt_watertap_solver


def _configure_coupled_solver(model: Any, factory: Any, options: dict[str, Any]) -> Any:
    limited_memory = options.get("limited_memory")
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
    blocks = [block for block in model.block_data_objects(active=True) if isinstance(block, EpcsaftBlockData)]
    orders = {block.derivatives for block in blocks}
    if len(orders) > 1:
        raise ValueError('Mixed EpcsaftBlock derivatives ("exact" and "first_order") on the same model')
    if orders:
        order = orders.pop()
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
        options["limited_memory"] = required

    solver = factory(**options)
    if limited_memory is not None:
        mode = "limited-memory" if limited_memory else "exact"
        if solver.options.get("hessian_approximation", "exact") != mode:
            raise ValueError(f'limited_memory={limited_memory} requires hessian_approximation="{mode}"')
    for option, zero in (("bound_relax_factor", 0.0), ("acceptable_iter", 0)):
        if solver.options.get(option, 0) != 0:
            raise ValueError(f"{option} must be zero for a coupled solve")
        solver.options[option] = zero
    if not AmplInterface.available():
        raise RuntimeError("Missing libpynumero_ASL. Run idaes get-extensions.")
    # The NL writer replaces PYOMO_AMPLFUNC when writing the model. Preserve
    # caller libraries in AMPLFUNC, which Pyomo merges back at ASL load time.
    os.environ["AMPLFUNC"] = amplfunc_merge(os.environ, str(asl_library()))
    warm_start = any(block.config.warm_start for block in blocks)
    solve = solver.solve

    def checked_solve(blk: Any, *args: Any, **kwargs: Any) -> Any:
        check_activity_reference(blk)
        check_enthalpy_consumers(blk)
        result = solve(blk, *args, **kwargs)
        # Read-only: a saturation branch chosen at initialize() must still hold at the solution.
        check_saturation_branch(blk)
        if warm_start:
            for b in blk.block_data_objects(active=True):
                if isinstance(b, EpcsaftBlockData) and b.config.warm_start:
                    b.last_audit = b.audit()
        return result

    solver.solve = checked_solve
    return solver


class _CoupledCyipoptSolver:
    """Select the Hessian mode from active EpcsaftBlocks, defaulting to exact without one."""

    @property
    def __signature__(self) -> Signature:
        upstream = signature(_reaktoro_solver())
        return upstream.replace(
            parameters=[Parameter("model", Parameter.POSITIONAL_OR_KEYWORD), *upstream.parameters.values()]
        )

    def __call__(self, model: Any, *args: Any, **kwargs: Any) -> Any:
        factory = _reaktoro_solver()
        # Binding without applying defaults distinguishes an explicit False from omission.
        options = signature(factory).bind(*args, **kwargs).arguments
        return _configure_coupled_solver(model, factory, options)


get_coupled_cyipopt_solver = _CoupledCyipoptSolver()
