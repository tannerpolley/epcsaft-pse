"""Directional checks of the Engine row and the DSPM-DE expressions that consume it."""

from typing import Any

import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP  # type: ignore[import-untyped]


def check_derivatives(m: Any, expr: Any, temperature: Any, pressure: Any, flows: list[Any], density: bool) -> None:
    # Isolate this expression on a disposable model. Scale tiny Born energies to order one.
    for row in m.component_data_objects(p.Constraint, active=True):
        row.deactivate()
    coords = [temperature, pressure, *flows]
    for var in coords:
        var.unfix()
    m.probe = p.Constraint(expr=expr / p.value(expr) == 1)
    m.obj = p.Objective(expr=0)
    nlp = PyomoNLP(m)
    nlp.set_duals(np.ones(1))
    base = nlp.get_primals().copy()
    assert len(base) == len(coords)
    gradient = nlp.evaluate_jacobian().toarray()[0]
    hessian = nlp.evaluate_hessian_lag().toarray()
    np.testing.assert_array_equal(hessian, hessian.T)
    for var, j in zip(coords, nlp.get_primal_indices(coords), strict=True):
        h = 0.1 if var is temperature else 1e5 if var is pressure else base[j] * 1e-3
        differences = []
        for step in (h, h / 2):
            samples = []
            for sign in (1, -1):
                trial = base.copy()
                trial[j] += sign * step
                nlp.set_primals(trial)
                samples.append(np.r_[nlp.evaluate_constraints(), nlp.evaluate_jacobian().toarray()[0]])
            plus, minus = samples
            differences.append((plus - minus) / (2 * step))
        coarse, fine = differences
        richardson = (4 * fine - coarse) / 3
        error = abs(coarse - fine) + 10 * np.finfo(float).eps * (abs(plus) + abs(minus)) / h
        exact = np.r_[gradient[j], hessian[:, j]]
        if var is pressure and not density:
            np.testing.assert_array_equal(exact, 0)
            np.testing.assert_array_equal(richardson, 0)
        else:
            assert error[0] < 1e-3 * abs(gradient[j]), var.name
        assert np.all(abs(exact - richardson) <= error + 1e-5 * abs(exact)), (var.name, exact, richardson, error)
