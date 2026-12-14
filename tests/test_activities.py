"""Design v3 S3: aqueous activity outputs on EpcsaftBlock against the pinned Engine (Held 2014)."""

import math
from functools import cache
from itertools import pairwise
from typing import Any

import epcsaft as engine
import numpy as np
import pyomo.environ as p  # type: ignore[import-untyped]
import pytest
from engine_inputs import packet_root
from epcsaft import eos
from idaes.core.util import scaling as iscale  # type: ignore[import-untyped]
from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP  # type: ignore[import-untyped]

from epcsaft_pse import (
    ActivityReferenceError,
    EpcsaftBlock,
    check_activity_reference,
    get_coupled_cyipopt_solver,
    refresh_activity_references,
)
from epcsaft_pse import _capabilities as caps

K, MG = "potassium-cation", "magnesium-cation"
W, LI, NA, CL = "water", "lithium-cation", "sodium-cation", "chloride-anion"
BRINE = (W, LI, NA, CL)
NACL = (W, NA, CL)
P0 = 1e5  # Pa
u = p.units
MIXED_OUTPUTS = (
    *((name, ion) for name in ("ln_activity_coefficient", "ln_activity", "activity") for ion in BRINE[1:]),
    ("ln_mean_activity_coefficient", (LI, CL)),
    ("ln_mean_activity_coefficient", (NA, CL)),
    ("ln_activity_ratio", (LI, NA)),
)
MEAN_NACL = ("ln_mean_activity_coefficient", (NA, CL))


@cache
def held(ids: tuple[str, ...]) -> engine.Mixture:
    return engine.Mixture(engine.Parameters.from_packets(packet_root(), [("held-2014-strategy2/1", ids)]))


def molar_mass_water() -> float:
    return held(NACL).parameters.molar_masses[0]


def brine(
    molality: dict[str, float], outputs: Any = MIXED_OUTPUTS, T: float = 298.15, P: float = P0, **options: Any
) -> Any:
    """One kg of water with the given cation molalities; chloride is the eliminated counter-ion."""
    ids = (W, *molality, CL)
    m = p.ConcreteModel()
    m.T = p.Var(initialize=T, units=u.K)
    m.T.fix()
    m.P = p.Var(initialize=P, units=u.Pa)
    m.n = p.Var(ids, initialize={W: 1 / molar_mass_water(), **molality, CL: sum(molality.values())}, units=u.mol)
    m.b = EpcsaftBlock(
        model=held(ids),
        state={"temperature": m.T, "pressure": m.P},
        composition=m.n,
        counter_ion=CL,
        outputs=dict.fromkeys(outputs),
        **options,
    )
    m.b.initialize()
    return m


def out(m: Any, key: Any) -> float:
    return p.value(m.b.outputs[key])


def engine_mean(T: float, molality: float) -> float:
    reference = held(NACL).reference(T, P0, solvent_fractions=[1, 0, 0], ions=(NA, CL), stoichiometry=(1, 1))
    return reference.activity(molality=molality).mean_ionic_log_molality_scale


def raw_ln_fugacity(m: Any) -> dict[str, float]:
    """ln x_i + ln φ_i + ln P from the Engine's own pressure state at the block's current state."""
    ids = m.b.config.model.component_ids
    x = np.array([p.value(m.n[j]) for j in ids])
    x /= x.sum()
    P = p.value(m.P)
    state = m.b.config.model.pressure_actions(
        p.value(m.T),
        P,
        x=list(x),
        phase="liquid",
        directions=[engine.PressureActionDirection(composition=[0.0] * len(ids))],
        observables=[engine.PropertyObservable.LogFugacityCoefficient],
    )
    return {j: math.log(xj) + row.value + math.log(P) for j, xj, row in zip(ids, x, state.results, strict=True)}


@pytest.mark.parametrize("molality", [0.1, 1, 2, 4])
def test_mean_ionic_coefficient_matches_engine(molality: float) -> None:
    m = brine({NA: molality}, (MEAN_NACL,))
    assert out(m, MEAN_NACL) == pytest.approx(engine_mean(298.15, molality), abs=1e-12, rel=0)


def test_dilute_limit_is_debye_huckel() -> None:
    molalities = [1e-8, 1e-7, 1e-6, 1e-4, 1e-2]
    got = []
    for molality in molalities:
        m = brine({NA: molality}, (MEAN_NACL,))
        got.append(out(m, MEAN_NACL))
        assert got[-1] == pytest.approx(engine_mean(298.15, molality), abs=1e-12, rel=0)
    assert all(abs(a) < abs(b) for a, b in pairwise(got))
    slopes = [g / math.sqrt(mb) for g, mb in zip(got[:3], molalities[:3], strict=True)]
    assert (max(slopes) - min(slopes)) / abs(np.mean(slopes)) < 0.02


@pytest.mark.parametrize(
    "first, second",
    [
        (({LI: 1.0, NA: 1.0}, 1e5), ({LI: 1.0, NA: 1.0}, 3e6)),
        (({LI: 0.2, NA: 0.6}, 1e5), ({LI: 1.5, NA: 3.0}, 3e6)),
    ],
)
def test_two_pressure_fugacity_ratio(first: Any, second: Any) -> None:
    readings = []
    for molality, P in (first, second):
        m = brine(molality, P=P)
        readings.append(({ion: out(m, ("ln_activity", ion)) for ion in BRINE[1:]}, raw_ln_fugacity(m)))
    (a1, raw1), (a2, raw2) = readings
    for ion in BRINE[1:]:
        # Without ln(P/P°) the difference misses by ln 30 ≈ 3.4.
        assert a2[ion] - a1[ion] == pytest.approx(raw2[ion] - raw1[ion], abs=1e-10, rel=0)


@pytest.mark.parametrize("P", [1e5, 3e6])
def test_same_charge_ratio_is_convention_invariant(P: float) -> None:
    molality = {LI: 0.7, NA: 1.8}
    m = brine(molality, P=P)
    chloride = sum(molality.values())
    # The ratio pairs two neutral LiCl and NaCl combinations, each from the block's own γ±.
    expected = 2 * sum(
        sign * (out(m, ("ln_mean_activity_coefficient", (c, CL))) + 0.5 * math.log(molality[c] * chloride))
        for sign, c in ((1, LI), (-1, NA))
    )
    assert out(m, ("ln_activity_ratio", (LI, NA))) == pytest.approx(expected, abs=1e-10, rel=0)
    if P == P0:
        # At P° each mixed-salt γ± is also the Engine's own full-vector oracle.
        solutes = [0.0, molality[LI], molality[NA], chloride]
        reference = held(BRINE).reference(
            298.15, P0, solvent_fractions=[1, 0, 0, 0], ions=(LI, CL), stoichiometry=(1, 1)
        )
        native = reference.activity(molality=molality[LI], solute_molalities=solutes)
        assert out(m, ("ln_mean_activity_coefficient", (LI, CL))) == pytest.approx(
            native.mean_ionic_log_molality_scale, abs=1e-12, rel=0
        )


def directional_errors(m: Any, steps: tuple[float, ...]) -> dict[tuple[str, str, str], list[tuple[float, float]]]:
    """Return (error, excess over tolerance) per (order, row, direction) at each step."""
    for v in m.b.outputs.values():
        v.set_value(0)
    m.obj = p.Objective(expr=m.P / P0)  # linear, so it adds no Hessian
    nlp = PyomoNLP(m)
    base = nlp.get_primals().copy()
    state = {"P": m.P, W: m.n[W], LI: m.n[LI], NA: m.n[NA]}
    if not m.T.fixed:
        state["T"] = m.T
    col = {k: nlp.get_primal_indices([v])[0] for k, v in state.items()}
    scale = np.ones(len(base))
    for k, v in state.items():
        scale[col[k]] = P0 if k == "P" else p.value(v)
    unit = {k: np.eye(len(base))[c] * scale[c] for k, c in col.items()}
    directions = {
        "P": unit["P"],
        "LiCl pair": unit[LI],  # Cl⁻ follows through the eliminated counter-ion
        "Li→Na swap": unit[LI] - unit[LI][col[LI]] * np.eye(len(base))[col[NA]],
        "water": unit[W],
    }
    if "T" in unit:
        directions["T"] = unit["T"]
    keep = list(col.values())
    rows = nlp.get_constraint_indices([m.b.output_constraints[k] for k in MIXED_OUTPUTS])
    jac = nlp.evaluate_jacobian().toarray()
    hessians = []
    for r in rows:
        duals = np.zeros(nlp.n_constraints())
        duals[r] = 1.0
        nlp.set_duals(duals)
        nlp.set_obj_factor(0.0)
        hessians.append(nlp.evaluate_hessian_lag().toarray())
    errors: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    for name, d in directions.items():
        readings = []
        for h in steps:
            pair = []
            for sign in (1, -1):
                nlp.set_primals(base + sign * h * d)
                pair.append((nlp.evaluate_constraints(), nlp.evaluate_jacobian().toarray()))
            readings.append((h, pair))
        nlp.set_primals(base)
        for key, r, hess in zip(MIXED_OUTPUTS, rows, hessians, strict=True):
            label = f"{key[0]}{key[1]}"
            first = jac[r] @ d
            second = (scale * (hess @ d))[keep]
            for h, ((cp, jp), (cm, jm)) in readings:
                fd1 = (cp[r] - cm[r]) / (2 * h)
                fd2 = (scale * (jp[r] - jm[r]) / (2 * h))[keep]
                err1 = abs(fd1 - first)
                err2 = np.abs(fd2 - second)
                errors.setdefault(("first", label, name), []).append(
                    (err1, err1 - (1e-6 * abs(first) + 1e-9))
                )
                errors.setdefault(("second", label, name), []).append(
                    (float(err2.max()), float((err2 - (1e-5 * np.abs(second) + 1e-8)).max()))
                )
    return errors


STEPS = (1e-3, 1e-4, 1e-5, 1e-6)


@pytest.mark.parametrize("molality", [0.1, 4])
def test_exact_first_and_second_derivatives(molality: float) -> None:
    m = brine({LI: molality / 2, NA: molality / 2})
    if getattr(eos, "ionic_reference_asl_record", None) is not None:
        m.T.unfix()
    for case, readings in directional_errors(m, STEPS).items():
        assert min(excess for _, excess in readings) <= 0, (case, readings)
        (e3, x3), (e4, x4) = readings[:2]
        if not (x3 <= 0 and x4 <= 0):
            assert e3 >= 50 * e4, (case, readings)


def reference_bits(m: Any) -> list[str]:
    params = [m.b.activity_temperature, *m.b.ln_activity_reference.values()]
    return [float(p.value(v)).hex() for v in params]


def square_solve(m: Any) -> Any:
    """Solve for the sodium molality that reproduces the current fixed ln γ±."""
    m.b.outputs[MEAN_NACL].fix()
    m.n[W].fix()
    m.P.fix()
    return get_coupled_cyipopt_solver(m).solve(m)


def test_reference_guard_is_read_only_until_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(eos, "ionic_reference_asl_record", raising=False)
    m = brine({NA: 1.0}, (MEAN_NACL,))
    frozen = reference_bits(m)
    calls = {
        "check_activity_reference": lambda: check_activity_reference(m),
        "initialize": m.b.initialize,
        "update_scaling": m.b.update_scaling,
        "package solve": lambda: square_solve(m),
    }
    for change in (m.T.unfix, lambda: m.T.fix(310.0)):
        change()
        for name, call in calls.items():
            with pytest.raises(ActivityReferenceError, match=r"G1.*refresh_activity_reference"):
                call()
            assert reference_bits(m) == frozen, name
    with pytest.raises(ActivityReferenceError, match="fixed temperature"):
        m.T.unfix()
        m.b.refresh_activity_reference()
    m.T.fix(310.0)
    refresh_activity_references(m)
    assert p.value(m.b.activity_temperature) == 310.0
    assert reference_bits(m) != frozen

    # The guards and initialization pass without writing any reference Param.
    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("read-only path wrote a Param")

    for param in (m.b.activity_temperature, m.b.ln_activity_reference[NA]):
        monkeypatch.setattr(type(param), "set_value", refuse)
    check_activity_reference(m)
    m.b.initialize()
    m.b.update_scaling()
    monkeypatch.undo()
    assert out(m, MEAN_NACL) == pytest.approx(engine_mean(310.0, 1.0), abs=1e-12, rel=0)
    result = square_solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal
    assert p.value(m.n[NA]) == pytest.approx(1.0, rel=1e-8)


def test_unfixed_temperature_refused_at_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(eos, "ionic_reference_asl_record", raising=False)
    m = p.ConcreteModel()
    m.T = p.Var(initialize=298.15, units=u.K)
    with pytest.raises(ActivityReferenceError, match="G1"):
        m.b = EpcsaftBlock(
            model=held(NACL),
            state={"temperature": m.T, "pressure": P0},
            composition={W: 1 / molar_mass_water(), NA: 1.0, CL: 1.0},
            basis="mol",
            counter_ion=CL,
            outputs={MEAN_NACL: None},
        )


def test_scaling_and_index_refusals() -> None:
    m = brine({NA: 2.0}, (MEAN_NACL, ("activity", NA), ("ln_activity", NA)))
    for key, var in m.b.outputs.items():
        factor = 1 / abs(p.value(var)) if key[0] == "activity" else 1.0
        assert iscale.get_scaling_factor(var) == pytest.approx(factor, rel=1e-12)
    for key in (("activity", W), ("ln_mean_activity_coefficient", (CL, NA)), ("ln_activity_ratio", NA)):
        with pytest.raises(ValueError, match="index"):
            brine({NA: 1.0}, (key,))


def test_first_order_mode_uses_limited_memory() -> None:
    target = brine({NA: 2.0}, (MEAN_NACL,))
    m = brine({NA: 1.5}, (MEAN_NACL,), derivatives="first_order")
    m.obj = p.Objective(expr=m.b.outputs[MEAN_NACL])
    nlp = PyomoNLP(m)
    nlp.set_duals(np.ones(nlp.n_constraints()))
    # The first-order callback has no Hessian; ASL reports it as NaN.
    assert np.isnan(nlp.evaluate_hessian_lag().toarray()).any()
    m.del_component(m.obj)
    m.b.outputs[MEAN_NACL].set_value(out(target, MEAN_NACL))
    m.n[NA].set_value(1.5)
    solver = get_coupled_cyipopt_solver(m)
    assert solver.options["hessian_approximation"] == "limited-memory"
    result = square_solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal
    assert p.value(m.n[NA]) == pytest.approx(2.0, rel=1e-8)


def test_serializer_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> None:
        raise ValueError("invalid ionic model")

    monkeypatch.setattr(eos, "ionic_reference_asl_record", broken, raising=False)
    with pytest.raises(ValueError, match="invalid ionic model"):
        brine({NA: 1.0}, (MEAN_NACL,))


def test_molality_mixed_multivalent_reference() -> None:
    model = held((W, NA, MG, CL))
    key = ("ln_mean_activity_coefficient", ("Mg", "Cl"))
    m = p.ConcreteModel()
    m.T = p.Var(initialize=298.15, units=u.K)
    m.P = p.Var(initialize=P0, units=u.Pa)
    options = {
        "model": model, "state": {"temperature": m.T, "pressure": m.P},
        "species": {"Na": NA, "Mg": MG, "Cl": CL, "w": W},
        "composition": {"Na": 0.4, "Mg": 0.3, "Cl": 1.0}, "basis": "molality", "counter_ion": "Cl",
        "outputs": {key: None, ("ln_activity", "Mg"): None},
    }
    live = getattr(eos, "ionic_reference_asl_record", None) is not None
    if not live:
        with pytest.raises(ActivityReferenceError, match="fixed temperature"):
            m.b = EpcsaftBlock(**options)
        m.del_component("b")
        m.T.fix()
    m.b = EpcsaftBlock(**options)
    x = np.array([1 / molar_mass_water(), 0.4, 0.3, 1.0])
    x /= x.sum()
    for t, pressure in ((298.15, P0), (312.0, 3e6)):
        m.T.set_value(t)
        m.P.set_value(pressure)
        if not live and t != 298.15:
            with pytest.raises(ActivityReferenceError, match="refresh_activity_reference"):
                check_activity_reference(m)
        refresh_activity_references(m)
        check_activity_reference(m)
        m.b.initialize()
        assert p.value(m.b.activity_temperature) == t
        reference = model.reference(t, P0, solvent_fractions=[1, 0, 0, 0], ions=(MG, CL), stoichiometry=(1, 2))
        phi = model.state(t, P=pressure, x=list(x), phase="liquid").log_fugacity_coefficient
        assert phi is not None and reference.log_fugacity is not None
        mg, cl = np.array(phi[2:]) - np.array(reference.log_fugacity) + math.log(x[0] * pressure / P0)
        assert out(m, key) == pytest.approx((mg + 2 * cl) / 3, abs=1e-10, rel=0)
        assert out(m, ("ln_activity", "Mg")) == pytest.approx(mg + math.log(0.3), abs=1e-10, rel=0)


def test_temperature_optimization() -> None:
    m = brine({NA: 1.0}, (MEAN_NACL,), T=298.15)
    m.T.unfix()
    if getattr(eos, "ionic_reference_asl_record", None) is None:
        with pytest.raises(ActivityReferenceError, match="fixed temperature"):
            m.b.initialize()
        return
    m.T.setlb(295)
    m.T.setub(315)
    m.P.fix()
    m.n.fix()
    target = engine_mean(305.0, 1.0)
    m.obj = p.Objective(expr=(100 * (m.b.outputs[MEAN_NACL] - target)) ** 2)
    nlp = PyomoNLP(m)
    slope = nlp.evaluate_jacobian().toarray()[0, nlp.get_primal_indices([m.T])[0]]
    assert math.isfinite(slope) and slope != 0
    result = get_coupled_cyipopt_solver(m).solve(m)
    assert result.solver.termination_condition == p.TerminationCondition.optimal
    assert p.value(m.T) == pytest.approx(305.0, abs=1e-5, rel=0)


def test_reference_pressure_and_temperature_actions() -> None:
    m = brine({NA: 1.0}, (MEAN_NACL,))
    serialize = getattr(eos, "ionic_reference_asl_record", None)
    if serialize is None:
        assert m.b.ln_activity_reference.mutable and m.b.activity_temperature.mutable
        assert not hasattr(m.b, "ionic_reference")
        return
    model = held(NACL)
    kwargs: Any = {"solvent_fractions": [1, 0, 0], "ions": (NA, CL), "stoichiometry": (1, 1)}
    record = serialize(model, **kwargs)
    f, g, h = m.b.ionic_reference.evaluate_fgh([298.15, P0, record, "0"], fgh=2)

    def closed(dt: float, dp: float) -> float:
        ref = model.reference(298.15 + dt, P0 + dp, **kwargs)
        assert ref.log_fugacity is not None
        return ref.log_fugacity[0]

    center = closed(0, 0)
    assert f == pytest.approx(center, rel=1e-10)
    differences = []
    for dt, dp in ((2.0, 8000.0), (1.0, 4000.0), (0.5, 2000.0)):
        th, tl = closed(dt, 0), closed(-dt, 0)
        ph, pl = closed(0, dp), closed(0, -dp)
        mixed = sum(i * j * closed(i * dt, j * dp) for i in (-1, 1) for j in (-1, 1))
        differences.append(np.array([
            (th - tl) / (2 * dt), (ph - pl) / (2 * dp), (th - 2 * center + tl) / dt**2,
            mixed / (4 * dt * dp), (ph - 2 * center + pl) / dp**2,
        ]))
    coarse, medium, fine = differences
    assert np.all(abs(fine - medium) < abs(medium - coarse))
    assert np.all(abs(fine - [*g[:2], *h[:3]]) <= abs(fine - medium) / 2)


def test_zero_potassium_insertion() -> None:
    ids = (W, NA, K, MG, CL)
    weights = [1.0, 0.1, 0.0, 0.1, 0.3]
    m = p.ConcreteModel()
    m.n = p.Var(ids, initialize=dict(zip(ids, weights, strict=True)), bounds=(0, None), units=u.mol)
    key = ("ln_activity_coefficient", K)
    m.b = EpcsaftBlock(
        model=held(ids), state={"temperature": 298.15, "pressure": P0}, composition=m.n,
        counter_ion=CL, ion_floor=None, outputs={key: None, ("activity", K): None},
    )
    assert not m.n[K].fixed and m.n[K].lb == m.n[K].value == 0
    args = [298.15, P0, *weights, m.b._record, "4", "0"]
    if not caps.supports_zero_weight_properties():
        with pytest.raises(RuntimeError, match="epcsaft_property:(invalid_input|support_insertion)"):
            m.b.pressure_property.evaluate_fgh(args, fgh=2)
        return
    m.b.initialize()
    state = held(ids).state(298.15, P=P0, x=list(np.array(weights) / sum(weights)), phase="liquid")
    phi = state.log_fugacity_coefficient
    assert phi is not None and phi[2] is not None
    expected = phi[2] - p.value(m.b.ln_activity_reference[K]) - math.log(sum(weights))
    assert out(m, key) == pytest.approx(expected, rel=1e-10)
    m.obj = p.Objective(expr=m.b.outputs[key])
    nlp = PyomoNLP(m)
    assert out(m, ("activity", K)) == 0.0
    gamma, activity = nlp.get_constraint_indices(
        [m.b.output_constraints[key], m.b.output_constraints["activity", K]]
    )
    duals = np.zeros(2)
    duals[gamma] = 1.0
    nlp.set_duals(duals)
    base = nlp.get_primals().copy()
    k = nlp.get_primal_indices([m.n[K]])[0]
    # The row is a_K - m_K exp(ln gamma_K), and n_W = 1 mol.
    da_dm = -nlp.evaluate_jacobian().toarray()[activity, k] * molar_mass_water()
    assert da_dm == pytest.approx(math.exp(expected), rel=1e-10)
    # Cl follows K through charge elimination. Compare the entire Hessian column.
    exact = np.r_[nlp.evaluate_jacobian().toarray()[gamma, k], nlp.evaluate_hessian_lag().toarray()[:, k]]
    step = 2e-6
    readings = []
    for i in range(3):
        point = base.copy()
        point[k] += i * step
        nlp.set_primals(point)
        readings.append(np.r_[nlp.evaluate_constraints()[gamma], nlp.evaluate_jacobian().toarray()[gamma]])
    stencil = np.array([-3, 4, -1]) / (2 * step)
    fd = stencil @ readings
    rounding = 10 * np.finfo(float).eps * (abs(stencil) @ np.abs(readings))
    bound = np.r_[1e-6, np.full(len(base), 1e-5)] * abs(exact) + rounding
    assert np.isfinite(exact).all() and np.all(abs(fd - exact) <= bound)
    # Finite ln gamma does not make ln(m_K) finite.
    with pytest.raises(ValueError, match="math domain error"):
        p.value(m.b._ln_activity(K))


def test_singular_zero_strength_ion_derivative_refused() -> None:
    m = p.ConcreteModel()
    m.salt = p.Var(initialize=0, bounds=(0, None), units=u.mol)
    m.b = EpcsaftBlock(
        model=held(NACL), state={"temperature": 298.15, "pressure": P0},
        composition={W: 1 * u.mol, NA: m.salt, CL: m.salt}, counter_ion=CL,
        ion_floor=None, outputs={("ln_fugacity_coefficient", NA): None},
    )
    assert m.salt.lb == m.salt.value == 0
    with pytest.raises(ValueError, match="no activity outputs"):
        m.b.refresh_activity_reference()
    with pytest.raises(RuntimeError, match="epcsaft_property:support_insertion"):
        m.b.pressure_property.evaluate_fgh([298.15, P0, 1.0, 0.0, 0.0, m.b._record, "3", "0"], fgh=2)
