"""Check native feature boundaries independently of the ionic reference serializer."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from epcsaft import Parameters
from epcsaft import equilibrium as eq

from epcsaft_pse import _capabilities as caps


def test_probes_without_packets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def reject_packets(*args: Any, **kwargs: Any) -> None:
        pytest.fail("capability probes must not load packets")

    monkeypatch.setenv("EPCSAFT_PACKETS_DIR", str(tmp_path))
    monkeypatch.delenv("EPCSAFT_SOURCE_DIR", raising=False)
    monkeypatch.setattr(Parameters, "from_packets", reject_packets)
    caps._zero_weight_properties.cache_clear()
    caps._zero_feed_trace.cache_clear()
    caps._bulk_relative_permittivity.cache_clear()
    assert isinstance(caps.supports_zero_weight_properties(), bool)
    assert isinstance(caps.supports_zero_feed_trace(), bool)
    assert isinstance(caps.supports_bulk_relative_permittivity(), bool)


def test_trace_probe_observes_conserved_insertion_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    evaluate = caps.PropertyExternalFunction.evaluate_fgh

    def observe(callback: Any, args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return evaluate(callback, args, **kwargs)

    caps._zero_feed_trace.cache_clear()
    monkeypatch.setattr(caps.PropertyExternalFunction, "evaluate_fgh", observe)
    supported = caps.supports_zero_feed_trace()
    assert caps.supports_zero_feed_trace() is supported
    assert len(calls) == 1
    # Evaluate the same anchor independently, including the coupled solid row.
    state = calls[0][:-2]
    solid = caps.PropertyExternalFunction(
        library=str(caps.asl_library()), function="epcsaft_equilibrium_solid_amount"
    )
    if not supported:
        with pytest.raises(RuntimeError, match="epcsaft_equilibrium:ionic_insertion:"):
            evaluate(solid, [*state, "0"], fgh=2)
        return
    value, gradient, hessian = evaluate(solid, [*state, "0"], fgh=2)
    assert value > 0 and gradient[2] != 0 and hessian[5] != 0


def test_phase_enthalpy_and_candidate_markers_are_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eq, "SolvedStateObservableKind", SimpleNamespace(PhaseEnthalpy=1))
    monkeypatch.setattr(eq, "asl_record", lambda: None)
    assert caps.supports_phase_enthalpy() and not caps.supports_candidate_solids()
    monkeypatch.setattr(eq, "SolvedStateObservableKind", SimpleNamespace())
    monkeypatch.setattr(eq, "asl_record", lambda *, candidate_solids: None)
    assert caps.supports_candidate_solids() and not caps.supports_phase_enthalpy()


@pytest.mark.parametrize("rows", [None, {"density": 0}, {"bulk_relative_permittivity": 0}])
def test_permittivity_marker(monkeypatch: pytest.MonkeyPatch, rows: Any) -> None:
    calls = []

    def configuration(model: Any, **kwargs: Any) -> Any:
        calls.append(model)
        options = {} if rows is None else {"rows": rows}
        return {"phases": {"liquid": {"equation_of_state_options": options}}}

    monkeypatch.setattr(caps, "property_configuration", configuration)
    monkeypatch.setattr(caps, "asl_library", lambda: f"test-{rows}")
    for _ in range(2):
        assert caps.supports_bulk_relative_permittivity() is ("bulk_relative_permittivity" in (rows or {}))
    assert len(calls) == 1


def test_phase_margin_marker(monkeypatch: pytest.MonkeyPatch) -> None:
    marker = object()
    monkeypatch.setattr(caps.eos, "phase_margin_asl_record", marker, raising=False)
    assert caps.phase_margin_serializer() is marker
    monkeypatch.delattr(caps.eos, "phase_margin_asl_record")
    assert caps.phase_margin_serializer() is None


def test_phase_margin_exports() -> None:
    serializer = caps.phase_margin_serializer()
    if serializer is None:
        assert not hasattr(caps.eos, "phase_margin_asl_record")
        return
    assert serializer is vars(caps.eos)["phase_margin_asl_record"]
    model = caps._probe_mixture(caps.NACL)
    record = serializer(model, parent="liquid", trial="vapor", composition={caps.WATER: 1.0})
    args = [298.15, 1e5, 55.5, 1.0, 1.0, *model.active_parameter_values, record, "0"]
    exact = caps.PropertyExternalFunction(library=str(caps.asl_library()), function="epcsaft_phase_margin")
    first = caps.PropertyExternalFunction(
        library=str(caps.asl_library()), function="epcsaft_phase_margin_first_order"
    )
    margin, gradient, hessian = exact.evaluate_fgh(args, fgh=2)
    value, slope, _ = first.evaluate_fgh(args, fgh=1)
    # Water vapor over dilute brine is unfavorable at 1 bar. Both exports must
    # carry pressure sensitivity and agree on the same stationary trial.
    assert margin > 0 and gradient[1] > 0 and hessian[2] < 0
    assert value == pytest.approx(margin)
    assert slope[:5] == pytest.approx(gradient[:5])
