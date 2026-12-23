"""Qualification of liquid feeds and finite liquid-split evidence at stage outlets."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import isfinite
from typing import Any

from epcsaft import Mixture
from epcsaft import equilibrium as eq
from epcsaft._core import PhaseKind
from epcsaft.parameters import document_mapping
from pyomo.environ import value  # type: ignore[import-untyped]

from ..properties import check_salt_domain as _legacy_salt_domain
from .flows import to_molar_flow


@dataclass(frozen=True)
class SaltDomain:
    """Packet bounds in mol/kg solvent and mol solute/mol carrier, keyed by Engine IDs."""

    ion_molalities: Mapping[str, tuple[float, float]]
    ionic_strength: tuple[float, float]
    organic_loading: tuple[float, float]
    solute: str
    carrier: str
    solvent: str = "water"


def check_salt_domain(
    salt: Any, basis: str = "carbonation liquor", *, domain: SaltDomain | None = None,
    charges: Mapping[str, float] | None = None, organic_loading: float | None = None,
) -> float:
    """Check scalar NaCl or a packet's ion molalities and loading. Return molality or ionic strength."""
    if domain is None:
        if charges is not None or organic_loading is not None:
            raise ValueError("Packet coordinates require a salt domain")
        return _legacy_salt_domain(salt, basis)
    if not isinstance(salt, Mapping) or not charges or organic_loading is None:
        raise ValueError(f"{basis}: require ion molalities, charges and organic loading")
    if salt.keys() != domain.ion_molalities.keys() or salt.keys() != charges.keys():
        raise ValueError(f"{basis}: ion molalities, charges and packet bounds must cover the same ions")

    def check(name: str, coordinate: float, bounds: tuple[float, float]) -> None:
        low, high = bounds
        if not 0 <= low <= coordinate <= high or not isfinite(high):
            raise ValueError(f"{basis}: {name}={coordinate:g} outside packet domain [{low:g}, {high:g}]")

    strength = 0.0
    for ion, z in charges.items():
        if not isfinite(z) or not z or not float(z).is_integer():
            raise ValueError(f"{basis}: invalid charge for {ion}")
        m = value(salt[ion])
        check(f"{ion} mol/kg", m, domain.ion_molalities[ion])
        strength += 0.5 * m * z**2
    check("ionic strength mol/kg", strength, domain.ionic_strength)
    check("organic loading mol/mol", value(organic_loading), domain.organic_loading)
    return strength


def packet_domains(model: Mixture) -> list[SaltDomain]:
    """Read explicit salt_domain records on the retained document and packet domains."""
    try:
        document: Any = document_mapping(model.parameters)
    except ValueError:
        # Models constructed directly from native arrays have no packet metadata.
        return []
    return [
        SaltDomain(**record["salt_domain"])
        for source in [document, *document.get("materialization", [])]
        for record in source.get("domains", [])
        if "salt_domain" in record
    ]


def admit_salt_domain(
    unit: Any, domain: SaltDomain, streams: tuple[str, str], phases: Mapping[str, str],
    names: Mapping[str, str], charges: Mapping[str, float], masses: Mapping[str, float],
    flow_masses: Mapping[str, float] | None,
) -> None:
    """Check external inlet coordinates before constructing any equilibrium stage."""
    aq, org = streams
    for t in unit.flowsheet().time:
        feed: dict[str, dict[str, float]] = {}
        for s in streams:
            if not unit.config.streams[s].has_feed or unit.config.streams[s].side_streams:
                raise ValueError("Salt domain requires two external feeds without side streams")
            state = getattr(unit, s + "_inlet_state")[t]
            feed[s] = {
                names[j]: value(to_molar_flow(state.get_material_flow_terms(phases[s], j), j, flow_masses))
                for j in state.component_list
            }
        try:
            mw = next(masses[j] for j in getattr(unit, aq).component_list if names[j] == domain.solvent)
            kg = feed[aq][domain.solvent] * mw
            carrier = feed[org][domain.carrier]
            solute = feed[org][domain.solute]
        except (KeyError, StopIteration) as error:
            raise ValueError("Missing packet solvent, solvent mass, organic solute or carrier") from error
        if not (isfinite(kg) and kg > 0 and isfinite(carrier) and carrier > 0):
            raise ValueError("Salt domain requires positive finite solvent and organic carrier flows")
        ions = {j: charges[j] for j in feed[aq] if charges[j]}
        check_salt_domain(
            {j: feed[aq][j] / kg for j in ions}, f"MSContactor inlet at {t}", domain=domain,
            charges=ions, organic_loading=solute / carrier,
        )


def check_stage(stage: Any, index: Any) -> None:
    """Test the organic liquid alone, preserving trace species and its actual T and P."""
    stream, flows = stage._organic_outlet
    cfg = stage.equilibrium.config
    rows = stage.equilibrium._equilibrium
    label = f"stage {index}, organic stream {stream}"
    amounts = {cfg.species[j]: value(flow) for j, flow in flows.items()}
    total = sum(amounts.values())
    if not isfinite(total) or total <= 0 or any(n < 0 for n in amounts.values()):
        raise ValueError(f"{label}: invalid outlet for third-phase stability")
    feed = {j: n / total for j, n in amounts.items() if n}
    phase = eq.Phase(stream, kind="liquid", support=tuple(feed), composition_guess=feed)
    # Retain reactive standards for full-support liquids. On a restricted outlet,
    # test a physical split at fixed species inventory without absent reactants.
    temperature, pressure = (value(x) for x in rows.state)
    base = rows.problem if set(feed) == set(cfg.model.component_ids) else eq.Problem(T=temperature, P=pressure)
    problem = replace(base, phases=[phase], feed=eq.Amounts(feed), T=temperature, P=pressure)
    try:
        result = eq.solve_equilibrium(cfg.model, problem)
        if not result.success:
            raise ValueError(result.message)
        report = eq.stability_test(eq.compile_problem(cfg.model, problem), result)
    except (ValueError, RuntimeError) as error:
        raise ValueError(f"{label}: third-phase stability refused: {error}") from error
    for trial in report.witnesses:
        if trial.phase.kind == PhaseKind.Liquid:
            raise ValueError(
                f"{label}: third-phase instability ({report.descent}), "
                f"TPD/RT={trial.quantities['tpd_over_rt']:.12g}: {report.message}"
            )
    if report.descent == "undecided":
        raise ValueError(f"{label}: third-phase stability undecided: {report.message}")


def check_third_phase(contactor: Any) -> None:
    """Recheck each initialized or solved two-liquid stage for a liquid descent witness."""
    for index, stage in contactor.stages.items():
        if not hasattr(stage, "_organic_outlet"):
            raise ValueError(f"Third-phase check requires identified liquids at stage {index}")
        check_stage(stage, index)
