"""Qualification of liquid feeds and finite liquid-split evidence at stage outlets."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import fsum, isfinite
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


def _check_bound(basis: str, name: str, coordinate: float, bounds: tuple[float, float]) -> None:
    low, high = bounds
    if not 0 <= low <= coordinate <= high or not isfinite(high):
        raise ValueError(f"{basis}: {name}={coordinate:g} outside packet domain [{low:g}, {high:g}]")


def check_salt_domain(
    salt: Any, basis: str = "carbonation liquor", *, domain: SaltDomain | None = None,
    charges: Mapping[str, float] | None = None, organic_loading: float | None = None,
    model: Mixture | None = None, T: float | None = None, P: float | None = None,
) -> float | None:
    """Return scalar molality or explicit ionic strength. With model, check aqueous amounts by ID."""
    if model is not None:
        if domain is not None or charges is not None or organic_loading is not None:
            raise ValueError("Check native aqueous amounts separately from explicit molalities")
        if not isinstance(salt, Mapping) or set(salt).difference(model.component_ids):
            raise ValueError(f"{basis}: expected aqueous amounts keyed by Engine component ID")
        amounts = [value(salt.get(j, 0.0)) for j in model.component_ids]
        if any(not isfinite(n) or n < 0 for n in amounts) or (total := fsum(amounts)) <= 0:
            raise ValueError(f"{basis}: require nonnegative finite flows and positive total aqueous flow")
        for solvent in _native_solvents(model):
            flow = value(salt.get(solvent, 0.0))
            if not (isfinite(flow) and flow > 0):
                raise ValueError(f"{basis}: require positive finite solvent flow ({solvent})")
        for violation in model.outside_domains([n / total for n in amounts], T=T, P=P):
            if violation.variable in ("solute_molality", "ionic_strength"):
                raise ValueError(
                    f"{basis}: {violation.solute} {violation.variable}={violation.value:.12g} "
                    f"{violation.side} packet bound {violation.bound:.12g} {violation.unit} "
                    f"({violation.packet}, {violation.domain_id})"
                )
        return None
    if domain is None:
        if charges is not None or organic_loading is not None:
            raise ValueError("Packet coordinates require a salt domain")
        return _legacy_salt_domain(salt, basis)
    if not isinstance(salt, Mapping) or not charges or organic_loading is None:
        raise ValueError(f"{basis}: require ion molalities, charges and organic loading")
    if salt.keys() != domain.ion_molalities.keys() or salt.keys() != charges.keys():
        raise ValueError(f"{basis}: ion molalities, charges and packet bounds must cover the same ions")

    strength = 0.0
    for ion, z in charges.items():
        if not isfinite(z) or not z or not float(z).is_integer():
            raise ValueError(f"{basis}: invalid charge for {ion}")
        m = value(salt[ion])
        _check_bound(basis, f"{ion} mol/kg", m, domain.ion_molalities[ion])
        strength += 0.5 * m * z**2
    _check_bound(basis, "ionic strength mol/kg", strength, domain.ionic_strength)
    _check_bound(basis, "organic loading mol/mol", value(organic_loading), domain.organic_loading)
    return strength


@dataclass(frozen=True)
class _Loading:
    organic_loading: tuple[float, float]
    solute: str
    carrier: str


def _record_applies_to_model(record: Mapping[str, Any], component_ids: set[str], has_ions: bool) -> bool:
    solvent = record.get("solvent")
    if not isinstance(solvent, str) or solvent not in component_ids:
        return False
    for side in ("min", "max"):
        bounds = record.get(f"solute_molality_{side}")
        if isinstance(bounds, Mapping) and component_ids.intersection(bounds):
            return True
    if any(f"ionic_strength_{side}" in record for side in ("min", "max")):
        solutes = record.get("ionic_strength_solutes")
        return bool(component_ids.intersection(solutes)) if solutes is not None else has_ions
    return False


def _native_solvents(model: Mixture) -> tuple[str, ...]:
    try:
        document: Any = document_mapping(model.parameters)
    except ValueError:
        return ()
    component_ids = set(model.component_ids)
    has_ions = any(model.parameters.charge_numbers)
    solvents: list[str] = []
    for source in [document, *document.get("materialization", [])]:
        for record in source.get("domains", []):
            if _record_applies_to_model(record, component_ids, has_ions):
                solvent = record["solvent"]
                if solvent not in solvents:
                    solvents.append(solvent)
    return tuple(solvents)


def packet_domains(model: Mixture) -> tuple[bool, list[SaltDomain | _Loading]]:
    """Detect native salt coordinates and collect supplementary loading declarations."""
    try:
        document: Any = document_mapping(model.parameters)
    except ValueError:
        # Models constructed directly from native arrays have no packet metadata.
        return False, []
    component_ids = set(model.component_ids)
    has_ions = any(model.parameters.charge_numbers)
    native = False
    domains: list[SaltDomain | _Loading] = []
    for source in [document, *document.get("materialization", [])]:
        for record in source.get("domains", []):
            if _record_applies_to_model(record, component_ids, has_ions):
                native = True
            if "salt_domain" in record:
                fields = record["salt_domain"]
                domains.append(SaltDomain(**fields) if "ion_molalities" in fields else _Loading(**fields))
            if "organic_loading" in record:
                domains.append(_Loading(record["organic_loading"], record["solute"], record["carrier"]))
    return native, domains


def admit_salt_domain(
    unit: Any, model: Mixture, domains: list[SaltDomain | _Loading],
    streams: tuple[str, str], phases: Mapping[str, str],
    names: Mapping[str, str], masses: Mapping[str, float], flow_masses: Mapping[str, float] | None,
) -> None:
    """Check external inlet coordinates before constructing any equilibrium stage."""
    aq, org = streams
    charges = dict(zip(model.component_ids, model.parameters.charge_numbers, strict=True))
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
        basis = f"{unit.name}, {aq} inlet at {t}"
        check_salt_domain(feed[aq], basis, model=model)
        for domain in domains:
            try:
                carrier = feed[org][domain.carrier]
                solute = feed[org][domain.solute]
            except KeyError as error:
                raise ValueError(f"{unit.name}, {org}: missing organic solute or carrier") from error
            if not (isfinite(carrier) and carrier > 0):
                raise ValueError(f"{unit.name}, {org}: require positive finite organic carrier flow")
            if isinstance(domain, _Loading):
                _check_bound(f"{unit.name}, {org}", "organic loading mol/mol", solute / carrier,
                             domain.organic_loading)
                continue
            try:
                mw = next(masses[j] for j in getattr(unit, aq).component_list if names[j] == domain.solvent)
                kg = feed[aq][domain.solvent] * mw
            except (KeyError, StopIteration) as error:
                raise ValueError(f"{basis}: missing packet solvent or solvent mass") from error
            if not (isfinite(kg) and kg > 0):
                raise ValueError(f"{basis}: require positive finite solvent flow")
            ions = {j: charges[j] for j in feed[aq] if charges[j]}
            check_salt_domain(
                {j: feed[aq][j] / kg for j in ions}, basis, domain=domain,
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
    if report.descent == "undecided" or any(
        report.trials[i].phase.kind == PhaseKind.Liquid for i in report.undecided
    ):
        raise ValueError(f"{label}: third-phase stability undecided: {report.message}")


def check_third_phase(contactor: Any) -> None:
    """Recheck each initialized or solved two-liquid stage for a liquid descent witness."""
    for index, stage in contactor.stages.items():
        if not hasattr(stage, "_organic_outlet"):
            raise ValueError(f"Third-phase check requires identified liquids at stage {index}")
        check_stage(stage, index)
