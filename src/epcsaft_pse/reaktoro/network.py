"""Compile Reaktoro standard-state declarations, leaving equilibrium to the Engine."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from importlib.metadata import version
from math import exp, fsum, isfinite, log
from typing import Any

import numpy as np
from epcsaft import Mixture
from epcsaft import equilibrium as eq

from ._deps import require_reaktoro
from .species import ReaktoroBridgeError, _elements, _lookup, _unique

_TR = 298.15
_LN10 = log(10)
_BASIS = "molality-infinite-dilution"


@dataclass(frozen=True)
class ReactionNetwork:
    """Engine declarations with independent, electroneutral feed coordinates."""

    reactions: tuple[eq.Reaction, ...]
    solids: tuple[eq.Solid, ...]
    inventories: dict[str, dict[str, float]]
    engine_controls: tuple[str, ...]
    feed_matrix: dict[str, list[float]]
    solute_molality_ratios: dict[str, float]
    provenance: dict[str, Any]

    def problem(
        self, *, T: float, P: float, feed: Mapping[str, float], phases: Sequence[eq.Phase] | None = None
    ) -> eq.Problem:
        """Build a problem from Engine species amounts at T (K), P (Pa)."""
        fixed = self.provenance["fixed_temperature"]
        if fixed is not None and T != fixed:
            raise ReaktoroBridgeError(f"Fixed-temperature constants require T = {fixed} K")
        if phases is None:
            phases = [eq.Phase("L", kind="liquid", support=tuple(self.feed_matrix))]
        return eq.Problem(
            T=T, P=P, feed=eq.Amounts(dict(feed)), phases=phases, reactions=self.reactions, solids=self.solids,
            neutral_reference=eq.NeutralReference(
                solvent=self.provenance["water"], standard_molality_mol_per_kg=1.0,
                solute_molality_ratios=self.solute_molality_ratios,
            ),
        )

    def parameter_block_config(
        self, *, model: Mixture, problem: eq.Problem, phases: Mapping[str, str] | None = None,
        candidate_solids: bool = False, **options: Any,
    ) -> dict[str, Any]:
        """Supply ConservedEquilibriumParameterBlock options, including its own capability gates."""
        if phases is None:
            phases = {"L": "Liq", **{solid.name: "Sol" for solid in self.solids}}
        fixed = self.provenance["fixed_temperature"]
        if fixed is not None and (options.setdefault("temperature", fixed) != fixed or problem.T != fixed):
            raise ReaktoroBridgeError(f"Fixed-temperature constants require T = {fixed} K")
        return dict(
            model=model, problem=problem, inventories=self.inventories, engine_controls=self.engine_controls,
            feed_matrix=self.feed_matrix, phases=dict(phases), candidate_solids=candidate_solids, **options,
        )


def _reactants(sp: Any) -> dict[str, float]:
    return {s.name(): n for s, n in sp.reaction().reactants()}


def _params(sp: Any) -> Any:
    model = sp.reaction().reactionThermoModel() if _reactants(sp) else sp.standardThermoModel()
    return json.loads(model.params().dumpJson())


def _polynomial(sp: Any, pressure: float, gas_constant: float) -> np.ndarray | None:
    """Return -G°/(RT) in the Engine basis of 1, 1/T, ln(T/Tr), T, 1/T², T²."""
    params = _params(sp)
    if not _reactants(sp):
        # PHREEQC master Gibbs energies are zero. HKF and other absolute models are not.
        return np.zeros(6) if params is None else None
    if not params:
        return None
    kind, data = next(iter(params.items()))
    if kind not in ("PhreeqcLgK", "ConstLgK", "VantHoff") or data["Pr"] != pressure:
        return None
    result = np.zeros(6)
    if kind == "PhreeqcLgK":
        result[:] = (
            data["A1"] * _LN10 + data["A4"] * log(_TR), data["A3"] * _LN10,
            data["A4"], data["A2"] * _LN10, data["A5"] * _LN10, data["A6"] * _LN10,
        )
    else:
        result[0] = data["lgKr"] * _LN10
        if kind == "VantHoff":
            result[1] = -data["dHr"] / gas_constant
            result[0] -= result[1] / data["Tr"]
    for reactant, amount in sp.reaction().reactants():
        law = _polynomial(reactant, pressure, gas_constant)
        if law is None:
            return None
        result += amount * law
    return result


def _constant(
    terms: list[tuple[Any, float]], temperature_range: tuple[float, float] | None,
    temperature: float | None, pressure: float, gas_constant: float,
) -> dict[str, Any]:
    coefficients = np.zeros(6)
    for sp, amount in terms:
        law = _polynomial(sp, pressure, gas_constant)
        if law is None:
            if temperature is None:
                raise ReaktoroBridgeError("Non-polynomial thermo models require a fixed temperature")
            delta_g = fsum(n * float(s.props(temperature, pressure).G0) for s, n in terms)
            return {"equilibrium_constant": exp(-delta_g / (gas_constant * temperature))}
        coefficients += amount * law
    if temperature_range is None:
        raise ReaktoroBridgeError("Polynomial conversions require temperature_range in K")
    a, b, c, d, e, f = coefficients
    return {"correlation": eq.ReactionLogPolynomial(a, b, c, d, _TR, *temperature_range, _BASIS, e=e, f=f)}


def _signature(database: Any) -> tuple[Any, ...]:
    return tuple((sp.name(), sp.formula().str(), sp.standardThermoModel().params().dumpJson())
                 for sp in database.species())


@cache
def _embedded_signature(kind: str, filename: str) -> tuple[Any, ...]:
    return _signature(getattr(require_reaktoro(), kind)(filename))


def _database_file(database: Any) -> str | None:
    # The Python Database API drops the constructor filename. Identify only matching embedded records.
    cls = type(database)
    filename = {"PhreeqcDatabase": "pitzer.dat", "SupcrtDatabase": "supcrtbl"}.get(cls.__name__)
    if filename and _signature(database) == _embedded_signature(cls.__name__, filename):
        return filename
    return None


def compile_network(
    database: Any, *, species: Mapping[str, str], inventories: Sequence[str],
    minerals: Mapping[str, str] = {}, primary: Sequence[str] | None = None,
    temperature_range: tuple[float, float] | None = None, temperature: float | None = None,
    pressure: float = 101325.0, solute_molality_ratios: Mapping[str, float] | None = None,
    solid_molar_volumes: Mapping[str, float] | None = None,
    database_file: str | None = None,
) -> ReactionNetwork:
    """Compile Reaktoro-name → Engine-ID selections on the molality infinite-dilution basis.

    Primary names use Reaktoro spelling. Inventories are independent element symbols.
    Supply solid_molar_volumes (m³/mol, keyed by Reaktoro mineral name) when a database
    mineral lacks a positive molar volume, and database_file for custom sources whose
    filename Reaktoro does not retain.
    """
    rkt = require_reaktoro()
    if set(species) & set(minerals):
        raise ReaktoroBridgeError("A species cannot also be a mineral")
    if solid_molar_volumes is not None and (extra := sorted(set(solid_molar_volumes) - set(minerals))):
        raise ReaktoroBridgeError(f"solid_molar_volumes contains unselected minerals: {extra}")
    ids = {**species, **minerals}
    _unique(ids)
    selected = {key: _lookup(database, key) for key in ids}
    for key, sp in selected.items():
        expected = rkt.AggregateState.Solid if key in minerals else rkt.AggregateState.Aqueous
        if sp.aggregateState() != expected:
            raise ReaktoroBridgeError(f"{key} does not have the required aggregate state {expected}")
    composition = {key: _elements(sp) for key, sp in selected.items()}
    waters = [key for key in species if composition[key] == {"H": 2, "O": 1} and not selected[key].charge()]
    if len(waters) != 1:
        raise ReaktoroBridgeError("Select exactly one aqueous water species")
    elements = sorted(set().union(*composition.values()))
    columns = {
        key: [row.get(symbol, 0.0) for symbol in elements] + [selected[key].charge()]
        for key, row in composition.items()
    }
    if primary is None:
        primary = [key for key in species if not _reactants(selected[key])]
        if all(key in primary for key in species) and any(_params(selected[key]) for key in species):
            raise ReaktoroBridgeError("Specify primary species for databases without formation reactions")
    rank = np.linalg.matrix_rank(np.array([columns[key] for key in species]))
    if len(primary) != rank or not set(primary) <= species.keys():
        raise ReaktoroBridgeError(f"Expected {rank} independent primary species")
    basis = np.array([columns[key] for key in primary]).T
    if np.linalg.matrix_rank(basis) != rank:
        raise ReaktoroBridgeError("The primary species are dependent")
    controls = tuple(inventories)
    if len(controls) != rank - 1 or not set(controls) <= set(elements):
        raise ReaktoroBridgeError(f"Expected {rank - 1} independent element inventories")
    independent = [elements.index(symbol) for symbol in controls] + [-1]
    rows = basis[independent]
    if np.linalg.matrix_rank(rows) != rank:
        raise ReaktoroBridgeError("Inventories and charge must be independent")
    feed = np.linalg.solve(rows, np.eye(rank)[:, :-1])
    matrix = {id_: [0.0] * len(controls) for id_ in species.values()}
    matrix.update({species[key]: row.tolist() for key, row in zip(primary, feed, strict=True)})
    projection = {
        symbol: {ids[key]: row[symbol] for key, row in composition.items() if symbol in row}
        for symbol in controls
    }

    source = {
        "database": type(database).__name__, "database_file": database_file or _database_file(database),
        "reaktoro": rkt.__version__, "reaktoro_pse": version("reaktoro-pse"),
        "Pr": pressure, "temperature_range": temperature_range,
    }
    records: dict[str, Any] = {}
    reactions = []
    solids = []
    reference = eq.ReactionReference(eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution, pressure)
    fixed = None
    for key, sp in selected.items():
        if key in primary:
            continue
        # Solve on the independent rows, then verify every element and charge.
        nu = np.linalg.solve(rows, np.array(columns[key])[independent])
        if max(abs(basis @ nu - columns[key])) > 1e-12:
            raise ReaktoroBridgeError(f"Primary species cannot represent {key}")
        weights = {k: float(n) for k, n in zip(primary, nu, strict=True) if n}
        formula = {species[k]: n for k, n in weights.items()}
        sign = -1 if key in minerals else 1
        terms = [(sp, sign), *((selected[k], -sign * n) for k, n in weights.items())]
        law = _constant(terms, temperature_range, temperature, pressure, rkt.universalGasConstant)
        polynomial = "correlation" in law
        if not polynomial:
            fixed = temperature
        records[ids[key]] = {
            **source, "species": key, "formation_reactants": _reactants(sp), "params": _params(sp),
            "conversion": "polynomial" if polynomial else "fixed_temperature",
            "T_ref": _TR if polynomial else temperature,
            "terms": {s.name(): {"coefficient": n, "params": _params(s)} for s, n in terms},
        }
        if key in minerals:
            if solid_molar_volumes is not None and key in solid_molar_volumes:
                molar_volume = float(solid_molar_volumes[key])
                volume_source = "override"
            else:
                molar_volume = float(sp.props(_TR, pressure).V0)
                volume_source = "database"
            if not isfinite(molar_volume) or molar_volume <= 0:
                raise ReaktoroBridgeError(
                    f"Mineral {key!r} has non-positive or non-finite molar volume ({molar_volume}); "
                    f"supply solid_molar_volumes={{{key!r}: ...}} in m³/mol"
                )
            records[ids[key]]["molar_volume_m3_per_mol"] = molar_volume
            records[ids[key]]["molar_volume_source"] = volume_source
            solids.append(eq.Solid(
                ids[key], formula=formula, amount=eq.Free(), reference=reference,
                molar_volume_m3_per_mol=molar_volume, **law,
            ))
        else:
            stoich = {ids[key]: 1.0, **{j: -n for j, n in formula.items()}}
            reactions.append(eq.Reaction(stoich, name=ids[key], reference=reference, **law))
    water_id = species[waters[0]]
    solutes = {j for j in species.values() if j != water_id}
    if solute_molality_ratios is None:
        if not solids:
            raise ReaktoroBridgeError("Specify solute_molality_ratios when no minerals are selected")
        solute_molality_ratios = {
            j: fsum(s.formula.get(j, 0.0) for s in solids) for j in species.values()
            if j != water_id and any(j in s.formula for s in solids)
        }
    if water_id in solute_molality_ratios:
        raise ReaktoroBridgeError(f"solute_molality_ratios must exclude solvent {water_id!r}")
    if extra := sorted(set(solute_molality_ratios) - solutes):
        raise ReaktoroBridgeError(f"solute_molality_ratios contains unselected species: {extra}")
    if missing := sorted(solutes - set(solute_molality_ratios)):
        raise ReaktoroBridgeError(
            f"Specify solute_molality_ratios covering all non-solvent species; missing {missing}"
        )
    if bad := [j for j, ratio in solute_molality_ratios.items() if not isfinite(ratio) or ratio <= 0]:
        raise ReaktoroBridgeError(f"solute_molality_ratios must be finite and positive; invalid {bad}")
    provenance = {
        **source, "water": water_id, "fixed_temperature": fixed,
        "primary": tuple(primary), "species": dict(species), "records": records,
    }
    return ReactionNetwork(tuple(reactions), tuple(solids), projection, controls, matrix,
                           dict(solute_molality_ratios), provenance)
