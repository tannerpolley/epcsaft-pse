"""S8c. Isothermal countercurrent extraction of water, 1-butanol and sodium acetate."""

import csv
import json
from dataclasses import dataclass
from math import fsum, log
from statistics import fmean
from typing import TYPE_CHECKING, Any

import epcsaft as engine
import pyomo.environ as p  # type: ignore[import-untyped]
from epcsaft import equilibrium as eq
from idaes.core import (  # type: ignore[import-untyped]
    Component,
    FlowDirection,
    FlowsheetBlock,
    LiquidPhase,
    MaterialFlowBasis,
    PhysicalParameterBlock,
    StateBlock,
    StateBlockData,
    declare_process_block_class,
)
from idaes.models.unit_models import MSContactor  # type: ignore[import-untyped]
from pyomo.common.config import ConfigValue  # type: ignore[import-untyped]

from epcsaft_pse import adapt_mscontactor, get_coupled_cyipopt_solver
from epcsaft_pse.examples._salt_inputs import NA, WATER, engine_source_root, packet_root
from epcsaft_pse.mscontactor import ContactorEquilibrium

BUTANOL, ACETATE, ACID, H, OH = (
    "1-butanol", "acetate-anion", "acetic-acid", "hydrogen-cation", "hydroxide-anion",
)
SPECIES = (WATER, BUTANOL, NA, ACETATE, ACID, H, OH)
AQ, ORG = "aqueous", "organic"
PHASES = (AQ, ORG)
TABLE_COMPONENTS = (WATER, BUTANOL, "salt")
TABLE_S1 = "engine/tests/cases/sodium-acetate-butanol-reacting-lle/inputs/source"
PACKET = "sodium-acetate-butanol-reacting-lle/1"
T, P = 298.15, 1e5
ROW_TOL = 1e-10
STAGES = 5
REACTION_KEYS: dict[str | int, str] = {"HAc": H, "H2O": OH}
EQUILIBRIUM_OPTIONS: dict[str, Any] = {"counter_ion": ACETATE, "identity_component": WATER, "minimum_gap": 0.1}
# E5 inlet split, expressed as the fraction of each component sent to the aqueous inlet.
AQUEOUS_INLET_SHARE = dict(zip(SPECIES, (0.85, 0.05, 0.99, 0.99, 0, 0, 0), strict=True))

u = p.units
if TYPE_CHECKING:

    class StreamParameters(PhysicalParameterBlock): ...

    class StreamState(StateBlock): ...


@declare_process_block_class("StreamParameters")
class StreamParameterData(PhysicalParameterBlock):
    """Molar-flow state for one isothermal liquid stream."""

    CONFIG = PhysicalParameterBlock.CONFIG()
    CONFIG.declare("phase", ConfigValue())
    CONFIG.declare("components", ConfigValue(default=SPECIES))

    def build(self) -> None:
        super().build()
        self.add_component(self.config.phase, LiquidPhase())
        for j in self.config.components:
            self.add_component(j, Component())
        self._state_block_class = StreamState

    @classmethod
    def define_metadata(cls, obj: Any) -> None:
        obj.add_default_units({"time": u.s, "length": u.m, "mass": u.kg, "amount": u.mol, "temperature": u.K})


@declare_process_block_class("StreamState", block_class=StateBlock)
class StreamStateData(StateBlockData):
    def build(self) -> None:
        super().build()
        self.flow = p.Var(self.component_list, units=u.mol / u.s, initialize=0)
        self.temperature = p.Var(units=u.K, initialize=T)
        self.pressure = p.Var(units=u.Pa, initialize=P)

    def define_state_vars(self) -> dict[str, Any]:
        return {"flow": self.flow, "temperature": self.temperature, "pressure": self.pressure}

    def get_material_flow_basis(self) -> Any:
        return MaterialFlowBasis.molar

    def get_material_flow_terms(self, phase: str, j: str) -> Any:
        return self.flow[j]


def table_s1_rows() -> list[dict[str, str]]:
    with (engine_source_root() / TABLE_S1 / "table-s1-ch3coona.csv").open(newline="") as observations:
        return list(csv.DictReader(line for line in observations if not line.startswith("#")))


def reacting_problem(
    model: engine.Mixture, row: dict[str, str]
) -> tuple[eq.Problem, dict[str, float]]:
    """Use equal masses of the two rounded Table S1 endpoints for the bulk feed."""
    mw = dict(zip(SPECIES, model.parameters.molar_masses, strict=True))
    w, b, s = (
        (float(row[f"aq_{j}"]) + float(row[f"org_{j}"])) / mass
        for j, mass in zip(TABLE_COMPONENTS, (mw[WATER], mw[BUTANOL], mw[NA] + mw[ACETATE]), strict=True)
    )
    total = w + b + 2 * s
    feed = dict(zip(SPECIES, (w / total, b / total, s / total, s / total, 0, 0, 0), strict=True))
    salt = feed[NA]
    aq = [0.0, 0.01, 1.5 * salt, 1.5 * salt, 1e-7, 1e-12, 1e-6]
    org = [0.3, 0.0, salt / 10, salt / 10, 1e-7, 1e-12, 1e-8]
    aq[0], org[1] = 1 - sum(aq[1:]), 1 - org[0] - sum(org[2:])
    records = json.loads((packet_root() / PACKET / "parameters/reactions.json").read_text())["reactions"]
    problem = eq.Problem(
        T=T,
        P=P,
        feed=eq.Amounts(feed),
        row_tolerance=ROW_TOL,
        reactions=[
            eq.Reaction(
                r["stoichiometry"],
                name=name,
                reference=eq.ReactionReference(eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution),
                correlation=eq.ReactionLogPolynomial(
                    -r["pK"] * log(10), 0, 0, 0, T, T, T, "molality-pK-" + name
                ),
            )
            for name, r in records.items()
        ],
        neutral_reference=eq.NeutralReference(
            solvent=WATER, standard_molality_mol_per_kg=1, solute_molality_ratios=dict.fromkeys(SPECIES[1:], 1)
        ),
        phases=[
            eq.Phase(phase, kind="liquid", support=SPECIES, composition_guess=guess)
            for phase, guess in zip(PHASES, (aq, org), strict=True)
        ],
    )
    return problem, feed


@dataclass(frozen=True)
class TieLine:
    row: int
    native: eq.EquilibriumResult
    observed: dict[tuple[str, str], float]
    predicted: dict[tuple[str, str], float]

    @property
    def deviations(self) -> dict[tuple[str, str], float]:
        return {key: w - self.observed[key] for key, w in self.predicted.items()}


def _compare_tie_line(
    model: engine.Mixture, problem: eq.Problem, row: dict[str, str]
) -> TieLine:
    native = eq.solve_equilibrium(model, problem)
    observed = {
        (phase, j): float(row[f"{prefix}_{j}"])
        for phase, prefix in zip(PHASES, ("aq", "org"), strict=True)
        for j in TABLE_COMPONENTS
    }
    predicted = {}
    mw = model.parameters.molar_masses
    if native.phase_count == 2:
        for i, phase in enumerate(PHASES):
            x = native.phase_mole_fractions(i)
            # The Engine's Table S1 projection uses Na as the analytical salt marker.
            masses = (x[0] * mw[0], x[1] * mw[1], x[2] * (mw[2] + mw[3]))
            predicted.update({(phase, j): m / fsum(masses) for j, m in zip(TABLE_COMPONENTS, masses, strict=True)})
    return TieLine(int(row["row"]), native, observed, predicted)


@dataclass
class ExtractionResult:
    model: Any
    adapter: ContactorEquilibrium
    termination: str
    audit: dict[Any, dict[str, Any]]
    tie_lines: list[TieLine]
    source_uncertainty: dict[str, dict[str, float]]
    published_aad: float


def main() -> ExtractionResult:
    """Solve the five-stage E5 cascade and compare four single-stage splits with Table S1."""
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [(PACKET, SPECIES)]))
    rows = table_s1_rows()
    problem, feed = reacting_problem(model, rows[0])

    m = p.ConcreteModel()
    m.fs = fs = FlowsheetBlock(dynamic=False)
    fs.aqueous_params = StreamParameters(phase="Aq")
    fs.organic_params = StreamParameters(phase="Org")
    fs.unit = unit = MSContactor(
        number_of_finite_elements=STAGES,
        streams={
            AQ: {
                "property_package": fs.aqueous_params,
                "has_energy_balance": False,
                "has_pressure_balance": True,
                "flow_direction": FlowDirection.forward,
            },
            ORG: {
                "property_package": fs.organic_params,
                "has_energy_balance": False,
                "has_pressure_balance": False,
                "flow_direction": FlowDirection.backward,
            },
        },
    )
    # The normalized Table S1 feed is used at a combined throughput of 1 mol/s.
    for phase in PHASES:
        inlet = getattr(unit, phase + "_inlet_state")[0]
        inlet.temperature.fix(T)
        inlet.pressure.fix(P)
        for j, amount in feed.items():
            fraction = AQUEOUS_INLET_SHARE[j]
            flow = amount * (fraction if phase == AQ else 1 - fraction)
            inlet.flow[j].fix(flow)
            for state in getattr(unit, phase).values():
                state.flow[j].set_value(flow)
    adapter = adapt_mscontactor(
        unit, model=model, problem=problem, temperature=T, reaction_keys=REACTION_KEYS,
        derivatives="exact", **EQUILIBRIUM_OPTIONS,
    )
    solution = get_coupled_cyipopt_solver(m, tol=1e-12, constr_viol_tol=1e-12).solve(m)
    ties = [_compare_tie_line(model, problem, rows[0])]
    ties.extend(_compare_tie_line(model, reacting_problem(model, row)[0], row) for row in rows[1:])
    source = json.loads((engine_source_root() / TABLE_S1 / "source-values.json").read_text())
    return ExtractionResult(
        m, adapter, str(solution.solver.termination_condition), adapter.audit(), ties,
        source["standard_uncertainty_w"]["table_s1"], source["reported_absolute_average_deviation_w"]["ternary"],
    )


def _report(result: ExtractionResult) -> None:
    unit = result.model.fs.unit
    aq_in, org_in = unit.aqueous_inlet_state[0], unit.organic_inlet_state[0]
    feed = {j: p.value(aq_in.flow[j] + org_in.flow[j]) for j in SPECIES}
    raffinate, extract = unit.aqueous[0, STAGES], unit.organic[0, 1]
    acid = fsum((raffinate.flow[ACID](), extract.flow[ACID]()))
    print(f"{STAGES} countercurrent stages at {T} K and {P / 1e5:g} bar, {result.termination}")
    print("Domain limited to 298.15 K and 1 bar. A vanishing liquid phase is outside the domain.")
    print("D1 assumes zero unprinted k_ij and l_ij and uncorrected Wolbach–Sandler acid cross-association.")
    print(f"Aqueous stage {STAGES} is the raffinate. Organic stage 1 is the extract.")
    print(f"Mole fractions ordered as {', '.join(SPECIES)}")
    for e in unit.elements:
        for phase in PHASES:
            state = getattr(unit, phase)[0, e]
            flows = [state.flow[j]() for j in SPECIES]
            total = fsum(flows)
            print(f"Stage {e} {phase} at {total:.12g} mol/s, x = {', '.join(f'{n / total:.12g}' for n in flows)}")
    acetate = extract.flow[ACETATE]() + extract.flow[ACID]()
    print(f"The extract recovers {extract.flow[NA]() / feed[NA]:.8%} of inlet sodium acetate (Na basis)")
    print(f"The extract recovers {acetate / feed[ACETATE]:.8%} of inlet total acetate (Ac- + HAc)")
    print(
        f"The cascade forms {acid:.12g} mol/s acetic acid, "
        f"with {extract.flow[ACID]():.12g} mol/s to the extract ({extract.flow[ACID]() / acid:.8%})"
    )
    butanol, water = raffinate.flow[BUTANOL](), extract.flow[WATER]()
    print(
        f"The raffinate carries {butanol:.12g} mol/s 1-butanol ({butanol / feed[BUTANOL]:.8%} of combined inlet), "
        f"net aqueous transfer {butanol - aq_in.flow[BUTANOL]():+.12g} mol/s"
    )
    print(
        f"The extract carries {water:.12g} mol/s water ({water / feed[WATER]:.8%} of combined inlet), "
        f"net organic transfer {water - org_in.flow[WATER]():+.12g} mol/s"
    )
    print("Mohammad et al. (2016) SI Table S1, mass fractions, showing all signed deviations")
    for tie in result.tie_lines:
        print(f"Tie line {tie.row}, native row residual {tie.native.convergence.residual:.3g}, {tie.native.message}")
        for (phase, j), deviation in tie.deviations.items():
            key = phase, j
            uncertainty = result.source_uncertainty["aq" if phase == AQ else "org"][j]
            verdict = "within" if abs(deviation) <= uncertainty + ROW_TOL else "outside"
            print(
                f"  {phase:7s} {j:9s} observed {tie.observed[key]:.4f}, predicted {tie.predicted[key]:.10f}, "
                f"deviation {deviation:+.10f}, {verdict} standard uncertainty {uncertainty:g}"
            )
    if all(tie.native.requested_tolerance_met and tie.predicted for tie in result.tie_lines):
        aad = fmean(abs(d) for tie in result.tie_lines for d in tie.deviations.values())
        print(f"Mean absolute mass-fraction deviation {aad:.10f}, Mohammad et al. Table 4 {result.published_aad:g}")


if __name__ == "__main__":
    result = main()
    _report(result)
    if result.termination != "optimal" or not all(
        tie.native.success and tie.native.requested_tolerance_met for tie in result.tie_lines
    ):
        raise SystemExit(1)
