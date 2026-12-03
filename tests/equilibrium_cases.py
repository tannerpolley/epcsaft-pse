"""S6a declarations on the installed wheel's packet revisions."""

import json
import math
from dataclasses import dataclass
from typing import Any

import epcsaft as engine
from engine_inputs import NACL, PACKETS, halite_declaration
from epcsaft import equilibrium as eq
from epcsaft import regression

WATER, NA, CL = NACL
K = "potassium-cation"
D1 = (
    WATER,
    "1-butanol",
    NA,
    "acetate-anion",
    "acetic-acid",
    "hydrogen-cation",
    "hydroxide-anion",
)
T = 298.15


@dataclass
class Case:
    model: engine.Mixture
    problem: eq.Problem
    feed: dict[str, float]
    options: dict[str, Any]


def liquids() -> Case:
    names = (WATER, "isobutanol")
    params = engine.Parameters.from_packets(PACKETS, [("khudaida-2026-figure-2-electrolyte-lle/7", names)])
    # Constant Cp is a caloric interface fixture.
    form = engine.IdealPolynomial([30, 0], 300, 1000, 50)
    interval = engine.IdealInterval(150, 350, True, True, engine.IdealCorrelation(form, 1e5))
    model = engine.Mixture(
        params,
        thermochemistry=engine.ThermochemistryRecord(1e5, [[interval], [interval]]),
        active_parameters=[regression.active_parameter(params, "k_ij", ("isobutanol", WATER))],
    )
    feed = dict(zip(names, (0.7, 0.3), strict=True))
    phases = [
        eq.Phase("organic", kind="liquid", support=names, composition_guess=(0.46, 0.54)),
        eq.Phase("aqueous", kind="liquid", support=names, composition_guess=(0.99, 0.01)),
    ]
    return Case(
        model,
        eq.Problem(T=T, P=1e5, phases=phases, feed=eq.Amounts(feed)),
        feed,
        {
            "identity_component": "isobutanol",
            "minimum_gap": 0.1,
            "continuation": eq.Continuation(
                initial_step=0.05,
                minimum_step=1e-3,
                max_steps=200,
                max_retries_per_step=5,
            ),
        },
    )


def salts(multiple: bool) -> Case:
    names = (WATER, NA, K, CL) if multiple else NACL
    packet = "held-2014-strategy2/" + ("2" if multiple else "1")
    model = engine.Mixture(engine.Parameters.from_packets(PACKETS, [(packet, names)]))
    feed = {
        WATER: 1 / model.parameters.molar_masses[0],
        NA: 8.0 if multiple else 10.0,
        CL: 12.0 if multiple else 10.0,
    }
    declaration = halite_declaration(version=1)
    if multiple:
        feed[K] = 4.0
        # PHREEQC pitzer.dat (phreeqpython 1.6.2), PHASES/Sylvite, log10 K and Vm (cm³/mol).
        ln10 = math.log(10)
        law = eq.ReactionLogPolynomial(
            -50.571 * ln10,
            1.3135e4 * ln10,
            0,
            9.8815e-2 * ln10,
            T,
            273.15,
            473.15,
            "molality-infinite-dilution",
            e=-1.3754e6 * ln10,
            f=-7.393e-5 * ln10,
        )
        declaration["solids"] += (
            eq.Solid(
                "sylvite",
                formula={K: 1, CL: 1},
                correlation=law,
                reference=eq.ReactionReference(
                    eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution, 101325
                ),
                molar_volume_m3_per_mol=37.5e-6,
            ),
        )
        declaration["neutral_reference"] = eq.NeutralReference(
            solvent=WATER,
            standard_molality_mol_per_kg=1,
            solute_molality_ratios={NA: 1, K: 1, CL: 2},
        )
    problem = eq.Problem(
        T=T,
        P=101325,
        phases=[eq.Phase("brine", kind="liquid", support=names)],
        feed=eq.Amounts(feed),
        **declaration,
    )
    return Case(model, problem, feed, {"counter_ion": CL})


def reacting() -> Case:
    packet = "sodium-acetate-butanol-reacting-lle/1"
    model = engine.Mixture(engine.Parameters.from_packets(PACKETS, [(packet, D1)]))
    # Engine D1 source CSV, Table S1 row 1 (Mohammad et al. 2016 SI): equal masses of each endpoint.
    masses = (18.01528, 74.1216, 82.03379)
    w, b, salt = [
        (a + o) / mw
        for a, o, mw in zip((0.8713, 0.0425, 0.0863), (0.1655, 0.8330, 0.0015), masses, strict=True)
    ]
    total = w + b + 2 * salt
    feed = dict(zip(D1, [n / total for n in (w, b, salt, salt, 0, 0, 0)], strict=True))
    s = feed[NA]
    aq, org = (
        [0.0, 0.01, 1.5 * s, 1.5 * s, 1e-7, 1e-12, 1e-6],
        [0.3, 0.0, s / 10, s / 10, 1e-7, 1e-12, 1e-8],
    )
    aq[0], org[1] = 1 - sum(aq[1:]), 1 - org[0] - sum(org[2:])
    records = json.loads((PACKETS / packet / "parameters/reactions.json").read_text())["reactions"]
    reactions = [
        eq.Reaction(
            r["stoichiometry"],
            name=name,
            reference=eq.ReactionReference(eq.ReferenceSourceBasis.CommonMolalityInfiniteDilution),
            correlation=eq.ReactionLogPolynomial(
                -r["pK"] * math.log(10), 0, 0, 0, T, T, T, "molality-pK-" + name
            ),
        )
        for name, r in records.items()
    ]
    problem = eq.Problem(
        T=T,
        P=1e5,
        feed=eq.Amounts(feed),
        row_tolerance=1e-10,
        reactions=reactions,
        neutral_reference=eq.NeutralReference(
            solvent=WATER,
            standard_molality_mol_per_kg=1,
            solute_molality_ratios={k: 1 for k in D1[1:]},
        ),
        phases=[
            eq.Phase("aqueous", kind="liquid", support=D1, composition_guess=aq),
            eq.Phase("organic", kind="liquid", support=D1, composition_guess=org),
        ],
    )
    return Case(
        model,
        problem,
        feed,
        {
            "counter_ion": "acetate-anion",
            "identity_component": WATER,
            "minimum_gap": 0.1,
        },
    )
