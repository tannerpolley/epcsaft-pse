"""S6a declarations on the installed wheel's packet revisions."""

from dataclasses import dataclass
from typing import Any

import epcsaft as engine
from engine_inputs import NACL, halite_declaration, packet_root
from epcsaft import equilibrium as eq
from epcsaft import regression

from epcsaft_pse.examples._salt_inputs import mixed_salt_declaration
from epcsaft_pse.examples.reactive_sx import (
    EQUILIBRIUM_OPTIONS,
    PACKET,
    reacting_problem,
    table_s1_rows,
)
from epcsaft_pse.examples.reactive_sx import (
    SPECIES as D1,
)

WATER, NA, CL = NACL
K = "potassium-cation"
T = 298.15


@dataclass
class Case:
    model: engine.Mixture
    problem: eq.Problem
    feed: dict[str, float]
    options: dict[str, Any]


def liquids() -> Case:
    names = (WATER, "isobutanol")
    params = engine.Parameters.from_packets(packet_root(), [("khudaida-2026-figure-2-electrolyte-lle/7", names)])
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
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [(packet, names)]))
    feed = {
        WATER: 1 / model.parameters.molar_masses[0],
        NA: 8.0 if multiple else 10.0,
        CL: 12.0 if multiple else 10.0,
    }
    declaration = mixed_salt_declaration() if multiple else halite_declaration(version=1)
    if multiple:
        feed[K] = 4.0
    problem = eq.Problem(
        T=T,
        P=101325,
        phases=[eq.Phase("brine", kind="liquid", support=names)],
        feed=eq.Amounts(feed),
        **declaration,
    )
    return Case(model, problem, feed, {"counter_ion": CL})


def reacting() -> Case:
    model = engine.Mixture(engine.Parameters.from_packets(packet_root(), [(PACKET, D1)]))
    problem, feed = reacting_problem(model, table_s1_rows()[0])
    return Case(model, problem, feed, EQUILIBRIUM_OPTIONS)
