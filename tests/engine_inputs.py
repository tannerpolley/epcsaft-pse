"""Pinned packet inputs shared by the property and coupled-solver cases."""

from typing import Any

import epcsaft as engine

from epcsaft_pse.examples._salt_inputs import NACL, halite_declaration, packet_root

__all__ = ["NACL", "direct", "halite_declaration", "mixture", "packet_root"]


def mixture(packet: str, names: tuple[str, ...]) -> engine.Mixture:
    params = engine.Parameters.from_packets(packet_root(), [(packet, names)])
    # Constant Cp for an enthalpy interface test, with no claim to ion calorimetry.
    form = engine.IdealPolynomial([30.0, 0.0], 300.0, 1000.0, 50.0)
    interval = engine.IdealInterval(150, 350, True, True, engine.IdealCorrelation(form, 1e5))
    thermo = engine.ThermochemistryRecord(1e5, [[interval] for _ in names])
    return engine.Mixture(params, thermochemistry=thermo)


def direct(model: engine.Mixture, T: float, P: float, x: Any) -> Any:
    return model.pressure_actions(
        T,
        P,
        x=x,
        phase="liquid",
        directions=[engine.PressureActionDirection(composition=[0.0] * len(x))],
        observables=[
            engine.PropertyObservable.TotalEnthalpy,
            engine.PropertyObservable.LogFugacityCoefficient,
        ],
    )
