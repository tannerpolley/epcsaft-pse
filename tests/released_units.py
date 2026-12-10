"""Released-IDAES (2.13.0) units that stand in for the pinned ``Flash(phase_outlet_map=...)``.

``RoutingFlash`` is the pinned Flash's own construction from 2.13.0 parts: a
phase-equilibrium ``ControlVolume0DBlock`` whose ``properties_out`` is the mixed state
of an ideal ``phaseFlow`` ``Separator`` with one outlet per phase. It stands in for the
PrOMMiS fork's ``ReactiveElectrolyteFlash``, which is not installable here.

``LiquorParameterBlock`` and ``ProductParameterBlock`` transcribe PrOMMiS a2d8904
``extraction/stage.py::MolarFlowParameters`` and ``process/liquor_properties.py`` (the
aqueous and precipitate packages of the 2.13.0 ``Precipitator`` carbonation fallback),
on a mol/s basis with 1 kg water per litre.
"""

from typing import TYPE_CHECKING, Any

from idaes.core import (  # type: ignore[import-untyped]
    Component,
    ControlVolume0DBlock,
    EnergyBalanceType,
    MaterialBalanceType,
    MaterialFlowBasis,
    MomentumBalanceType,
    Phase,
    PhysicalParameterBlock,
    StateBlock,
    StateBlockData,
    UnitModelBlockData,
    declare_process_block_class,
)
from idaes.models.unit_models import Separator  # type: ignore[import-untyped]
from idaes.models.unit_models.flash import FlashData  # type: ignore[import-untyped]
from idaes.models.unit_models.separator import EnergySplittingType, SplittingType  # type: ignore[import-untyped]
from pyomo.common.config import ConfigValue  # type: ignore[import-untyped]
from pyomo.environ import Expression, Var  # type: ignore[import-untyped]
from pyomo.environ import units as u
from pyomo.network import Port  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from idaes.core import ProcessBlock  # type: ignore[import-untyped]

    class RoutingFlash(ProcessBlock): ...  # type: ignore[misc]

    class LiquorParameterBlock(ProcessBlock): ...  # type: ignore[misc]

    class ProductParameterBlock(ProcessBlock): ...  # type: ignore[misc]

    class MolarFlowStateBlock(ProcessBlock): ...  # type: ignore[misc]

# True when the installed IDAES Flash routes each phase to its own outlet (pinned ebea0f54).
FLASH = "phase_outlet_map" in FlashData.CONFIG


@declare_process_block_class("RoutingFlash")
class RoutingFlashData(UnitModelBlockData):
    CONFIG = UnitModelBlockData.CONFIG()
    CONFIG.declare("property_package", ConfigValue())
    CONFIG.declare("phase_outlet_map", ConfigValue())
    CONFIG.declare("isothermal_package", ConfigValue(default=False))

    def build(self) -> None:
        super().build()
        cfg = self.config
        cv = self.control_volume = ControlVolume0DBlock(
            dynamic=False, has_holdup=False, property_package=cfg.property_package
        )
        cv.add_state_blocks(has_phase_equilibrium=True)
        cv.add_material_balances(balance_type=MaterialBalanceType.componentTotal, has_phase_equilibrium=True)
        cv.add_energy_balances(balance_type=EnergyBalanceType.none)
        if not cfg.isothermal_package:
            cv.add_momentum_balances(balance_type=MomentumBalanceType.pressureTotal)
        self.add_inlet_port()
        outlets = list(dict.fromkeys(cfg.phase_outlet_map.values()))
        self.split = Separator(
            property_package=cfg.property_package,
            outlet_list=outlets,
            split_basis=SplittingType.phaseFlow,
            ideal_separation=True,
            ideal_split_map=cfg.phase_outlet_map,
            mixed_state_block=cv.properties_out,
            has_phase_equilibrium=False,
            energy_split_basis=EnergySplittingType.none if cfg.isothermal_package else EnergySplittingType.equal_temperature,
            momentum_balance_type=MomentumBalanceType.none if cfg.isothermal_package else MomentumBalanceType.pressureTotal,
        )
        for o in outlets:
            self.add_component(o, Port(extends=getattr(self.split, o)))


def phase_flash(kind: str, params: Any, outlets: dict[str, str], *, isothermal: bool = False) -> Any:
    """The pinned Flash(phase_outlet_map) or its released-IDAES RoutingFlash equivalent."""
    if kind == "routing":
        return RoutingFlash(property_package=params, phase_outlet_map=outlets, isothermal_package=isothermal)
    from idaes.models.unit_models import Flash  # type: ignore[import-untyped]

    extra: dict[str, Any] = (
        {"energy_split_basis": EnergySplittingType.none, "momentum_balance_type": MomentumBalanceType.none}
        if isothermal else {}
    )
    return Flash(
        property_package=params,
        phase_outlet_map=outlets,
        energy_balance_type=EnergyBalanceType.none,
        has_heat_transfer=False,
        has_pressure_change=False,
        **extra,
    )


LIQUOR = ("H2O", "Li", "Na", "Cl", "C")
# PrOMMiS a2d8904 liquor molar masses (waters.WATER_MOLAR_MASS_KG and MOLAR_MASS), kg/mol.
LIQUOR_MOLAR_MASS = {"H2O": 0.018016, "Li": 0.006941, "Na": 0.0229898, "Cl": 0.035453, "C": 0.0120111}


@declare_process_block_class("LiquorParameterBlock")
class LiquorParameterData(PhysicalParameterBlock):
    """Carbonation liquor flows; ``split`` is the percent of each component precipitated."""

    def build(self) -> None:
        super().build()
        self.Liq = Phase()
        for e in LIQUOR:
            self.add_component(e, Component())
        self._state_block_class = MolarFlowStateBlock
        self.split = Var(LIQUOR, initialize=0.0)
        for e in ("H2O", "Na", "Cl"):
            self.split[e].fix(0.0)

    @classmethod
    def define_metadata(cls, obj: Any) -> None:
        obj.add_properties({"flow_mol_comp": {"method": None}, "flow_vol": {"method": None},
                            "conc_mass_comp": {"method": None}})
        obj.add_default_units({"time": u.s, "length": u.m, "mass": u.kg, "amount": u.mol, "temperature": u.K})


@declare_process_block_class("ProductParameterBlock")
class ProductParameterData(PhysicalParameterBlock):
    """Precipitated Li2CO3: two Li per formula unit."""

    def build(self) -> None:
        super().build()
        self.Sol = Phase()
        self.add_component("Li2CO3", Component())
        self._state_block_class = MolarFlowStateBlock
        self.react = {"Li2CO3": "Li"}
        self.stoich = {"Li2CO3": 2}

    @classmethod
    def define_metadata(cls, obj: Any) -> None:
        obj.add_default_units({"time": u.s, "length": u.m, "mass": u.kg, "amount": u.mol, "temperature": u.K})


@declare_process_block_class("MolarFlowStateBlock", block_class=StateBlock)
class MolarFlowStateData(StateBlockData):
    def build(self) -> None:
        super().build()
        self.flow_mol_comp = Var(self.params.component_list, initialize=0.0, units=u.mol / u.s)
        if "H2O" in self.params.component_list:
            water = self.flow_mol_comp["H2O"] * LIQUOR_MOLAR_MASS["H2O"] * u.kg / u.mol
            self.flow_vol = Expression(expr=water / (1000 * u.kg / u.m**3))
            self.conc_mass_comp = Expression(
                self.params.component_list,
                rule=lambda b, e: b.flow_mol_comp[e] * LIQUOR_MOLAR_MASS[e] * u.kg / u.mol / b.flow_vol,
            )

    def define_state_vars(self) -> dict[str, Any]:
        return {"flow_mol_comp": self.flow_mol_comp}

    def get_material_flow_terms(self, p: str, j: str) -> Any:
        return self.flow_mol_comp[j]

    def get_material_flow_basis(self) -> Any:
        return MaterialFlowBasis.molar

    def default_material_balance_type(self) -> Any:
        return MaterialBalanceType.componentTotal

    def default_energy_balance_type(self) -> Any:
        return EnergyBalanceType.none
