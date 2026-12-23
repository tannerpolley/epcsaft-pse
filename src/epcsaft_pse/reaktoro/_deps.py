"""Keep the native geochemistry stack optional even for bridge imports."""

from typing import Any

from ..watertap import _require


def require_reaktoro() -> Any:
    try:
        _require("reaktoro_pse", "reaktoro")
        return _require("reaktoro", "reaktoro")
    except ModuleNotFoundError as error:
        if error.name == "reaktoro":
            raise ModuleNotFoundError(
                "Install epcsaft-pse[reaktoro]. reaktoro-pse also requires the "
                "conda-forge reaktoro package.", name=error.name
            ) from error
        raise
