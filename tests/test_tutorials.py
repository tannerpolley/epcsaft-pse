"""Check saved tutorial outputs and replay the code against Engine HEAD."""

import importlib.util
import json
import runpy
from pathlib import Path
from typing import Any

import epcsaft.regression
import pytest

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = ROOT / "tutorials"
NOTEBOOKS = {"01_epcsaft_pse_capabilities": "T1_CHECKS", "02_parameter_regression": "T2_CHECKS"}
HEAD = importlib.util.find_spec("epcsaft.ad") is not None and hasattr(
    epcsaft.regression, "profile_likelihood"
)


def _read(nb: str) -> dict[str, Any]:
    notebook: dict[str, Any] = json.loads((TUTORIALS / f"{nb}.ipynb").read_text(encoding="utf-8"))
    return notebook


@pytest.mark.parametrize("nb", NOTEBOOKS)
def test_notebook_is_executed_and_clean(nb: str) -> None:
    notebook = _read(nb)
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] >= 5
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    ids: set[str] = set()
    count = 0
    provenance = False
    for cell in notebook["cells"]:
        cell_id = cell.get("id")
        assert isinstance(cell_id, str) and cell_id.strip() and cell_id not in ids
        ids.add(cell_id)
        if cell["cell_type"] != "code":
            continue
        count += 1
        assert cell.get("execution_count") == count
        for line in "".join(cell["source"]).splitlines():
            assert not line.lstrip().startswith(("%", "!")), cell_id
        for output in cell["outputs"]:
            assert output["output_type"] != "error", cell_id
            if output["output_type"] == "stream":
                text = "".join(output["text"])
                assert "Traceback" not in text, cell_id
                provenance |= "epcsaft source:" in text
    assert provenance


def test_readme_links_tutorials() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for nb in NOTEBOOKS:
        path = f"tutorials/{nb}.ipynb"
        assert f"]({path})" in readme
        assert (ROOT / path).is_file()


@pytest.mark.parametrize("nb", NOTEBOOKS)
@pytest.mark.xfail(
    not HEAD,
    raises=ImportError,
    strict=True,
    reason="tutorials target Engine HEAD features (epcsaft.ad, global_fit, profile_likelihood)",
)
def test_notebook_executes(nb: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    script = tmp_path / f"{nb}.py"
    code = "\n\n".join(
        f"# cell {cell['id']}\n{''.join(cell['source'])}"
        for cell in _read(nb)["cells"]
        if cell["cell_type"] == "code"
    )
    script.write_text(code, encoding="utf-8")
    monkeypatch.chdir(TUTORIALS)
    monkeypatch.syspath_prepend(str(TUTORIALS))
    monkeypatch.setenv("MPLBACKEND", "Agg")
    checks = runpy.run_path(str(script))[NOTEBOOKS[nb]]
    assert isinstance(checks, dict) and checks
    assert all(value is True for value in checks.values()), checks
