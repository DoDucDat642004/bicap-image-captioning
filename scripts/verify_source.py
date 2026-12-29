"""Compile repository sources and verify reported metrics without running training or loading checkpoints."""

import ast
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _compile_embedded_scripts(tree: ast.AST, cell_name: str) -> int:
    compiled = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "write_text" or not node.args:
            continue
        receiver = node.func.value
        if not isinstance(receiver, ast.Call) or not receiver.args:
            continue
        path_arg, content_arg = receiver.args[0], node.args[0]
        if (
            isinstance(path_arg, ast.Constant)
            and isinstance(path_arg.value, str)
            and path_arg.value.endswith(".py")
            and isinstance(content_arg, ast.Constant)
            and isinstance(content_arg.value, str)
        ):
            compile(content_arg.value, f"{cell_name}:{path_arg.value}", "exec")
            compiled += 1
    return compiled


def _verify_notebooks() -> tuple[int, int, int]:
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    if len(notebooks) != 2:
        raise AssertionError(f"Expected 2 notebooks, found {len(notebooks)}")

    cells = 0
    embedded = 0
    for notebook in notebooks:
        data = json.loads(notebook.read_text(encoding="utf-8"))
        if data.get("nbformat") != 4:
            raise AssertionError(f"{notebook.name}: expected nbformat 4")
        for index, cell in enumerate(data["cells"]):
            if cell.get("cell_type") != "code":
                continue
            if cell.get("outputs") or cell.get("execution_count") is not None:
                raise AssertionError(f"{notebook.name}:cell-{index} retains uncleaned execution outputs")
            cell_name = f"{notebook.name}:cell-{index}"
            source = "".join(cell["source"])
            compile(source, cell_name, "exec")
            cells += 1
            embedded += _compile_embedded_scripts(ast.parse(source), cell_name)
    return len(notebooks), cells, embedded


def _verify_deployment_python() -> int:
    paths = sorted(
        path
        for path in (ROOT / "deployment").rglob("*.py")
        if not any(part.startswith(".venv") or part == "__pycache__" for part in path.parts)
    )
    for path in paths:
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
    return len(paths)


def _verify_reported_metrics() -> None:
    results_dir = ROOT / "results" / "scst-v6.3"
    summary = json.loads((results_dir / "run_summary.json").read_text(encoding="utf-8"))
    history = json.loads((results_dir / "history.json").read_text(encoding="utf-8"))

    if not (summary["training_complete"] and summary["final_test_complete"]):
        raise AssertionError("Incomplete training or final test status in run_summary.json")
    if not (summary["last_shard"] == len(history) == 48 and summary["best_shard"] == 48):
        raise AssertionError("Unexpected shard counts in run_summary.json or history.json")

    for path in sorted(results_dir.glob("*metrics.json")):
        metrics = json.loads(path.read_text(encoding="utf-8"))
        en_cider = metrics["en"]["CIDEr"]
        vi_cider = metrics["vi"]["CIDEr"]
        if not math.isclose(metrics["harmonic"], 2 * en_cider * vi_cider / (en_cider + vi_cider)):
            raise AssertionError(f"Harmonic CIDEr mismatch in {path.name}")

    best = json.loads((results_dir / "val_08_metrics.json").read_text(encoding="utf-8"))
    if not math.isclose(best["harmonic"], summary["best_score"]):
        raise AssertionError("Best validation score mismatch between val_08_metrics.json and run_summary.json")


def verify() -> None:
    notebook_count, cell_count, embedded_count = _verify_notebooks()
    py_count = _verify_deployment_python()
    _verify_reported_metrics()
    print(
        f"PASS: {notebook_count} notebooks, {cell_count} code cells, "
        f"{embedded_count} embedded scripts, {py_count} deployment Python files; "
        "reported metrics consistent."
    )


if __name__ == "__main__":
    verify()
