"""Run a documented stage from the organized submission."""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import project_config as config

STAGES = {
    "import-data": "src/data/import_raw.py",
    "clean-initial": "src/data/clean_data.py",
    "clean-final": "src/data/clean_v2.py",
    "baselines": "src/baselines/experiment_v3.py",
    "spatial": "src/spatial/spatial_trial_v1.py",
    "temporal": "src/temporal/spatial_trial_v2.py",
    "neighborhoods": "src/neighborhoods/compare.py",
    "historical-prices": "src/neighborhoods/premium_trial.py",
    "verify-baselines": "src/evaluation/verify_experiment.py",
    "diagnostics": "src/evaluation/round1_diagnostics.py",
    "catalog": "src/inference/prepare_property_estimator.py",
    "dashboard": "src/dashboard/server.py",
}


def copy_missing(source, destination):
    """Stage only missing artifacts, preserving an existing working copy."""
    if source.is_dir():
        for file in source.rglob("*"):
            if file.is_file() and file.suffix not in {".pyc"}:
                copy_missing(file, destination / file.relative_to(source))
    elif source.is_file() and not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def prepare(source, raw_only):
    """Copy explicitly selected local artifacts into the submission workspace."""
    source = source.resolve(strict=True)
    root = config.DATA_ROOT
    if source == root or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("Choose a source project outside the submission workspace.")
    raw = source / "数据" / "苏州市副本.xlsx"
    if not raw.is_file():
        raise FileNotFoundError("The source project must contain 数据/苏州市副本.xlsx.")
    copy_missing(raw, root / "数据" / raw.name)
    if not raw_only:
        clean = source / "database" / "housing.db"
        if not clean.exists():
            clean = source / "数据" / "housing.db"
        if not clean.is_file():
            raise FileNotFoundError("The source project has no cleaned housing.db.")
        copy_missing(clean, root / "database" / "housing.db")
        for name in ("experiment_20261014_v3", "dashboard_iterations_20261014",
                     "property_estimator", "price_range_models"):
            copy_missing(source / "outputs" / name, root / "outputs" / name)
        db = root / "outputs" / "experiment_20261014_v3" / "experiment.db"
        if db.exists():
            import hashlib
            with db.open("rb") as stream:
                fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
            settings = root / "配置" / "bundle_settings.json"
            settings.parent.mkdir(parents=True, exist_ok=True)
            settings.write_text(json.dumps({"database_sha256": fingerprint}), encoding="utf-8")
            pointer = {"run_id": "experiment_20261014_v3", "database": str(db),
                       "output_dir": str(db.parent)}
            (root / "latest_experiment.json").write_text(json.dumps(pointer), encoding="utf-8")
    print(f"Workspace prepared at {config.WORKSPACE}")


def check():
    """Compile sources, audit comment language, and exercise pipeline invariants."""
    import ast
    import re
    import tokenize
    config.activate()
    for name in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost",
                 "joblib", "statsmodels", "shap", "openpyxl"):
        module = importlib.import_module(name)
        print(name, module.__version__)
    files = list(config.PACKAGE_ROOT.rglob("*.py"))
    files = [p for p in files if "workspace" not in p.relative_to(config.PACKAGE_ROOT).parts]
    for path in files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for token in tokenize.generate_tokens(iter(source.splitlines(True)).__next__):
            if token.type == tokenize.COMMENT and re.search(r"[\u4e00-\u9fff]", token.string):
                raise AssertionError(f"Non-English comment in {path}:{token.start[0]}")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node) or ""
                if re.search(r"[\u4e00-\u9fff]", doc):
                    raise AssertionError(f"Non-English docstring in {path}")
    import experiment_v3
    print("Pipeline checks:", experiment_v3.self_check())
    print(f"Checked {len(files)} Python source files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["check", "prepare", *STAGES])
    parser.add_argument("--source-project", type=Path)
    parser.add_argument("--raw-only", action="store_true")
    arguments = sys.argv[1:]
    stage_help = bool(arguments and arguments[0] in STAGES and "--help" in arguments)
    if stage_help:
        arguments = [value for value in arguments if value != "--help"]
    args, forwarded = parser.parse_known_args(arguments)
    if stage_help:
        forwarded.append("--help")
    if args.stage == "check":
        return check()
    if args.stage == "prepare":
        if args.source_project is None:
            parser.error("prepare requires --source-project")
        return prepare(args.source_project, args.raw_only)
    config.activate()
    stage = args.stage
    if stage == "baselines" and "--output" not in forwarded and "--check" not in forwarded:
        forwarded += ["--output", str(config.DATA_ROOT / "outputs" / "experiment_20261014_v3")]
    if stage in ("dashboard", "diagnostics") and "--root" not in forwarded:
        forwarded += ["--root", str(config.DATA_ROOT)]
    if stage == "diagnostics" and "--out" not in forwarded:
        forwarded += ["--out", str(config.DATA_ROOT / "outputs" / "dashboard_iterations_20261014")]
    env = os.environ.copy()
    env["SUZHOU_WORKSPACE"] = str(config.WORKSPACE)
    env["PYTHONPATH"] = os.pathsep.join([str(config.PACKAGE_ROOT), *sys.path])
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run([sys.executable, "-B", str(config.PACKAGE_ROOT / STAGES[stage]),
                             *forwarded], env=env, check=False)
    if result.returncode == 0 and stage == "baselines" and "--check" not in forwarded and not stage_help:
        import hashlib
        database = config.DATA_ROOT / "outputs" / "experiment_20261014_v3" / "experiment.db"
        if database.is_file():
            with database.open("rb") as stream:
                fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
            settings = config.DATA_ROOT / "配置" / "bundle_settings.json"
            settings.parent.mkdir(parents=True, exist_ok=True)
            settings.write_text(json.dumps({"database_sha256": fingerprint}), encoding="utf-8")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
