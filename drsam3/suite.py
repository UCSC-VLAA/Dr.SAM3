"""External-benchmark model suite with provenance records.

Dr.SAM3-D and Dr.SAM3-T are the inference backends. Other methods are compared by
importing their own numeric predictions (backend "predictions"); baselines are not
re-implemented here. Dry runs inspect configuration and file availability without
importing models.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from .metrics import load_manifest, load_numeric_volume, validate_label_volume


PARAMETERS = {"img_size": 504, "threshold": 0.5, "batch_size": 8, "assembly_mode": "confidence",
              "voting": None, "voting_cap": 320, "modality_prefix": True}
# voting: cross-view label voting of Dr.SAM3-T (None = on for the tracker, off for the detector);
# modality_prefix: prepend the modality word to every prompt (the paper omits it on QUADRA_HC).


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _resolve(value: Any, parent: Path, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Configuration requires {field}")
    candidate = Path(value).expanduser()
    return (candidate if candidate.is_absolute() else parent / candidate).resolve()


def _environment() -> dict[str, Any]:
    versions = {}
    for package in ("numpy", "scipy", "torch", "torchvision", "Pillow", "matplotlib", "huggingface-hub"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not_installed"
    details = {"python": platform.python_version(), "system": platform.system(),
               "machine": platform.machine(), "packages": versions}
    return {**details, "sha256": _json_hash(details)}


def _select_models(payload: dict[str, Any], selected: list[str] | None) -> list[dict[str, Any]]:
    models = payload.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("Models JSON requires a nonempty 'models' list")
    seen = set()
    for model in models:
        if not isinstance(model, dict):
            raise ValueError("Every model must be a JSON object")
        name = model.get("name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ValueError("Model names must be safe, unique directory names")
        if name.casefold() in seen:
            raise ValueError(f"Duplicate model name: {name}")
        if "enabled" in model and not isinstance(model["enabled"], bool):
            raise ValueError(f"enabled must be a JSON boolean for {name}")
        seen.add(name.casefold())
    requested = set(selected or [])
    unknown = requested - {model["name"] for model in models}
    if unknown:
        raise ValueError(f"Unknown model filter: {sorted(unknown)}")
    chosen = [model.copy() for model in models
              if (not requested or model["name"] in requested) and model.get("enabled", True)]
    if not chosen or (requested and requested != {model["name"] for model in chosen}):
        raise ValueError("No enabled models selected; disabled examples must be configured and enabled first")
    for model in chosen:
        backend = model.get("backend")
        if backend not in ("detector", "tracker", "predictions"):
            raise ValueError(f"Unsupported backend for {model['name']}: {backend}")
        supplied = model.get("parameters", {})
        if not isinstance(supplied, dict) or set(supplied) - PARAMETERS.keys():
            raise ValueError(f"Unknown inference parameters for {model['name']}")
        parameters = {**PARAMETERS, **supplied}
        if (not isinstance(parameters["img_size"], int) or parameters["img_size"] <= 0
                or not isinstance(parameters["batch_size"], int) or parameters["batch_size"] <= 0
                or not isinstance(parameters["threshold"], (int, float))
                or not 0 <= parameters["threshold"] <= 1
                or parameters["assembly_mode"] not in ("confidence", "overwrite")
                or not (parameters["voting"] is None or isinstance(parameters["voting"], bool))
                or (parameters["voting"] is True and backend != "tracker")
                or not isinstance(parameters["voting_cap"], int) or isinstance(parameters["voting_cap"], bool)
                or parameters["voting_cap"] <= 0
                or not isinstance(parameters["modality_prefix"], bool)):
            raise ValueError(f"Invalid inference parameters for {model['name']}")
        model["parameters"] = parameters
        expected = model.get("checkpoint_sha256", {})
        if not isinstance(expected, dict) or set(expected) - {"detector", "tracker"}:
            raise ValueError("checkpoint_sha256 must map detector/tracker to full SHA256 values")
        for digest in expected.values():
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise ValueError("Expected checkpoint digests must be full 64-character SHA256 values")
        if backend == "predictions" and not isinstance(model.get("provenance"), dict):
            raise ValueError(f"Imported predictions require a documented provenance object: {model['name']}")
        if backend == "predictions" and not model["provenance"]:
            raise ValueError(f"Imported prediction provenance must not be empty: {model['name']}")
    return chosen


def make_plan(suite, models, selected=None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a reviewable plan; checkpoint bytes and model libraries are not read."""
    suite_path, models_path = Path(suite).resolve(), Path(models).resolve()
    config, model_config = _read_json(suite_path), _read_json(models_path)
    manifest = _resolve(config.get("prepared_manifest"), suite_path.parent, "prepared_manifest")
    input_dir = _resolve(config.get("val_npz_path"), suite_path.parent, "val_npz_path")
    cases = load_manifest(manifest)
    if len({row["case_id"].casefold() for row in cases}) != len(cases):
        raise ValueError("Manifest case IDs must also be unique on case-insensitive filesystems")
    if config.get("axes") != "ZYX":
        raise ValueError("Suite must explicitly declare axes='ZYX'")
    if config.get("reset_tracker_per_volume") is not True:
        raise ValueError("Suite must declare reset_tracker_per_volume=true")
    selected_models = _select_models(model_config, selected)
    model_plans = []
    for model in selected_models:
        entry = {"name": model["name"], "backend": model["backend"],
                 "parameters": model["parameters"], "execution_status": "not_run",
                 "verification": "unverified", "files": {}}
        fields = (("predictions_dir",) if model["backend"] == "predictions" else
                  ("detector_checkpoint", "tracker_checkpoint") if model["backend"] == "tracker"
                  else ("detector_checkpoint",))
        for field in fields:
            # Missing placeholder files are reviewable in a dry run, never a successful inference.
            value = model.get(field)
            path = _resolve(value, models_path.parent, field) if value else None
            entry["files"][field] = {"name": path.name if path else None,
                                      "present": path.is_dir() if field == "predictions_dir" and path else
                                      path.is_file() if path else False,
                                      "sha256": None}
        model_plans.append(entry)
    fingerprint_data = {"suite_sha256": _sha256(suite_path), "models_sha256": _sha256(models_path),
                        "manifest_sha256": _sha256(manifest),
                        "selected_models": [model["name"] for model in selected_models]}
    plan = {"schema_version": 1,
            "dataset": config.get("dataset", "unspecified"), "n_cases": len(cases),
            "axes": "ZYX", "input_directory_present": input_dir.is_dir(),
            "reference_kind": config.get("reference_kind", "unspecified"),
            "bootstrap_unit": config.get("bootstrap_unit", "unspecified"),
            "reset_tracker_per_volume": True, "dry_run": True, "executed": False,
            "models": model_plans, "configuration_hashes": fingerprint_data,
            "fingerprint": _json_hash(fingerprint_data)}
    context = {"suite_path": suite_path, "models_path": models_path, "config": config,
               "manifest": manifest, "input_dir": input_dir, "cases": cases,
               "models": selected_models}
    return plan, context


def _reserve_output(output: Path, plan: dict[str, Any]) -> None:
    if output.exists():
        entries = list(output.iterdir())
        if entries:
            if len(entries) != 1 or entries[0].name != "suite_plan.json":
                raise FileExistsError("Output directory contains run artifacts; choose a new output directory")
            previous = _read_json(entries[0])
            if not previous.get("dry_run") or previous.get("fingerprint") != plan["fingerprint"]:
                raise FileExistsError("Output directory contains a different or already executed plan")
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / "suite_plan.json", plan)


def _data_provenance(context: dict[str, Any]) -> list[dict[str, Any]]:
    input_dir, parent = context["input_dir"], context["manifest"].parent
    if not input_dir.is_dir():
        raise FileNotFoundError("Prepared inference input directory is missing")
    records, listed_inputs = [], set()
    for row in context["cases"]:
        record = {field: row.get(field, "") for field in
                  ("case_id", "subject_id", "sequence_id", "session", "modality", "reference_kind")}
        for field in ("image_path", "label_path"):
            path = _resolve(row.get(field), parent, field)
            if field == "image_path":
                if not path.is_relative_to(input_dir):
                    raise ValueError("Every image_path must be inside the declared inference input directory")
                # Inference names each output after its input stem and scoring looks up
                # <case_id>.npz, so a mismatch would only surface after the GPU run.
                if path.stem != row["case_id"]:
                    raise ValueError(f"image_path stem {path.stem!r} must equal case_id {row['case_id']!r}")
                listed_inputs.add(path)
            elif path.is_relative_to(input_dir):
                raise ValueError("Reference label_path must be outside the inference input directory")
            if not path.is_file():
                raise FileNotFoundError(f"Missing {field} for case {row['case_id']}")
            if field == "image_path":
                with np.load(path, allow_pickle=False) as archive:
                    forbidden = {"gts", "gt", "masks", "segs", "labels", "label"} & set(archive.files)
                    if forbidden:
                        raise ValueError(f"Inference input contains forbidden reference fields: {sorted(forbidden)}")
            record[field] = {"name": path.name, "sha256": _sha256(path)}
        records.append(record)
    discovered = {path.resolve() for path in input_dir.rglob("*.npz")}
    if discovered != listed_inputs:
        raise ValueError("Inference NPZ inputs must exactly match manifest image_path entries")
    return records


def _checkpoint_provenance(model, parent: Path, hash_cache: dict[Path, str]):
    records, resolved = {}, {}
    roles = ("detector", "tracker") if model["backend"] == "tracker" else ("detector",)
    for role in roles:
        field = f"{role}_checkpoint"
        value = model.get(field)
        path = _resolve(value, parent, field) if value else None
        expected = model.get("checkpoint_sha256", {}).get(role)
        if path is None or not path.is_file():
            records[role] = {"name": path.name if path else None, "sha256": None,
                             "expected_sha256": expected, "verification": "missing"}
            continue
        if path not in hash_cache:
            hash_cache[path] = _sha256(path)
        digest = hash_cache[path]
        records[role] = {"name": path.name, "sha256": digest, "expected_sha256": expected,
                         "verification": ("matched_expected" if digest == expected.lower() else "mismatch")
                         if expected else "recorded_not_preverified"}
        resolved[field] = str(path)
    return records, resolved


def _import_predictions(source: Path, destination: Path, cases):
    if not source.is_dir():
        raise FileNotFoundError("Imported prediction directory is missing")
    filenames = {f"{row['case_id']}.npz" for row in cases}
    found: dict[str, Path] = {}
    for path in sorted(source.rglob("*.npz")):
        if path.name not in filenames:
            raise ValueError(f"Unlisted NPZ in prediction directory: {path.name}")
        if path.name in found:
            raise ValueError(f"Ambiguous duplicate prediction filename: {path.name}")
        found[path.name] = path
    destination.mkdir(parents=True)
    records = []
    for row in cases:
        name = f"{row['case_id']}.npz"
        path = found.get(name)
        if path is None:
            records.append({"case_id": row["case_id"], "status": "missing_prediction", "sha256": None})
            continue
        labels = validate_label_volume(load_numeric_volume(path, ("segs",)), "prediction")
        del labels
        with np.load(path, allow_pickle=False) as archive:
            if archive.files != ["segs"]:
                raise ValueError(f"Prediction {name} must contain only the 'segs' label array")
        digest = _sha256(path)
        shutil.copyfile(path, destination / name)
        records.append({"case_id": row["case_id"], "status": "imported", "sha256": digest})
    return records


def run_suite(suite, models, output_dir, selected=None, dry_run=False, predictor=None):
    """Run selected models serially; failures are recorded and yield exit_code=2.

    The optional predictor hook supports CPU integration tests. Its public call
    receives only image inputs and local checkpoints, never label paths or masks.
    Existing run artifacts are never reused or silently overwritten.
    """
    plan, context = make_plan(suite, models, selected)
    output = Path(output_dir).resolve()
    _reserve_output(output, plan)
    if dry_run:
        return {"dry_run": True, "executed": False, "exit_code": 0, "plan": plan}
    plan.update(dry_run=False, executed=True)
    _write_json(output / "suite_plan.json", plan)
    protocol_fields = ("dataset", "axes", "spacing_unit", "surface_tolerance",
                       "surface_tolerance_unit", "bootstrap_unit", "reference_kind",
                       "reset_tracker_per_volume", "protocol_notes", "audit_warnings")
    protocol_manifest = {key: context["config"].get(key) for key in protocol_fields}
    protocol_manifest.update(schema_version=1,
                             selected_models=[model["name"] for model in context["models"]],
                             manifest_sha256=plan["configuration_hashes"]["manifest_sha256"])
    _write_json(output / "protocol_manifest.json", protocol_manifest)
    provenance = {"schema_version": 1,
                  "environment": _environment(), "configuration_hashes": plan["configuration_hashes"],
                  "dataset": plan["dataset"], "reference_kind": plan["reference_kind"],
                  "models": [], "data": []}
    result = {"schema_version": 1, "dry_run": False, "executed": True,
              "dataset": plan["dataset"], "complete": False, "models": [], "exit_code": 2}
    hash_cache: dict[Path, str] = {}
    try:
        provenance["data"] = _data_provenance(context)
        for model in context["models"]:
            model_dir = output / "models" / model["name"]
            model_dir.mkdir(parents=True)
            model_record = {"name": model["name"], "backend": model["backend"],
                            "parameters": model["parameters"], "declared_provenance": model.get("provenance", {}),
                            "status": "failed", "checkpoints": {}}
            model_result = {"name": model["name"], "status": "failed", "errors": [],
                            "predictions": str(Path("models") / model["name"] / "predictions"),
                            "reports": str(Path("models") / model["name"] / "reports")}
            predictions = model_dir / "predictions"
            try:
                if model["backend"] == "predictions":
                    source = _resolve(model.get("predictions_dir"), context["models_path"].parent, "predictions_dir")
                    model_record["prediction_files"] = _import_predictions(source, predictions, context["cases"])
                    model_record["verification"] = "supplied_predictions_not_independently_regenerated"
                else:
                    checkpoints, resolved = _checkpoint_provenance(model, context["models_path"].parent, hash_cache)
                    model_record["checkpoints"] = checkpoints
                    failed_checkpoints = {role: item["verification"] for role, item in checkpoints.items()
                                          if item["verification"] in ("missing", "mismatch")}
                    if failed_checkpoints:
                        raise ValueError(f"Local checkpoint verification failed: {failed_checkpoints}")
                    if predictor is None:
                        from .inference import predict_directory
                        inference = predict_directory
                    else:
                        inference = predictor
                    inference(backend=model["backend"], input_dir=context["input_dir"],
                              output_dir=predictions, score_dir=model_dir / "scores",
                              **resolved, **model["parameters"])
                    expected_files = {f"{row['case_id']}.npz" for row in context["cases"]}
                    if any(path.parent != predictions or path.name not in expected_files
                           for path in predictions.rglob("*.npz")):
                        raise ValueError("Inference produced unlisted or nested prediction NPZ files")
                    model_record["prediction_files"] = [
                        {"case_id": row["case_id"], "sha256": _sha256(predictions / f"{row['case_id']}.npz")}
                        for row in context["cases"] if (predictions / f"{row['case_id']}.npz").is_file()
                    ]
                from scripts.analysis.score_external import (CLASS_FIELDS, FIELDS, _write_csv, aggregate_cases,
                                                             aggregate_classes, score_cases)
                class_rows = []
                rows = score_cases(context["manifest"], predictions, model["name"], class_rows=class_rows)
                report_dir = model_dir / "reports"
                report_dir.mkdir()
                _write_csv(report_dir / "per_case.csv", rows, FIELDS)
                _write_csv(report_dir / "aggregate.csv", aggregate_cases(rows))
                if class_rows:
                    _write_csv(report_dir / "per_class.csv", class_rows, CLASS_FIELDS)
                    _write_csv(report_dir / "class_aggregate.csv", aggregate_classes(class_rows))
                unscored = [row for row in rows if not row["scored"]]
                model_result.update(n_cases=len(rows), n_scored=len(rows) - len(unscored))
                if unscored:
                    model_result["errors"] = [{"case_id": row["case_id"], "status": row["status"],
                                               "error": row["error"]} for row in unscored]
                else:
                    model_result["status"] = model_record["status"] = "complete"
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError) as error:
                model_result["errors"].append({"status": "execution_error", "error": str(error)})
                model_record["error"] = str(error)
            finally:
                provenance["models"].append(model_record)
                result["models"].append(model_result)
                _write_json(model_dir / "provenance.json", model_record)
                _write_json(model_dir / "result.json", model_result)
        result["complete"] = all(model["status"] == "complete" for model in result["models"])
        result["exit_code"] = 0 if result["complete"] else 2
    except (OSError, ValueError, TypeError, KeyError) as error:
        result["suite_error"] = str(error)
    finally:
        _write_json(output / "provenance.json", provenance)
        _write_json(output / "result.json", result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", action="append", help="Filter model name; repeat for multiple models")
    parser.add_argument("--dry-run", action="store_true", help="Write an unverified plan without importing models")
    args = parser.parse_args(argv)
    try:
        result = run_suite(args.suite, args.models, args.output_dir, args.model, args.dry_run)
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    if args.dry_run:
        summary = {"status": "planned_unverified", "executed": False,
                   "n_cases": result["plan"]["n_cases"],
                   "models": [model["name"] for model in result["plan"]["models"]]}
    else:
        summary = {key: result[key] for key in ("executed", "complete", "models", "exit_code")}
        if "suite_error" in result:
            summary["suite_error"] = result["suite_error"]
    print(json.dumps(summary, ensure_ascii=False))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
