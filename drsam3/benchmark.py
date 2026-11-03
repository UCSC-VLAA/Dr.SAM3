"""Serial, synchronized inference-latency measurements for Dr.SAM3-D/T.

Each measurement covers one case from input reading to written prediction
(including file I/O); model loading and warm-up runs are excluded. Torch and the
model adapters are imported only when a real run is requested.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable
import uuid as uuid_module

import numpy as np

from .io import load_prediction_input


MEMORY_FIELDS = ("allocated_bytes", "reserved_bytes", "peak_allocated_bytes", "peak_reserved_bytes")
RAW_FIELDS = (
    "case_id", "repeat", "runtime_sec", "steady_allocated_before_bytes",
    "steady_reserved_before_bytes", "steady_allocated_bytes", "steady_reserved_bytes",
    "peak_allocated_bytes", "peak_reserved_bytes", "incremental_peak_allocated_bytes",
    "shape_z", "shape_y", "shape_x", "prompt_count", "instance_label", "input_sha256",
)
TIMING_BOUNDARY = {
    "name": "serial_case_inference_with_warm_filesystem_cache",
    "included": ["cleanup of the previous benchmark-owned prediction", "NPZ image/prompt read", "image preprocessing", "GPU/CPU inference",
                 "semantic/instance assembly", "compressed prediction NPZ write",
                 "CUDA synchronization after inference"],
    "excluded": ["checkpoint/input hashing", "preflight input validation", "model construction/checkpoint loading",
                 "warmup iterations", "summary/report serialization"],
    "notes": [
        "Preflight hashing/validation and warmups can populate filesystem caches; this is not cold-storage latency.",
        "Detector and tracker use the same read-through-write boundary, but their preprocessing and model algorithms differ.",
        "CUDA memory reports the PyTorch allocator on the sole visible GPU, not total device/driver memory.",
        "Model parameters remain resident in the measured allocator baseline; construction peaks are excluded.",
        "This benchmark does not measure training time or training memory.",
    ],
}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _memory(values: dict[str, Any]) -> dict[str, int]:
    output = {}
    for field in MEMORY_FIELDS:
        value = values.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise RuntimeError(f"Memory measurement {field} must be a nonnegative integer")
        output[field] = value
    return output


def measurable_step(
    call: Callable[[], Any], synchronize: Callable[[], None],
    reset_peak: Callable[[], None], memory_stats: Callable[[], dict[str, int]],
    timer: Callable[[], float] = time.perf_counter,
) -> dict[str, float | int]:
    """Measure one call with explicit device hooks (also testable without CUDA)."""
    synchronize()
    reset_peak()
    before = _memory(memory_stats())
    started = timer()
    call()
    synchronize()
    elapsed = timer() - started
    after = _memory(memory_stats())
    if not math.isfinite(elapsed) or elapsed < 0:
        raise RuntimeError("Timer returned a nonfinite or negative duration")
    if after["peak_allocated_bytes"] < max(before["allocated_bytes"], after["allocated_bytes"]):
        raise RuntimeError("Peak allocated memory is lower than the measured steady allocation")
    if after["peak_reserved_bytes"] < max(before["reserved_bytes"], after["reserved_bytes"]):
        raise RuntimeError("Peak reserved memory is lower than the measured steady reservation")
    return {
        "runtime_sec": elapsed,
        "steady_allocated_before_bytes": before["allocated_bytes"],
        "steady_reserved_before_bytes": before["reserved_bytes"],
        "steady_allocated_bytes": after["allocated_bytes"],
        "steady_reserved_bytes": after["reserved_bytes"],
        "peak_allocated_bytes": after["peak_allocated_bytes"],
        "peak_reserved_bytes": after["peak_reserved_bytes"],
        "incremental_peak_allocated_bytes": after["peak_allocated_bytes"] - before["allocated_bytes"],
    }


def run_measurements(
    call: Callable[[], Any], *, warmups: int, repeats: int,
    synchronize: Callable[[], None], reset_peak: Callable[[], None],
    memory_stats: Callable[[], dict[str, int]], timer: Callable[[], float] = time.perf_counter,
    on_measurement: Callable[[int, dict[str, float | int]], None] | None = None,
) -> list[dict[str, float | int]]:
    """Warm each case, then measure serial repeats; reset peak after warmup."""
    if isinstance(warmups, bool) or not isinstance(warmups, int) or warmups < 0:
        raise ValueError("warmups must be a nonnegative integer")
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    for _ in range(warmups):
        synchronize()
        call()
        synchronize()
    rows = []
    for repeat in range(1, repeats + 1):
        result = measurable_step(call, synchronize, reset_peak, memory_stats, timer)
        rows.append(result)
        if on_measurement is not None:
            on_measurement(repeat, result)
    return rows


def parse_nvidia_smi(text: str) -> list[dict[str, Any]]:
    """Parse exactly the UUID/utilization/memory.used query, refusing N/A data."""
    rows = []
    for record in csv.reader(text.splitlines()):
        if not record:
            continue
        if len(record) != 3:
            raise RuntimeError("nvidia-smi returned an unexpected measurement format")
        uuid, utilization, memory = (item.strip() for item in record)
        try:
            utilization, memory = float(utilization), float(memory)
        except ValueError:
            raise RuntimeError("nvidia-smi utilization/memory measurement is unavailable or nonnumeric") from None
        if not uuid.startswith(("GPU-", "MIG-")) or not (math.isfinite(utilization) and 0 <= utilization <= 100) or not math.isfinite(memory) or memory < 0:
            raise RuntimeError("nvidia-smi returned an invalid UUID/utilization/memory measurement")
        rows.append({"gpu_uuid": uuid, "utilization_percent": utilization, "memory_used_mib": memory})
    if not rows:
        raise RuntimeError("nvidia-smi returned no GPU measurements")
    return rows


def require_idle_gpu(
    rows: list[dict[str, Any]], gpu_uuid: str | None, *,
    utilization_max: float, memory_max_mib: float,
) -> dict[str, Any]:
    """Check the selected GPU; never substitute an unrelated idle device."""
    selected = [row for row in rows if row["gpu_uuid"] == gpu_uuid] if gpu_uuid else rows if len(rows) == 1 else []
    if len(selected) != 1:
        raise RuntimeError("Cannot map the visible CUDA GPU to one nvidia-smi UUID; use CUDA_VISIBLE_DEVICES=<GPU-UUID> for an unambiguous idle gate")
    measurement = selected[0]
    if measurement["utilization_percent"] > utilization_max or measurement["memory_used_mib"] > memory_max_mib:
        raise RuntimeError(f"GPU idle gate failed: utilization={measurement['utilization_percent']}%, memory={measurement['memory_used_mib']} MiB")
    return measurement


def _gpu_uuid(properties: Any) -> str | None:
    value = getattr(properties, "uuid", None)
    if value is not None:
        if isinstance(value, bytes) and len(value) == 16:
            return "GPU-" + str(uuid_module.UUID(bytes=value))
        value = str(value)
        if value.startswith(("GPU-", "MIG-")):
            return value
        try:
            return "GPU-" + str(uuid_module.UUID(value))
        except ValueError:
            pass
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(visible) == 1 and visible[0].strip().startswith(("GPU-", "MIG-")):
        return visible[0].strip()
    return None


def _versions() -> dict[str, str | None]:
    result = {}
    for name in ("numpy", "scipy", "Pillow", "torch", "torchvision", "transformers"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def _parameter_dtypes(pipeline: Any) -> list[str]:
    candidates = [getattr(pipeline, "model", None), getattr(getattr(pipeline, "processor", None), "model", None)]
    candidates += [getattr(candidate, "model", None) for candidate in list(candidates) if candidate is not None]
    dtypes = set()
    for candidate in candidates:
        if callable(getattr(candidate, "parameters", None)):
            dtypes.update(str(parameter.dtype) for parameter in candidate.parameters())
    return sorted(dtypes)


def _case_call(backend: str, pipeline: Any, input_path: Path, output_path: Path,
               assembly_mode: str) -> Callable[[], None]:
    if backend == "detector":
        from scripts.cvpr_3d_eval.predict_submission import predict_case

        inference_call = lambda: predict_case(pipeline, input_path, output_path, {}, {}, {}, assembly_mode)
    else:
        def inference_call() -> None:
            from .inference import _tracker_prediction
            from .io import prediction_dtype

            volume, prompts, _ = load_prediction_input(input_path)
            segmentation = _tracker_prediction(pipeline, volume, prompts, assembly_mode, case_id=input_path.stem)
            np.savez_compressed(output_path, segs=segmentation.astype(prediction_dtype(segmentation)))

    previous_identity = None

    def identity() -> tuple[int, int, int, int]:
        metadata = output_path.stat()
        return metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns

    def measured_call() -> None:
        nonlocal previous_identity
        if output_path.is_symlink():
            raise FileExistsError("Benchmark prediction path must not be a symlink")
        if output_path.exists():
            if previous_identity is None or not output_path.is_file() or identity() != previous_identity:
                raise FileExistsError("Refusing to replace a prediction not owned by this benchmark call")
            output_path.unlink()
        previous_identity = None
        inference_call()
        if output_path.is_symlink() or not output_path.is_file():
            raise RuntimeError("Inference did not publish a regular prediction file")
        previous_identity = identity()

    return measured_call


def _validate_settings(backend: str, warmups: int, repeats: int, img_size: int,
                       batch_size: int, threshold: float, assembly_mode: str,
                       idle_utilization_max: float, idle_memory_max_mib: float) -> None:
    if backend not in ("detector", "tracker"):
        raise ValueError("backend must be detector or tracker")
    for field, value, minimum in (("warmups", warmups, 0), ("repeats", repeats, 1), ("img_size", img_size, 1), ("batch_size", batch_size, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{field} must be an integer >= {minimum}")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must lie between 0 and 1")
    if backend == "tracker" and threshold != 0.5:
        raise ValueError("The tracker uses a fixed detection threshold of 0.5")
    if assembly_mode not in ("confidence", "overwrite"):
        raise ValueError("assembly_mode must be confidence or overwrite")
    if not math.isfinite(idle_utilization_max) or not 0 <= idle_utilization_max <= 100:
        raise ValueError("idle_utilization_max must lie between 0 and 100")
    if not math.isfinite(idle_memory_max_mib) or idle_memory_max_mib < 0:
        raise ValueError("idle_memory_max_mib must be finite and nonnegative")


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cases = []
    for case_id in dict.fromkeys(row["case_id"] for row in rows):
        selected = [row for row in rows if row["case_id"] == case_id]
        durations = [row["runtime_sec"] for row in selected]
        cases.append({
            "case_id": case_id, "measured_repeats": len(selected),
            "mean_runtime_sec": statistics.mean(durations),
            "median_runtime_sec": statistics.median(durations),
            "sample_std_runtime_sec": statistics.stdev(durations) if len(durations) > 1 else None,
            "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in selected),
            "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in selected),
        })
    return {
        "status": "completed",
        "case_count": len(cases), "measurement_count": len(rows), "cases": cases,
        "mean_case_runtime_sec": statistics.mean(case["mean_runtime_sec"] for case in cases),
        "sum_case_mean_runtime_sec": sum(case["mean_runtime_sec"] for case in cases),
        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
        "peak_reserved_bytes": max(row["peak_reserved_bytes"] for row in rows),
    }


def benchmark_inference(
    backend: str, input_dir: str | Path, output_dir: str | Path,
    detector_checkpoint: str | Path, tracker_checkpoint: str | Path | None = None,
    *, warmups: int = 2, repeats: int = 3, img_size: int = 504, batch_size: int = 8,
    threshold: float = 0.5, assembly_mode: str = "confidence", dry_run: bool = False,
    require_idle: bool = False, idle_utilization_max: float = 10,
    idle_memory_max_mib: float = 2048,
) -> dict[str, Any]:
    """Validate a plan or measure serial CUDA inference with checkpoint/input hashes."""
    _validate_settings(backend, warmups, repeats, img_size, batch_size, threshold, assembly_mode,
                       idle_utilization_max, idle_memory_max_mib)
    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).absolute()
    if output_dir.is_symlink():
        raise ValueError("Benchmark output must not be a symlink")
    output_dir = output_dir.resolve()
    if output_dir == input_dir or input_dir.is_relative_to(output_dir) or output_dir.is_relative_to(input_dir):
        raise ValueError("Benchmark output and input directories must be separate, nonnested paths")
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise ValueError("Benchmark output directory must be new or empty")
    checkpoints = {}
    for role, value in (("detector", detector_checkpoint), ("tracker", tracker_checkpoint)):
        if value is None and role == "tracker" and backend == "detector":
            continue
        if not value or not Path(value).is_file():
            raise ValueError(f"A local {role} checkpoint is required")
        checkpoint = Path(value).resolve()
        if checkpoint.is_relative_to(output_dir):
            raise ValueError("Checkpoint must be outside the benchmark output")
        checkpoints[role] = {"path": str(checkpoint), "sha256": _hash(checkpoint)}
    inputs = sorted(input_dir.rglob("*.npz"))
    if not inputs or len({path.name.casefold() for path in inputs}) != len(inputs):
        raise ValueError("input_dir must contain uniquely named numeric NPZ cases")
    cases = []
    for path in inputs:
        with np.load(path, allow_pickle=False) as archive:
            allowed = {"imgs", "spacing", "text_prompts_json", "instance_label", "affine", "spacing_unit"}
            if set(archive.files) - allowed:
                raise ValueError("Benchmark inputs may only contain image, geometry, and explicit prompt fields; keep ground truth and other arrays separate")
        volume, prompts, spacing = load_prediction_input(path)
        entries = {key: value for key, value in prompts.items() if key not in ("background", "instance_label")}
        cases.append({
            "case_id": path.stem, "path": str(path), "sha256": _hash(path),
            "shape_zyx": list(volume.shape), "spacing": spacing.tolist(),
            "prompt_count": len(entries), "resolved_prompts": prompts,
            "image_dtype": str(volume.dtype), "instance_label": int(prompts.get("instance_label", 0)),
        })
        del volume
    plan = {
        "schema_version": 1, "status": "dry_run" if dry_run else "planned",
        "backend": backend, "case_count": len(cases), "cases": cases, "checkpoints": checkpoints,
        "warmups_per_case": warmups, "measured_repeats_per_case": repeats,
        "img_size": img_size, "batch_size": batch_size,
        "batch_size_effective_scope": "detector" if backend == "detector" else "unused_by_tracker",
        "threshold": threshold, "assembly_mode": assembly_mode, "serial": True, "visible_gpu_count_required": 1,
        "timing_boundary": TIMING_BOUNDARY, "require_idle": require_idle,
        "idle_utilization_max_percent": idle_utilization_max, "idle_memory_max_mib": idle_memory_max_mib,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "plan.json", plan)
    if dry_run:
        return plan
    measured_rows = []
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Real inference benchmarking requires CUDA; --dry-run performs CPU validation only")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES before benchmarking; the tracker uses logical GPU 0")
        torch.cuda.set_device(0)
        properties = torch.cuda.get_device_properties(0)
        gpu_uuid = _gpu_uuid(properties)
        environment = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version, "platform": platform.platform(), "versions": _versions(),
            "cuda_runtime": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "device_name": properties.name, "device_total_memory_bytes": properties.total_memory,
            "device_compute_capability": [properties.major, properties.minor], "gpu_uuid": gpu_uuid,
            "visible_gpu_count": 1, "logical_device_index": 0, "idle_gate": {"requested": require_idle},
        }
        if require_idle:
            executable = shutil.which("nvidia-smi")
            if executable is None:
                raise RuntimeError("Idle gate requested but nvidia-smi is unavailable")
            result = subprocess.run([executable, "--query-gpu=uuid,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, check=True, timeout=20)
            environment["idle_gate"].update(status="passed", measurement=require_idle_gpu(
                parse_nvidia_smi(result.stdout), gpu_uuid,
                utilization_max=idle_utilization_max, memory_max_mib=idle_memory_max_mib))
        else:
            environment["idle_gate"]["status"] = "not_requested"
        _write_json(output_dir / "environment.json", environment)
        from .inference import _build_backend

        pipeline = _build_backend(backend, checkpoints["detector"]["path"],
                                  checkpoints.get("tracker", {}).get("path"), img_size, threshold, batch_size)
        environment["model_parameter_dtypes"] = _parameter_dtypes(pipeline)
        environment["model_parameter_dtypes_status"] = "observed" if environment["model_parameter_dtypes"] else "unavailable"
        environment["detector_amp_enabled"] = getattr(pipeline, "amp", None)
        environment["precision_note"] = "Parameter dtypes and adapter AMP flag are recorded; nested backend precision is not overridden."
        _write_json(output_dir / "environment.json", environment)
        predictions = output_dir / "predictions"
        predictions.mkdir()

        def memory_stats() -> dict[str, int]:
            return {
                "allocated_bytes": int(torch.cuda.memory_allocated(0)),
                "reserved_bytes": int(torch.cuda.memory_reserved(0)),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
            }

        with (output_dir / "raw.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=RAW_FIELDS)
            writer.writeheader()
            stream.flush()
            for case in cases:
                call = _case_call(backend, pipeline, Path(case["path"]), predictions / f"{case['case_id']}.npz", assembly_mode)

                def save_measurement(repeat: int, measurement: dict[str, Any]) -> None:
                    row = {**measurement, "case_id": case["case_id"], "repeat": repeat,
                           "shape_z": case["shape_zyx"][0], "shape_y": case["shape_zyx"][1], "shape_x": case["shape_zyx"][2],
                           "prompt_count": case["prompt_count"], "instance_label": case["instance_label"], "input_sha256": case["sha256"]}
                    writer.writerow(row)
                    stream.flush()
                    measured_rows.append(row)

                run_measurements(call, warmups=warmups, repeats=repeats,
                    synchronize=lambda: torch.cuda.synchronize(0), reset_peak=lambda: torch.cuda.reset_peak_memory_stats(0),
                    memory_stats=memory_stats, on_measurement=save_measurement)
        summary = _summary(measured_rows)
        _write_json(output_dir / "summary.json", summary)
        return summary
    except BaseException as error:
        _write_json(output_dir / "summary.json", {
            "status": "failed",
            "error_type": type(error).__name__, "error": str(error),
            "completed_measurements": len(measured_rows), "expected_measurements": len(cases) * repeats,
            "headline_metrics": None,
        })
        raise
