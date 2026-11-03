"""Local dependency and checkpoint-integrity checks without loading a model.

A passing check covers only the requested local prerequisites (packages,
checkpoint hashes, GPU). No network access or credential inspection is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.resources
import importlib.util
import json
import platform
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

CPU_DEPENDENCIES = (("numpy", "numpy"), ("scipy", "scipy"), ("PIL", "Pillow"))
# Locate top-level modules without importing PyTorch, SAM3, or model builders.
# Actual model import/kernel compatibility remains a separate inference check.
INFERENCE_DEPENDENCIES = (
    ("sam3", "drsam3"),
    ("torch", "torch"), ("torchvision", "torchvision"),
    ("matplotlib", "matplotlib"), ("skimage", "scikit-image"),
    ("cv2", "opencv-python"), ("tqdm", "tqdm"),
    ("pycocotools", "pycocotools"), ("cc3d", "connected-components-3d"),
    ("hydra", "hydra-core"), ("omegaconf", "omegaconf"),
    ("iopath", "iopath"), ("fvcore", "fvcore"), ("einops", "einops"),
    ("timm", "timm"), ("triton", "triton"),
    ("torchmetrics", "torchmetrics"), ("huggingface_hub", "huggingface_hub"),
    ("regex", "regex"), ("ftfy", "ftfy"), ("psutil", "psutil"),
    ("typing_extensions", "typing_extensions"), ("tensordict", "tensordict"),
)
REQUIRED_INFERENCE_ROLES = ("detector", "tracker")
_ROLE = re.compile(r"[a-z][a-z0-9_-]{0,63}\Z")
_SHA256 = re.compile(r"[a-fA-F0-9]{64}\Z")
_VERSION = re.compile(r"[A-Za-z0-9.+_-]{1,80}\Z")


@dataclass(frozen=True)
class CheckpointSpec:
    role: str
    path: Path
    sha256: str | None = None


def _validate_spec(spec: CheckpointSpec) -> None:
    if not isinstance(spec.role, str) or not _ROLE.fullmatch(spec.role):
        raise ValueError("checkpoint role must be a lowercase identifier (maximum 64 characters)")
    if spec.sha256 is not None and (not isinstance(spec.sha256, str) or not _SHA256.fullmatch(spec.sha256)):
        raise ValueError(f"checkpoint {spec.role}: expected SHA256 must contain exactly 64 hexadecimal digits")


def load_checkpoint_manifest(path: str | Path) -> list[CheckpointSpec]:
    """Read {'checkpoints': [{'role', 'path', 'sha256'}]} without reading credentials.

    Relative checkpoint paths resolve against the manifest directory. A missing
    hash is allowed as input, but its checkpoint cannot pass integrity checks.
    """
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("checkpoint manifest could not be read as UTF-8 JSON") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("checkpoints"), list):
        raise ValueError("checkpoint manifest requires a checkpoints list")
    specs: list[CheckpointSpec] = []
    roles: set[str] = set()
    for entry in payload["checkpoints"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not entry["path"]:
            raise ValueError("each checkpoint requires a role and nonempty path")
        path_value = Path(entry["path"]).expanduser()
        spec = CheckpointSpec(entry.get("role"), path_value if path_value.is_absolute() else source.parent / path_value,
                              entry.get("sha256"))
        _validate_spec(spec)
        if spec.role in roles:
            raise ValueError(f"duplicate checkpoint role: {spec.role}")
        roles.add(spec.role)
        specs.append(spec)
    return specs


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> tuple[str, int]:
    """Hash a file in bounded chunks; never deserialize a checkpoint."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def check_checkpoint(spec: CheckpointSpec) -> dict[str, Any]:
    """Return integrity status by role only, omitting local file names and paths."""
    _validate_spec(spec)
    expected = spec.sha256.lower() if spec.sha256 is not None else None
    report: dict[str, Any] = {"role": spec.role, "status": "missing", "expected_sha256": expected,
                              "actual_sha256": None, "size_bytes": None}
    path = Path(spec.path)
    try:
        if not path.exists():
            return report
        if not path.is_file():
            report["status"] = "not_a_file"
            return report
        before = path.stat()
        actual, size = sha256_file(path)
        after = path.stat()
    except OSError:
        report["status"] = "unreadable"
        return report
    report.update(actual_sha256=actual, size_bytes=size)
    identity = lambda item: (item.st_dev, item.st_ino, item.st_size, item.st_mtime_ns)
    if identity(before) != identity(after) or size != after.st_size:
        report["status"] = "changed_during_hash"
    elif not size:
        report["status"] = "empty_file"
    elif expected is None:
        report["status"] = "unverified_no_expected_hash"
    elif actual != expected:
        report["status"] = "hash_mismatch"
    else:
        report["status"] = "verified"
    return report


def _version(value: Any) -> str:
    return value if isinstance(value, str) and _VERSION.fullmatch(value) else "unknown"


def _dependency_report(module_name: str, distribution: str, *, import_check: bool) -> dict[str, Any]:
    report = {"module": module_name, "distribution": distribution, "version": "unknown",
              "check": "import" if import_check else "module_presence", "status": "missing"}
    try:
        report["version"] = _version(importlib.metadata.version(distribution))
    except importlib.metadata.PackageNotFoundError:
        pass
    try:
        if import_check:
            importlib.import_module(module_name)
            report["status"] = "imported"
        elif importlib.util.find_spec(module_name) is not None:
            report["status"] = "located"
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        report["status"] = "import_error" if import_check else "lookup_error"
        report["error_type"] = type(error).__name__
    return report


def _gpu_report() -> dict[str, Any]:
    """Import PyTorch and query CUDA only after an explicit --gpu request."""
    report: dict[str, Any] = {"requested": True, "status": "unavailable", "device_count": 0,
                              "torch_version": None, "cuda_version": None, "devices": []}
    try:
        torch = importlib.import_module("torch")
        report["torch_version"] = _version(torch.__version__)
        report["cuda_version"] = _version(torch.version.cuda) if torch.version.cuda else None
        if torch.cuda.is_available():
            report["device_count"] = int(torch.cuda.device_count())
            report["devices"] = [str(torch.cuda.get_device_name(i)) for i in range(report["device_count"])]
            report["status"] = "available" if report["device_count"] > 0 else "unavailable"
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as error:
        report["status"] = "query_error"
        report["error_type"] = type(error).__name__
    return report


def _asset_report() -> dict[str, Any]:
    """Check the vocabulary through the same package-resource API as builders."""
    try:
        asset = importlib.resources.files("drsam3").joinpath("assets", "bpe_simple_vocab_16e6.txt.gz")
        with asset.open("rb") as stream:
            header = stream.read(2)
        return {"bpe_vocabulary": "present" if header == b"\x1f\x8b" else "invalid_gzip_header"}
    except (OSError, ModuleNotFoundError, TypeError):
        return {"bpe_vocabulary": "missing_or_unreadable"}


def run_preflight(
    *, inference: bool = False, gpu: bool = False, checkpoints: Sequence[CheckpointSpec] = (),
) -> dict[str, Any]:
    """Check requested local prerequisites, with no model/CUDA imports by default.

    Inference checks require detector and tracker hashes. Dependency presence
    does not prove model import, checkpoint architecture compatibility, CUDA
    kernel support, or agreement with paper results.
    """
    roles: set[str] = set()
    for spec in checkpoints:
        _validate_spec(spec)
        if spec.role in roles:
            raise ValueError(f"duplicate checkpoint role: {spec.role}")
        roles.add(spec.role)
    cpu = [_dependency_report(module, package, import_check=True) for module, package in CPU_DEPENDENCIES]
    inference_dependencies = (
        [_dependency_report(module, package, import_check=False) for module, package in INFERENCE_DEPENDENCIES]
        if inference else []
    )
    checkpoint_reports = [check_checkpoint(spec) for spec in checkpoints]
    if inference:
        checkpoint_reports.extend(
            {"role": role, "status": "not_supplied", "expected_sha256": None,
             "actual_sha256": None, "size_bytes": None}
            for role in REQUIRED_INFERENCE_ROLES if role not in roles
        )
    gpu_report = _gpu_report() if gpu else {"requested": False, "status": "not_checked"}
    asset_report = _asset_report() if inference else {"bpe_vocabulary": "not_checked"}
    passed = (
        all(entry["status"] == "imported" for entry in cpu)
        and all(entry["status"] == "located" for entry in inference_dependencies)
        and all(entry["status"] == "verified" for entry in checkpoint_reports)
        and (not gpu or gpu_report["status"] == "available")
        and (not inference or asset_report["bpe_vocabulary"] == "present")
    )
    return {
        "schema_version": 1,
        "scope": "inference_prerequisites" if inference else "cpu_utilities",
        "status": "passed" if passed else "blocked",
        "requested_checks_passed": passed,
        "notice": "Checks cover only the requested local prerequisites (packages, checkpoints, GPU).",
        "environment": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                        "system": platform.system(), "architecture": platform.machine()},
        "dependencies": {"cpu": cpu, "inference": inference_dependencies},
        "checkpoints": sorted(checkpoint_reports, key=lambda entry: entry["role"]),
        "gpu": gpu_report,
        "assets": asset_report,
        "not_checked": ["model import and architecture compatibility", "inference with frozen inputs and weights",
                        "agreement with paper metrics", "dataset permissions and distribution terms",
                        "remote checkpoint availability"],
    }


def _assignments(values: Sequence[str], name: str) -> dict[str, str]:
    result = {}
    for value in values:
        role, separator, content = value.partition("=")
        if not separator or not content or not _ROLE.fullmatch(role):
            raise ValueError(f"{name} requires role=value with a lowercase role identifier")
        if role in result:
            raise ValueError(f"duplicate {name} role: {role}")
        result[role] = content
    return result


# Released weights (https://huggingface.co/UCSC-VLAA/Dr.SAM3), checked by --inference by default.
RELEASED_CHECKPOINTS = {
    "detector": ("checkpoints/drsam3_detector.pt", "3fdba81c3da25bebcaf3ffe08840e370d6be67b2aad698d50cba0e7d97411fa7"),
    "tracker": ("checkpoints/drsam3_tracker.pt", "cca771eb7afaa1970faba45b716ae76357b8f4e9496bdfae953970f51e949a7a"),
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference", action="store_true", help="also check inference dependencies and the detector/tracker checkpoints (default: checkpoints/drsam3_*.pt)")
    parser.add_argument("--gpu", action="store_true", help="explicitly import PyTorch and query CUDA hardware")
    parser.add_argument("--checkpoint-manifest", type=Path, help="JSON with a checkpoints list of role/path/sha256 entries")
    parser.add_argument("--checkpoint-role", action="append", default=[], metavar="ROLE=PATH",
                        help="checkpoint path; repeat for detector/tracker; paths alone remain unverified")
    parser.add_argument("--expected-sha256", action="append", default=[], metavar="ROLE=HASH",
                        help="full expected SHA256; may also be provided in the manifest")
    parser.add_argument("--output", type=Path, help="optionally save the same sanitized JSON report")
    args = parser.parse_args(argv)
    try:
        specs = {spec.role: spec for spec in load_checkpoint_manifest(args.checkpoint_manifest)} if args.checkpoint_manifest else {}
        paths = _assignments(args.checkpoint_role, "checkpoint-role")
        hashes = _assignments(args.expected_sha256, "expected-sha256")
        for role in sorted(paths.keys() | hashes.keys()):
            if role not in paths and role not in specs:
                raise ValueError(f"expected-sha256 has no checkpoint path for role {role}")
            old = specs.get(role)
            specs[role] = CheckpointSpec(
                role, Path(paths[role]).expanduser() if role in paths else old.path,
                hashes.get(role, old.sha256 if old is not None else None),
            )
        if args.inference and not specs:
            specs = {role: CheckpointSpec(role, Path(path), digest) for role, (path, digest) in RELEASED_CHECKPOINTS.items()}
        report = run_preflight(inference=args.inference, gpu=args.gpu, checkpoints=list(specs.values()))
        output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output, encoding="utf-8")
    except (ValueError, OSError) as error:
        # Avoid printing OS exception messages, which can contain user paths.
        parser.error(str(error) if isinstance(error, ValueError) else "could not write preflight output")
    sys.stdout.write(output)
    return 0 if report["requested_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
