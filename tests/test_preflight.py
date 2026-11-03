import hashlib
import json
from pathlib import Path

import pytest

from drsam3 import preflight
from drsam3.preflight import CheckpointSpec, check_checkpoint, load_checkpoint_manifest, main, run_preflight, sha256_file


def checkpoint(tmp_path, content=b"not a serialized model"):
    path = tmp_path / "weights.pt"
    path.write_bytes(content)
    return path, hashlib.sha256(content).hexdigest()


def fake_dependency(module, distribution, *, import_check):
    return {"module": module, "distribution": distribution,
            "status": "imported" if import_check else "located", "version": "1.0"}


def test_cpu_check_never_imports_torch_or_model(monkeypatch):
    original = preflight.importlib.import_module
    calls = []
    def record(name, *args, **kwargs):
        calls.append(name)
        if name.split(".")[0] in {"torch", "sam3"}:
            raise AssertionError("CPU preflight must not import inference modules")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(preflight.importlib, "import_module", record)
    report = run_preflight()
    assert report["requested_checks_passed"]
    assert report["scope"] == "cpu_utilities"
    assert report["gpu"] == {"requested": False, "status": "not_checked"}
    assert calls == ["numpy", "scipy", "PIL"]


def test_inference_presence_does_not_import_torch_or_models(monkeypatch):
    calls = []
    original = preflight.importlib.import_module
    def record(name, *args, **kwargs):
        calls.append(name)
        assert name not in {"torch", "sam3", "sam3.model_builder"}
        return original(name, *args, **kwargs)
    monkeypatch.setattr(preflight.importlib, "import_module", record)
    monkeypatch.setattr(preflight.importlib.util, "find_spec", lambda name: object())
    report = run_preflight(inference=True)
    assert report["status"] == "blocked"
    assert {item["role"]: item["status"] for item in report["checkpoints"]} == {
        "detector": "not_supplied", "tracker": "not_supplied"
    }
    assert calls == ["numpy", "scipy", "PIL", "drsam3"]


def test_exact_hash_passes_without_deserialization(tmp_path, monkeypatch):
    path, digest = checkpoint(tmp_path)
    def no_import(*args, **kwargs):
        raise AssertionError("Hashing must not import or deserialize models")
    monkeypatch.setattr(preflight.importlib, "import_module", no_import)
    report = check_checkpoint(CheckpointSpec("detector", path, digest.upper()))
    assert report["status"] == "verified"
    assert report["actual_sha256"] == digest
    assert report["size_bytes"] == path.stat().st_size
    assert str(tmp_path) not in json.dumps(report)
    assert path.name not in json.dumps(report)


def test_bad_hash_and_no_hash_fail_readiness(tmp_path, monkeypatch):
    path, _ = checkpoint(tmp_path)
    monkeypatch.setattr(preflight, "_dependency_report", fake_dependency)
    assert check_checkpoint(CheckpointSpec("detector", path, "0" * 64))["status"] == "hash_mismatch"
    report = run_preflight(checkpoints=[CheckpointSpec("detector", path)])
    assert report["requested_checks_passed"] is False
    assert report["checkpoints"][0]["status"] == "unverified_no_expected_hash"


def test_missing_empty_and_directory_checkpoints_fail(tmp_path):
    digest = hashlib.sha256(b"").hexdigest()
    assert check_checkpoint(CheckpointSpec("detector", tmp_path / "missing", digest))["status"] == "missing"
    assert check_checkpoint(CheckpointSpec("detector", tmp_path, digest))["status"] == "not_a_file"
    path, _ = checkpoint(tmp_path, b"")
    assert check_checkpoint(CheckpointSpec("detector", path, digest))["status"] == "empty_file"


def test_streaming_hash_uses_bounded_reads(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 123
    path, expected = checkpoint(tmp_path, payload)
    original = Path.open
    reads = []
    class RecordingFile:
        def __init__(self, stream):
            self.stream = stream
        def __enter__(self):
            self.stream.__enter__()
            return self
        def __exit__(self, *args):
            return self.stream.__exit__(*args)
        def read(self, size):
            assert 0 < size <= 1024
            reads.append(size)
            return self.stream.read(size)
    def wrapped(self, *args, **kwargs):
        return RecordingFile(original(self, *args, **kwargs))
    monkeypatch.setattr(Path, "open", wrapped)
    assert sha256_file(path, chunk_size=1024) == (expected, len(payload))
    assert len(reads) > 2


def test_manifest_relative_paths_and_full_hash_required(tmp_path):
    path, digest = checkpoint(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"checkpoints": [{"role": "detector", "path": path.name, "sha256": digest}]}))
    specs = load_checkpoint_manifest(manifest)
    assert specs == [CheckpointSpec("detector", path, digest)]
    manifest.write_text(json.dumps({"checkpoints": [{"role": "detector", "path": path.name, "sha256": digest[:12]}]}))
    with pytest.raises(ValueError, match="exactly 64"):
        load_checkpoint_manifest(manifest)


def test_duplicate_roles_rejected(tmp_path):
    path, digest = checkpoint(tmp_path)
    manifest = tmp_path / "manifest.json"
    entry = {"role": "detector", "path": path.name, "sha256": digest}
    manifest.write_text(json.dumps({"checkpoints": [entry, entry]}))
    with pytest.raises(ValueError, match="duplicate checkpoint role"):
        load_checkpoint_manifest(manifest)
    with pytest.raises(ValueError, match="duplicate checkpoint role"):
        run_preflight(checkpoints=[CheckpointSpec("detector", path, digest)] * 2)


def test_presence_and_verified_hashes_pass_only_requested_scope(tmp_path, monkeypatch):
    path, digest = checkpoint(tmp_path)
    monkeypatch.setattr(preflight, "_dependency_report", fake_dependency)
    report = run_preflight(inference=True, checkpoints=[CheckpointSpec(role, path, digest) for role in ("detector", "tracker")])
    assert report["requested_checks_passed"] is True
    assert "model import and architecture compatibility" in report["not_checked"]


def test_missing_cpu_dependency_cannot_pass(monkeypatch):
    def missing(module, distribution, *, import_check):
        return {"module": module, "distribution": distribution, "status": "missing"}
    monkeypatch.setattr(preflight, "_dependency_report", missing)
    assert run_preflight()["requested_checks_passed"] is False


def test_cli_unverified_exits_one_and_verified_exits_zero(tmp_path, capsys, monkeypatch):
    path, digest = checkpoint(tmp_path)
    monkeypatch.setattr(preflight, "_dependency_report", fake_dependency)
    assert main(["--checkpoint-role", f"detector={path}"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["checkpoints"][0]["status"] == "unverified_no_expected_hash"
    destination = tmp_path / "report.json"
    assert main(["--checkpoint-role", f"detector={path}", "--expected-sha256", f"detector={digest}",
                 "--output", str(destination)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert json.loads(destination.read_text()) == report
    assert str(tmp_path) not in json.dumps(report)


def test_gpu_query_is_explicit_and_failure_blocks(monkeypatch):
    monkeypatch.setattr(preflight, "_dependency_report", fake_dependency)
    calls = []
    def unavailable():
        calls.append(True)
        return {"requested": True, "status": "unavailable"}
    monkeypatch.setattr(preflight, "_gpu_report", unavailable)
    assert run_preflight()["requested_checks_passed"]
    assert not calls
    assert run_preflight(gpu=True)["requested_checks_passed"] is False
    assert calls == [True]


def test_error_report_omits_local_paths(monkeypatch):
    def broken(name):
        raise ImportError("failed /Users/private/person/token_secret")
    monkeypatch.setattr(preflight.importlib, "import_module", broken)
    report = run_preflight()
    text = json.dumps(report)
    assert "/Users/" not in text
    assert "token_secret" not in text
    assert report["requested_checks_passed"] is False
    assert all(entry["error_type"] == "ImportError" for entry in report["dependencies"]["cpu"])


def test_file_changed_while_hashing_cannot_pass(tmp_path, monkeypatch):
    path, digest = checkpoint(tmp_path)
    original = preflight.sha256_file
    def change_after_hash(source):
        result = original(source)
        Path(source).write_bytes(b"changed after checksum computation")
        return result
    monkeypatch.setattr(preflight, "sha256_file", change_after_hash)
    assert check_checkpoint(CheckpointSpec("detector", path, digest))["status"] == "changed_during_hash"


def test_missing_vocabulary_blocks_inference_prerequisites(tmp_path, monkeypatch):
    path, digest = checkpoint(tmp_path)
    monkeypatch.setattr(preflight, "_dependency_report", fake_dependency)
    monkeypatch.setattr(preflight, "_asset_report", lambda: {"bpe_vocabulary": "missing_or_unreadable"})
    report = run_preflight(inference=True, checkpoints=[CheckpointSpec(role, path, digest) for role in ("detector", "tracker")])
    assert report["requested_checks_passed"] is False
    assert report["assets"]["bpe_vocabulary"] == "missing_or_unreadable"
