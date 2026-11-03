"""CPU tests for measurement boundaries; these do not certify real CUDA timing."""

import builtins
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from drsam3.benchmark import (_case_call, benchmark_inference, measurable_step, parse_nvidia_smi,
                              require_idle_gpu, run_measurements)


def memory(allocated=100, reserved=200, peak_allocated=150, peak_reserved=250):
    return {"allocated_bytes": allocated, "reserved_bytes": reserved,
            "peak_allocated_bytes": peak_allocated, "peak_reserved_bytes": peak_reserved}


def fixture_inputs(tmp_path):
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    np.savez_compressed(input_dir / "case001.npz", imgs=np.ones((2, 3, 4), dtype=np.uint8),
                        spacing=np.array([2, 1, 1]),
                        text_prompts_json=np.asarray(json.dumps({"1": "liver", "instance_label": 0})))
    checkpoint = tmp_path / "detector.pt"
    checkpoint.write_bytes(b"test fixture checkpoint; never loaded")
    return {"backend": "detector", "input_dir": input_dir, "output_dir": tmp_path / "out",
            "detector_checkpoint": checkpoint}


def test_measurable_step_synchronization_clock_peak_and_baseline_order():
    events = []
    readings = iter([memory(100, 200, 100, 200), memory(110, 210, 160, 260)])
    clock = iter([5.0, 7.25])

    def stats():
        events.append("stats")
        return next(readings)

    def timer():
        events.append("timer")
        return next(clock)

    result = measurable_step(lambda: events.append("call"), lambda: events.append("sync"),
                             lambda: events.append("reset"), stats, timer)
    assert events == ["sync", "reset", "stats", "timer", "call", "sync", "timer", "stats"]
    assert result == {"runtime_sec": 2.25, "steady_allocated_before_bytes": 100,
                      "steady_reserved_before_bytes": 200, "steady_allocated_bytes": 110,
                      "steady_reserved_bytes": 210, "peak_allocated_bytes": 160,
                      "peak_reserved_bytes": 260, "incremental_peak_allocated_bytes": 60}


def test_warmups_are_excluded_and_every_measurement_resets_peak_afterward():
    events = []
    clock = iter([1, 2, 3, 5, 6, 9])
    collected = []
    results = run_measurements(lambda: events.append("call"), warmups=2, repeats=3,
        synchronize=lambda: events.append("sync"), reset_peak=lambda: events.append("reset"),
        memory_stats=memory, timer=lambda: next(clock),
        on_measurement=lambda repeat, row: collected.append((repeat, row["runtime_sec"])))
    assert events[:6] == ["sync", "call", "sync", "sync", "call", "sync"]
    assert events.count("call") == 5 and events.count("sync") == 10 and events.count("reset") == 3
    assert events[6:] == ["sync", "reset", "call", "sync"] * 3
    assert [row["runtime_sec"] for row in results] == [1, 2, 3]
    assert collected == [(1, 1), (2, 2), (3, 3)]


@pytest.mark.parametrize("warmups,repeats", [(-1, 1), (0, 0), (True, 1), (1, False), (0.5, 1)])
def test_measurement_counts_are_validated(warmups, repeats):
    with pytest.raises(ValueError):
        run_measurements(lambda: None, warmups=warmups, repeats=repeats,
                         synchronize=lambda: None, reset_peak=lambda: None, memory_stats=memory)


@pytest.mark.parametrize("readings,match", [
    ([memory(), {**memory(), "peak_allocated_bytes": None}], "Memory measurement"),
    ([memory(), {**memory(), "allocated_bytes": -1}], "nonnegative integer"),
    ([memory(), memory(100, 200, 99, 250)], "Peak allocated"),
    ([memory(), memory(100, 200, 150, 199)], "Peak reserved"),
])
def test_invalid_memory_measurements_fail_explicitly(readings, match):
    values = iter(readings)
    timer = iter([1, 2])
    with pytest.raises(RuntimeError, match=match):
        measurable_step(lambda: None, lambda: None, lambda: None, lambda: next(values), lambda: next(timer))


@pytest.mark.parametrize("times", [[2, 1], [0, float("nan")], [0, float("inf")]])
def test_invalid_clock_does_not_create_a_timing(times):
    timer = iter(times)
    with pytest.raises(RuntimeError, match="Timer"):
        measurable_step(lambda: None, lambda: None, lambda: None, memory, lambda: next(timer))


def test_dry_run_hashes_cases_and_checkpoints_without_importing_torch(tmp_path, monkeypatch):
    settings = fixture_inputs(tmp_path)
    original_import = builtins.__import__

    def prohibit_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch.") or name == "drsam3.inference":
            raise AssertionError("Dry run imported a GPU/model framework")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", prohibit_torch)
    result = benchmark_inference(**settings, dry_run=True)
    assert result["status"] == "dry_run" and result["case_count"] == 1
    assert result["cases"][0]["shape_zyx"] == [2, 3, 4]
    assert result["cases"][0]["prompt_count"] == 1
    assert result["checkpoints"]["detector"]["sha256"] == hashlib.sha256(settings["detector_checkpoint"].read_bytes()).hexdigest()
    assert result["timing_boundary"]["name"] == "serial_case_inference_with_warm_filesystem_cache"
    assert sorted(path.name for path in settings["output_dir"].iterdir()) == ["plan.json"]
    assert "runtime_sec" not in json.dumps(result)


def test_cli_dry_run(tmp_path):
    settings = fixture_inputs(tmp_path)
    wrapper = Path(__file__).resolve().parents[1] / "scripts/bench/benchmark_inference.py"
    result = subprocess.run([sys.executable, str(wrapper), "--backend", "detector",
        "--input-dir", str(settings["input_dir"]), "--detector-checkpoint", str(settings["detector_checkpoint"]),
        "--output-dir", str(settings["output_dir"]), "--dry-run"], check=True, capture_output=True, text=True)
    assert "no inference timings measured" in result.stdout
    assert json.loads((settings["output_dir"] / "plan.json").read_text())["status"] == "dry_run"


@pytest.mark.parametrize("change,match", [
    ({"backend": "other"}, "backend"),
    ({"warmups": -1}, "warmups"),
    ({"repeats": 0}, "repeats"),
    ({"img_size": 0}, "img_size"),
    ({"batch_size": 0}, "batch_size"),
    ({"threshold": float("nan")}, "threshold"),
    ({"threshold": 1.1}, "threshold"),
    ({"assembly_mode": "unknown"}, "assembly_mode"),
    ({"idle_utilization_max": 101}, "idle_utilization"),
    ({"idle_memory_max_mib": -1}, "idle_memory"),
])
def test_invalid_arguments_are_rejected_before_creating_output(tmp_path, change, match):
    settings = fixture_inputs(tmp_path)
    settings.update(change)
    with pytest.raises(ValueError, match=match):
        benchmark_inference(**settings, dry_run=True)
    assert not settings["output_dir"].exists()


def test_tracker_requires_explicit_checkpoint_and_fixed_threshold(tmp_path):
    settings = fixture_inputs(tmp_path)
    settings["backend"] = "tracker"
    with pytest.raises(ValueError, match="tracker checkpoint"):
        benchmark_inference(**settings, dry_run=True)
    with pytest.raises(ValueError, match="threshold of 0.5"):
        benchmark_inference(**settings, threshold=0.4, dry_run=True)


def test_benchmark_refuses_embedded_ground_truth(tmp_path):
    settings = fixture_inputs(tmp_path)
    path = settings["input_dir"] / "case001.npz"
    with np.load(path, allow_pickle=False) as archive:
        fields = {key: archive[key] for key in archive.files}
    fields["gts"] = np.ones((2, 3, 4), dtype=np.uint8)
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="ground truth"):
        benchmark_inference(**settings, dry_run=True)


def test_output_refuses_existing_results_or_nested_paths(tmp_path):
    settings = fixture_inputs(tmp_path)
    benchmark_inference(**settings, dry_run=True)
    with pytest.raises(ValueError, match="new or empty"):
        benchmark_inference(**settings, dry_run=True)
    settings["output_dir"] = settings["input_dir"] / "results"
    with pytest.raises(ValueError, match="nonnested"):
        benchmark_inference(**settings, dry_run=True)


def test_no_cuda_is_an_explicit_failed_run_with_no_headline(tmp_path, monkeypatch):
    settings = fixture_inputs(tmp_path)
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(RuntimeError, match="requires CUDA"):
        benchmark_inference(**settings)
    summary = json.loads((settings["output_dir"] / "summary.json").read_text())
    assert summary["status"] == "failed" and summary["headline_metrics"] is None
    assert summary["completed_measurements"] == 0 and not (settings["output_dir"] / "raw.csv").exists()


def test_multiple_visible_gpus_are_refused_for_serial_adapter_contract(tmp_path, monkeypatch):
    settings = fixture_inputs(tmp_path)
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with pytest.raises(RuntimeError, match="exactly one GPU"):
        benchmark_inference(**settings)


@pytest.mark.parametrize("text", ["", "GPU-a, N/A, 20", "GPU-a, 1, N/A", "GPU-a, -1, 2", "GPU-a, 101, 2", "GPU-a, 1, -2", "GPU-a, 1, inf", "GPU-a, 1", "other, 1, 2"])
def test_invalid_idle_measurements_are_not_ignored(text):
    with pytest.raises(RuntimeError):
        parse_nvidia_smi(text)


def test_idle_gate_checks_correct_gpu_and_explicit_limits():
    rows = parse_nvidia_smi("GPU-busy, 90, 10000\nGPU-free, 0, 100\n")
    selected = require_idle_gpu(rows, "GPU-free", utilization_max=10, memory_max_mib=200)
    assert selected["gpu_uuid"] == "GPU-free"
    with pytest.raises(RuntimeError, match="idle gate failed"):
        require_idle_gpu(rows, "GPU-busy", utilization_max=10, memory_max_mib=200)
    with pytest.raises(RuntimeError, match="Cannot map"):
        require_idle_gpu(rows, None, utilization_max=10, memory_max_mib=200)
    with pytest.raises(RuntimeError, match="Cannot map"):
        require_idle_gpu(rows, "GPU-missing", utilization_max=10, memory_max_mib=200)


def test_synthetic_backend_is_built_once_and_measurements_follow_warmups(tmp_path, monkeypatch):
    # A fake CUDA interface validates orchestration only. These generated times
    # are isolated temporary test data, never evidence of hardware performance.
    import drsam3.benchmark as benchmark_module

    settings = fixture_inputs(tmp_path)
    events = []
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1,
        set_device=lambda index: events.append("device"),
        get_device_properties=lambda index: SimpleNamespace(name="FAKE_TEST_GPU", total_memory=1000, major=1, minor=0, uuid="GPU-fake"),
        memory_allocated=lambda index: 100, memory_reserved=lambda index: 200,
        max_memory_allocated=lambda index: 150, max_memory_reserved=lambda index: 250,
        synchronize=lambda index: events.append("sync"), reset_peak_memory_stats=lambda index: events.append("reset"),
    )
    fake_torch.version = SimpleNamespace(cuda="fake")
    fake_torch.backends = SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 1))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake_inference = ModuleType("drsam3.inference")

    def build(*args):
        events.append("build")
        return SimpleNamespace()

    fake_inference._build_backend = build
    monkeypatch.setitem(sys.modules, "drsam3.inference", fake_inference)
    monkeypatch.setattr(benchmark_module, "_case_call", lambda *args: lambda: events.append("call"))
    result = benchmark_inference(**settings, warmups=2, repeats=3)
    assert events.count("build") == 1 and events.count("call") == 5
    assert events.index("build") < events.index("call")
    assert events.count("reset") == 3
    assert result["status"] == "completed" and result["measurement_count"] == 3
    with (settings["output_dir"] / "raw.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and [row["repeat"] for row in rows] == ["1", "2", "3"]
    assert all(row["case_id"] == "case001" for row in rows)


def test_runtime_failure_keeps_partial_rows_but_has_no_headline(tmp_path, monkeypatch):
    import drsam3.benchmark as benchmark_module

    settings = fixture_inputs(tmp_path)
    fake_torch = ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
        set_device=lambda index: None, get_device_properties=lambda index: SimpleNamespace(name="FAKE", total_memory=1000, major=1, minor=0))
    fake_torch.version = SimpleNamespace(cuda="fake")
    fake_torch.backends = SimpleNamespace(cudnn=SimpleNamespace(version=lambda: 1))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake_inference = ModuleType("drsam3.inference")
    fake_inference._build_backend = lambda *args: SimpleNamespace()
    monkeypatch.setitem(sys.modules, "drsam3.inference", fake_inference)
    monkeypatch.setattr(benchmark_module, "_case_call", lambda *args: lambda: None)

    def partially_fail(call, **kwargs):
        kwargs["on_measurement"](1, {"runtime_sec": 1, "steady_allocated_before_bytes": 100,
            "steady_reserved_before_bytes": 200, "steady_allocated_bytes": 100, "steady_reserved_bytes": 200,
            "peak_allocated_bytes": 150, "peak_reserved_bytes": 250, "incremental_peak_allocated_bytes": 50})
        raise RuntimeError("test failure after one measured repeat")

    monkeypatch.setattr(benchmark_module, "run_measurements", partially_fail)
    with pytest.raises(RuntimeError, match="test failure"):
        benchmark_inference(**settings)
    summary = json.loads((settings["output_dir"] / "summary.json").read_text())
    assert summary["status"] == "failed" and summary["completed_measurements"] == 1
    assert summary["headline_metrics"] is None


@pytest.mark.parametrize("backend", ["detector", "tracker"])
def test_repeated_calls_remove_only_their_previous_prediction(tmp_path, monkeypatch, backend):
    settings = fixture_inputs(tmp_path)
    output = tmp_path / "prediction.npz"
    events = []
    detector_module = ModuleType("scripts.cvpr_3d_eval.predict_submission")

    def exclusive_predict(pipeline, input_path, output_path, *args):
        if output_path.exists():
            raise FileExistsError("Existing output refused by predict_case")
        events.append("predict")
        np.savez_compressed(output_path, segs=np.zeros((2, 3, 4), dtype=np.uint8))

    detector_module.predict_case = exclusive_predict
    monkeypatch.setitem(sys.modules, "scripts.cvpr_3d_eval.predict_submission", detector_module)
    tracker_module = ModuleType("drsam3.inference")

    def tracker_predict(*args, **kwargs):
        assert not output.exists()
        events.append("predict")
        return np.zeros((2, 3, 4), dtype=np.uint8)

    tracker_module._tracker_prediction = tracker_predict
    monkeypatch.setitem(sys.modules, "drsam3.inference", tracker_module)
    original_unlink = Path.unlink

    def tracked_unlink(path, *args, **kwargs):
        if path == output:
            events.append("cleanup")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", tracked_unlink)
    call = _case_call(backend, object(), settings["input_dir"] / "case001.npz", output, "confidence")
    call()
    call()
    assert events == ["predict", "cleanup", "predict"]
    assert output.is_file()
    # A replaced or externally modified file is no longer this closure's
    # previous artifact, and must survive rather than being removed.
    output.write_bytes(b"user replacement after measurement")
    with pytest.raises(FileExistsError, match="not owned"):
        call()
    assert output.read_bytes() == b"user replacement after measurement"


def test_first_call_never_deletes_an_existing_artifact(tmp_path, monkeypatch):
    settings = fixture_inputs(tmp_path)
    module = ModuleType("scripts.cvpr_3d_eval.predict_submission")
    module.predict_case = lambda *args: pytest.fail("Unknown artifact must fail before inference")
    monkeypatch.setitem(sys.modules, "scripts.cvpr_3d_eval.predict_submission", module)
    output = tmp_path / "prediction.npz"
    output.write_bytes(b"existing file")
    call = _case_call("detector", object(), settings["input_dir"] / "case001.npz", output, "confidence")
    with pytest.raises(FileExistsError, match="not owned"):
        call()
    assert output.read_bytes() == b"existing file"
