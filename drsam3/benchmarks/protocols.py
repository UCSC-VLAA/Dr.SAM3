"""External benchmark protocols: modality, units, bootstrap unit and cohort notes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol:
    name: str
    modality: str
    spacing_unit: str
    input_units: tuple[str, ...]
    bootstrap_unit: str
    reference_kind: str
    expected_cases: int | None = None
    expected_subjects: int | None = None
    notes: tuple[str, ...] = ()


PROTOCOLS = {
    "liqa": Protocol(
        "LiQA", "MR", "mm", ("mm", "m", "um"), "case_id", "benchmark_reference",
        expected_cases=30,
        notes=(
            "The paper uses 30 hepatobiliary-phase (GE D4) MR liver volumes from the LiQA training release.",
            "Input selection and text prompts must be supplied explicitly.",
            "Record any intensity preprocessing explicitly.",
        ),
    ),
    "cetus": Protocol(
        "CETUS", "Ultrasound", "mm", ("m",), "case_id", "benchmark_reference",
        expected_cases=90, expected_subjects=45,
        notes=(
            "CETUS headers declare mm but store metre-scale spacing; prepared spacing is multiplied by 1000.",
            "Prepared spacing must lie between 0.1 and 5 mm on every axis.",
            "The paper uses 90 volumes (45 patients, end-diastole and end-systole) and resamples case_id.",
        ),
    ),
    "quadra": Protocol(
        "QUADRA", "PET", "mm", ("mm", "m", "um"), "subject_id", "ct_moose_silver",
        expected_subjects=48,
        notes=(
            "The paper uses 48 subjects with test and retest PET volumes for 5 organs (96 volumes per organ).",
            "Reference masks are automatic CT MOOSE labels. They must already be aligned/resampled to the supplied PET grid.",
            "No registration or resampling is performed here; available image/label affines must agree.",
            "Bootstrap subject_id clusters keep both sessions together.",
        ),
    ),
    "raos": Protocol(
        "RAOS", "CT", "mm", ("mm", "m", "um"), "case_id", "benchmark_reference",
        notes=(
            "The paper uses 126 RAOS-Real cases and 12 abdominal organs, averaging organ means equally.",
            "Dataset paths, class IDs, prompts, and any label remapping must be supplied explicitly.",
        ),
    ),
}
