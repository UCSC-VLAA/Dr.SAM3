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
            "The paper's input: 0.5/99.5 percentiles of the nonzero voxels mapped to uint8 "
            "(uint8_percentile with voxels 'nonzero').",
        ),
    ),
    "cetus": Protocol(
        "CETUS", "Ultrasound", "mm", ("m",), "case_id", "benchmark_reference",
        expected_cases=90, expected_subjects=45,
        notes=(
            "CETUS headers declare mm but store metre-scale spacing; prepared spacing is multiplied by 1000.",
            "Prepared spacing must lie between 0.1 and 5 mm on every axis.",
            "CETUS is not part of the paper's evaluation; this converter is provided for further experiments.",
        ),
    ),
    "quadra": Protocol(
        "QUADRA", "PET", "mm", ("mm", "m", "um"), "subject_id", "ct_moose_silver",
        expected_subjects=48,
        notes=(
            "The paper uses 48 subjects with test and retest PET volumes (96) and 4 organs: liver, left and right "
            "kidney, urinary bladder.",
            "The paper's input: per-slice 0.5/99.5 percentiles mapped to uint8 (uint8_percentile, scope 'slice'); "
            "Dr.SAM3 is prompted with the organ name only (model parameter modality_prefix false).",
            "Reference masks are automatic CT MOOSE labels. They must already be aligned/resampled to the supplied PET grid.",
            "No registration or resampling is performed here; available image/label affines must agree.",
            "Bootstrap subject_id clusters keep both sessions together.",
        ),
    ),
    "raos": Protocol(
        "RAOS", "CT", "mm", ("mm", "m", "um"), "case_id", "benchmark_reference",
        expected_cases=93,
        notes=(
            "The paper uses the 93 RAOS-Real cases that are not WORD scans (configs/external/raos_word_free_93.txt) "
            "and 12 abdominal organs, averaging organ means equally.",
            "Main table: W400/L40 window (uint8_window -160..240 HU); further conversions: nnU-Net clip "
            "(-951..764.65 HU) and per-volume 0.5/99.5 percentiles.",
            "Dataset paths, class IDs, prompts, and any label remapping must be supplied explicitly.",
        ),
    ),
}
