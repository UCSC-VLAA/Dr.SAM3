"""Analytic, pairing, and cluster-retention tests for the paired bootstrap."""

import csv
import hashlib
import json

import numpy as np
import pytest

from drsam3.bootstrap import analyze_csv, main, write_outputs


def tables(tmp_path, left_rows, right_rows, fields=("case_id", "score")):
    paths = []
    for name, rows in (("left.csv", left_rows), ("right.csv", right_rows)):
        path = tmp_path / name
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        paths.append(path)
    return paths


def test_pairs_by_id_and_records_exclusions_and_hashes(tmp_path):
    paths = tables(
        tmp_path,
        [{"case_id": "b", "score": 5}, {"case_id": "a", "score": 2},
         {"case_id": "nan", "score": "NaN"}, {"case_id": "only_left", "score": 3}],
        [{"case_id": "a", "score": 1}, {"case_id": "b", "score": 4},
         {"case_id": "nan", "score": 0}, {"case_id": "only_right", "score": 9}],
    )
    summary, data = analyze_csv(*paths, "score", draws=100)
    assert data.ids == ("a", "b")
    assert summary["difference"]["estimate"] == 1
    assert summary["difference"]["ci95"] == [1, 1]
    assert summary["pairing"]["exclusion_counts"] == {
        "non_finite_left": 1, "missing_left": 1, "missing_right": 1
    }
    assert summary["inputs"]["left"]["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
    output = tmp_path / "output"
    write_outputs(output, summary, data)
    assert json.loads((output / "summary.json").read_text())["status"] == "completed"
    with (output / "exclusions.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 3
    with (output / "paired.csv").open() as stream:
        assert [row["id"] for row in csv.DictReader(stream)] == ["a", "b"]


def test_duplicate_id_is_error_even_if_nonfinite(tmp_path):
    paths = tables(tmp_path, [{"case_id": "a", "score": 1}, {"case_id": "a", "score": "nan"}],
                   [{"case_id": "a", "score": 0}])
    with pytest.raises(ValueError, match="duplicate identifier"):
        analyze_csv(*paths, "score")


def test_no_finite_pairs_is_error(tmp_path):
    paths = tables(tmp_path, [{"case_id": "a", "score": "nan"}], [{"case_id": "a", "score": 0}])
    with pytest.raises(ValueError, match="no finite matched pairs"):
        analyze_csv(*paths, "score")


def test_deterministic_seed_and_real_variation(tmp_path):
    left = [{"case_id": str(i), "score": float(i)} for i in range(20)]
    right = [{"case_id": str(i), "score": 0} for i in range(20)]
    paths = tables(tmp_path, left, right)
    first, _ = analyze_csv(*paths, "score", draws=321, seed=123)
    again, _ = analyze_csv(*paths, "score", draws=321, seed=123)
    changed, _ = analyze_csv(*paths, "score", draws=321, seed=124)
    assert first == again
    assert first["difference"]["ci95"][0] < first["difference"]["estimate"] < first["difference"]["ci95"][1]
    assert first["difference"] != changed["difference"]


def test_modality_macro_uses_equal_fixed_weights_for_unequal_strata(tmp_path):
    left = [{"case_id": "ct", "score": 1, "modality": "CT"}] + [
        {"case_id": f"mr{i}", "score": 0, "modality": "MR"} for i in range(9)
    ]
    right = [dict(row, score=0) for row in left]
    paths = tables(tmp_path, left, right, ("case_id", "score", "modality"))
    macro, _ = analyze_csv(*paths, "score", strata_column="modality", estimand="modality-macro", draws=100)
    assert macro["difference"]["estimate"] == .5
    assert macro["difference"]["ci95"] == [.5, .5]
    assert [row["weight"] for row in macro["strata"]] == [.5, .5]
    pooled, _ = analyze_csv(*paths, "score", draws=100)
    assert pooled["difference"]["estimate"] == .1


def test_complete_cluster_retention_with_unequal_sizes(tmp_path):
    # A has two cancelling sessions. Any split-session resampling would add
    # uncertainty absent from the equal-cluster estimand.
    left = [{"case_id": "a1", "score": -100, "subject": "a"},
            {"case_id": "a2", "score": 100, "subject": "a"},
            {"case_id": "b1", "score": 0, "subject": "b"}]
    right = [dict(row, score=0) for row in left]
    paths = tables(tmp_path, left, right, ("case_id", "score", "subject"))
    summary, _ = analyze_csv(*paths, "score", cluster_column="subject", estimand="cluster-mean", draws=500)
    assert summary["difference"]["ci95"] == [0, 0]
    assert summary["difference"]["bootstrap_standard_error"] == 0
    assert summary["pairing"]["clusters"] == 2
    assert summary["pairing"]["cluster_size_min"] == 1
    assert summary["pairing"]["cluster_size_max"] == 2


def test_cluster_mean_differs_from_row_mean(tmp_path):
    left = [{"case_id": "a1", "score": 0, "subject": "a"},
            {"case_id": "a2", "score": 0, "subject": "a"},
            {"case_id": "b1", "score": 9, "subject": "b"}]
    paths = tables(tmp_path, left, [dict(row, score=0) for row in left], ("case_id", "score", "subject"))
    cluster, _ = analyze_csv(*paths, "score", cluster_column="subject", estimand="cluster-mean", draws=100)
    rows, _ = analyze_csv(*paths, "score", cluster_column="subject", estimand="case-mean", draws=100)
    assert cluster["difference"]["estimate"] == 4.5
    assert rows["difference"]["estimate"] == 3


@pytest.mark.parametrize("field,match", [("subject", "inconsistent cluster"), ("modality", "inconsistent stratum")])
def test_inconsistent_metadata_rejected_before_nan_exclusion(tmp_path, field, match):
    left = [{"case_id": "a", "score": "nan", "subject": "s", "modality": "CT"}]
    right = [dict(left[0], score=1, **{field: "different"})]
    paths = tables(tmp_path, left, right, ("case_id", "score", "subject", "modality"))
    with pytest.raises(ValueError, match=match):
        analyze_csv(*paths, "score", cluster_column="subject", strata_column="modality", estimand="modality-macro")


def test_cluster_cannot_span_strata(tmp_path):
    left = [{"case_id": "a", "score": 0, "subject": "s", "modality": "CT"},
            {"case_id": "b", "score": 1, "subject": "s", "modality": "MR"}]
    paths = tables(tmp_path, left, left, ("case_id", "score", "subject", "modality"))
    with pytest.raises(ValueError, match="multiple strata"):
        analyze_csv(*paths, "score", cluster_column="subject", strata_column="modality", estimand="modality-macro")


@pytest.mark.parametrize("kwargs,match", [
    ({"estimand": "cluster-mean"}, "requires a cluster"),
    ({"estimand": "modality-macro"}, "requires a strata"),
    ({"estimand": "unknown"}, "unsupported estimand"),
    ({"draws": 0}, "draws must"),
    ({"seed": -1}, "seed must"),
])
def test_unsupported_protocols(tmp_path, kwargs, match):
    paths = tables(tmp_path, [{"case_id": "a", "score": 1}], [{"case_id": "a", "score": 0}])
    with pytest.raises(ValueError, match=match):
        analyze_csv(*paths, "score", **kwargs)


def test_strata_for_nonmacro_estimand_rejected(tmp_path):
    rows = [{"case_id": "a", "score": 0, "modality": "CT"}]
    paths = tables(tmp_path, rows, rows, ("case_id", "score", "modality"))
    with pytest.raises(ValueError, match="only for modality-macro"):
        analyze_csv(*paths, "score", strata_column="modality")


def test_cluster_stratified_draws_keep_complete_subjects(tmp_path):
    rows = []
    for modality in ("CT", "MR"):
        for subject in ("a", "b"):
            for session, score in (("test", -20), ("retest", 20)):
                rows.append({"case_id": f"{modality}_{subject}_{session}", "score": score,
                             "subject": f"{modality}_{subject}", "modality": modality})
    paths = tables(tmp_path, rows, [dict(row, score=0) for row in rows], ("case_id", "score", "subject", "modality"))
    result, _ = analyze_csv(*paths, "score", strata_column="modality", cluster_column="subject",
                            estimand="modality-macro", draws=100)
    assert result["difference"]["ci95"] == [0, 0]
    assert len(result["strata"]) == 2


def test_percentile_matches_direct_paired_draws(tmp_path):
    left = [{"case_id": str(i), "score": i} for i in range(5)]
    paths = tables(tmp_path, left, [dict(row, score=0) for row in left])
    result, _ = analyze_csv(*paths, "score", draws=100, seed=42)
    indices = np.random.default_rng(42).integers(0, 5, size=(100, 5))
    expected = np.percentile(np.arange(5)[indices].mean(axis=1), [2.5, 97.5])
    np.testing.assert_allclose(result["difference"]["ci95"], expected)


def test_entire_nonfinite_modality_cannot_silently_change_macro_weights(tmp_path):
    left = [{"case_id": "a", "score": 1, "modality": "CT"},
            {"case_id": "b", "score": "nan", "modality": "MR"}]
    paths = tables(tmp_path, left, [dict(row, score=0) for row in left], ("case_id", "score", "modality"))
    with pytest.raises(ValueError, match="removed all rows in strata: MR"):
        analyze_csv(*paths, "score", strata_column="modality", estimand="modality-macro")


def test_excluded_sessions_are_visible_in_cluster_audit(tmp_path):
    left = [{"case_id": "a1", "score": 1, "subject": "a"},
            {"case_id": "a2", "score": "nan", "subject": "a"},
            {"case_id": "b1", "score": 3, "subject": "b"}]
    paths = tables(tmp_path, left, [dict(row, score=0) for row in left], ("case_id", "score", "subject"))
    result, _ = analyze_csv(*paths, "score", cluster_column="subject", estimand="cluster-mean", draws=100)
    assert result["pairing"]["incomplete_clusters"] == [
        {"cluster": "a", "left_rows": 2, "right_rows": 2, "paired_rows": 1}
    ]
    assert any("excluded rows from 1 cluster" in message for message in result["warnings"])


def test_nonfinite_and_empty_metrics_are_explicit_exclusions(tmp_path):
    left = [{"case_id": "a", "score": 1}, {"case_id": "both", "score": "inf"},
            {"case_id": "right", "score": 0}, {"case_id": "empty", "score": ""}]
    right = [{"case_id": "a", "score": 0}, {"case_id": "both", "score": "-inf"},
             {"case_id": "right", "score": "nan"}, {"case_id": "empty", "score": 1}]
    paths = tables(tmp_path, left, right)
    result, _ = analyze_csv(*paths, "score", draws=100)
    assert result["pairing"]["exclusion_counts"] == {
        "non_finite_both": 1, "non_finite_right": 1, "non_finite_left": 1
    }


def mixed_instance_rows():
    return [
        {"case_id": modality.lower(), "vol_f1": value, "modality": modality, "instance_label": "1"}
        for modality, value in (("CT", .2), ("MR", .4), ("PET", .6), ("Micro", .8))
    ] + [{"case_id": "semantic_us", "vol_f1": "", "modality": "US", "instance_label": "0"}]


def test_explicit_instance_population_excludes_inapplicable_us_before_macro_guard(tmp_path):
    left = mixed_instance_rows()
    right = [dict(row, vol_f1=0 if row["instance_label"] == "1" else "") for row in left]
    paths = tables(tmp_path, left, right, ("case_id", "vol_f1", "modality", "instance_label"))
    with pytest.raises(ValueError, match="removed all rows in strata: US"):
        analyze_csv(*paths, "vol_f1", strata_column="modality", estimand="modality-macro", draws=100)
    result, data = analyze_csv(*paths, "vol_f1", strata_column="modality", estimand="modality-macro",
                                filters={"instance_label": "1"}, draws=100)
    assert result["difference"]["estimate"] == .5
    assert result["difference"]["ci95"] == [.5, .5]
    assert {row["stratum"] for row in result["strata"]} == {"CT", "MR", "PET", "Micro"}
    assert len(result["strata"]) == 4
    assert all(row["weight"] == .25 for row in result["strata"])
    assert result["inputs"]["left"]["rows"] == 5
    assert result["inputs"]["left"]["eligible_rows"] == 4
    assert result["inputs"]["left"]["excluded_by_eligibility"] == {"count": 1, "ids": ["semantic_us"]}
    assert result["inputs"]["left"]["sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
    assert result["protocol"]["eligibility_filters"] == {"instance_label": "1"}
    assert result["pairing"]["excluded_ids"] == 0
    destination = tmp_path / "selected"
    write_outputs(destination, result, data)
    with (destination / "eligibility_exclusions.csv").open() as stream:
        excluded = list(csv.DictReader(stream))
    assert [row["input"] for row in excluded] == ["left", "right"]
    assert all(row["id"] == "semantic_us" for row in excluded)
    assert all(json.loads(row["mismatched_filters"]) == {"instance_label": "0"} for row in excluded)


def test_explicit_filter_preserves_genuinely_lost_eligible_modality_guard(tmp_path):
    left = mixed_instance_rows()
    left[1]["vol_f1"] = "nan"  # MR is eligible; a missing metric cannot redefine eligibility.
    right = [dict(row, vol_f1=0) for row in left]
    paths = tables(tmp_path, left, right, ("case_id", "vol_f1", "modality", "instance_label"))
    with pytest.raises(ValueError, match="removed all rows in strata: MR"):
        analyze_csv(*paths, "vol_f1", strata_column="modality", estimand="modality-macro",
                    filters={"instance_label": "1"}, draws=100)


def test_ineligible_rows_are_not_parsed_as_metrics_or_cluster_metadata(tmp_path):
    left = [{"case_id": "keep", "score": 1, "eligible": "yes", "subject": "s"},
            {"case_id": "skip", "score": "not applicable", "eligible": "no", "subject": ""}]
    right = [dict(row, score=0 if row["eligible"] == "yes" else "not a number") for row in left]
    paths = tables(tmp_path, left, right, ("case_id", "score", "eligible", "subject"))
    result, data = analyze_csv(*paths, "score", cluster_column="subject", filters={"eligible": "yes"}, draws=100)
    assert data.ids == ("keep",)
    assert result["difference"]["estimate"] == 1


def test_filter_matching_zero_eligible_rows_is_error(tmp_path):
    paths = tables(tmp_path, [{"case_id": "a", "score": 1}], [{"case_id": "a", "score": 0}])
    with pytest.raises(ValueError, match="no eligible rows"):
        analyze_csv(*paths, "score", filters={"case_id": "absent"})


def test_missing_filter_column_is_error(tmp_path):
    paths = tables(tmp_path, [{"case_id": "a", "score": 1}], [{"case_id": "a", "score": 0}])
    with pytest.raises(ValueError, match="missing columns: instance_label"):
        analyze_csv(*paths, "score", filters={"instance_label": "1"})


def test_eligible_metadata_mismatch_is_not_hidden_by_selection_or_nonfinite_value(tmp_path):
    left = [{"case_id": "a", "score": "nan", "eligible": "1", "modality": "CT"},
            {"case_id": "b", "score": 0, "eligible": "1", "modality": "CT"}]
    right = [dict(left[0], score=0, modality="MR"), dict(left[1])]
    paths = tables(tmp_path, left, right, ("case_id", "score", "eligible", "modality"))
    with pytest.raises(ValueError, match="inconsistent stratum"):
        analyze_csv(*paths, "score", strata_column="modality", estimand="modality-macro", filters={"eligible": "1"})


def test_cli_repeated_filters_use_and_before_pairing(tmp_path, capsys):
    rows = [{"case_id": "a", "score": 1, "eligible": "1", "split": "val"},
            {"case_id": "b", "score": "not a metric", "eligible": "1", "split": "test"},
            {"case_id": "c", "score": "not a metric", "eligible": "0", "split": "val"}]
    paths = tables(tmp_path, rows, [dict(row, score=0) for row in rows], ("case_id", "score", "eligible", "split"))
    destination = tmp_path / "filters"
    assert main(["--left", str(paths[0]), "--right", str(paths[1]), "--metric", "score",
                 "--filter", "eligible=1", "--filter", "split=val", "--draws", "100",
                 "--output-dir", str(destination)]) == 0
    assert json.loads(capsys.readouterr().out)["finite_pairs"] == 1
    result = json.loads((destination / "summary.json").read_text())
    assert result["protocol"]["eligibility_filters"] == {"eligible": "1", "split": "val"}
    assert result["inputs"]["left"]["excluded_by_eligibility"]["count"] == 2


@pytest.mark.parametrize("expression", ["missing_equals", "=value"])
def test_cli_invalid_filter_expression_is_error(tmp_path, expression):
    paths = tables(tmp_path, [{"case_id": "a", "score": 1}], [{"case_id": "a", "score": 0}])
    with pytest.raises(SystemExit) as error:
        main(["--left", str(paths[0]), "--right", str(paths[1]), "--metric", "score", "--filter", expression,
              "--output-dir", str(tmp_path / "bad")])
    assert error.value.code == 2
