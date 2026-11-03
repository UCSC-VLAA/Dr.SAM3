"""Paired bootstrap confidence intervals for the difference between two models.

All effects are left minus right and metrics keep the units used in the input
CSV files. Intervals describe evaluation-set sampling uncertainty only.

Supported estimands:
* ``case-mean``: equal row weights; optionally resample complete clusters.
* ``cluster-mean``: equal weights for cluster means, resampling whole clusters.
* ``modality-macro``: equal stratum weights, resampling independently within
  each stratum; optional complete clusters must belong to exactly one stratum.

The cluster version of case-mean uses the mean over all sampled rows, so a
larger cluster contributes more rows. It differs from cluster-mean when cluster
sizes differ. A strata column is supported only for modality-macro to avoid
silently changing the requested estimand.

Eligibility must be selected explicitly, for example ``--filter instance_label=1``
for instance metrics in a mixed semantic/instance CSV. Filters apply before
metric parsing and finite pairing. Nonfinite metric values never determine
whether a row or modality belongs to the eligible population.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_DRAWS = 10_000
DEFAULT_SEED = 20_260_725
ESTIMANDS = ("case-mean", "modality-macro", "cluster-mean")
NOTICE = "Percentile intervals over paired resamples of the evaluation set; not training-seed variance."


@dataclass(frozen=True)
class MetricRow:
    identifier: str
    value: float
    stratum: str | None = None
    cluster: str | None = None


@dataclass(frozen=True)
class MetricTable:
    rows: dict[str, MetricRow]
    sha256: str
    path: str
    filters: dict[str, str] = field(default_factory=dict)
    eligibility_exclusions: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class PairedData:
    """Finite matched rows and an audit trail for every excluded identifier."""

    ids: tuple[str, ...]
    left: np.ndarray
    right: np.ndarray
    strata: tuple[str, ...] | None
    clusters: tuple[str, ...] | None
    exclusions: tuple[dict[str, Any], ...]
    left_table: MetricTable
    right_table: MetricTable


def read_metric_csv(
    path: str | Path,
    metric: str,
    id_column: str,
    strata_column: str | None = None,
    cluster_column: str | None = None,
    filters: dict[str, str] | None = None,
) -> MetricTable:
    """Select an explicit population, then validate its metrics and metadata.

    Filter comparisons use stripped, case-sensitive text equality and combine
    with AND. The original file hash covers eligible and ineligible rows alike.
    """
    filters = _normalize_filters(filters)
    source = Path(path)
    payload = source.read_bytes()
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")))
    headers = reader.fieldnames
    if not headers or len(set(headers)) != len(headers):
        raise ValueError(f"{source}: missing or duplicate CSV column names")
    required = [name for name in (metric, id_column, strata_column, cluster_column) if name]
    required.extend(filters)
    missing = sorted(set(required) - set(headers))
    if missing:
        raise ValueError(f"{source}: missing columns: {', '.join(missing)}")
    rows: dict[str, MetricRow] = {}
    eligibility_exclusions: list[dict[str, Any]] = []
    for line, row in enumerate(reader, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"{source}:{line}: malformed CSV row")
        identifier = row[id_column].strip()
        mismatches = {column: row[column].strip() for column, expected in filters.items()
                      if row[column].strip() != expected}
        if mismatches:
            eligibility_exclusions.append({"id": identifier, "line": line, "mismatched_filters": mismatches})
            continue
        if not identifier:
            raise ValueError(f"{source}:{line}: empty identifier")
        if identifier in rows:
            raise ValueError(f"{source}:{line}: duplicate identifier {identifier!r}")
        raw = row[metric].strip()
        if raw.lower() in {"", "na", "n/a", "null", "none"}:
            value = math.nan
        else:
            try:
                value = float(raw)
            except ValueError as error:
                raise ValueError(f"{source}:{line}: invalid metric {raw!r}") from error
        metadata: list[str | None] = []
        for column in (strata_column, cluster_column):
            entry = row[column].strip() if column else None
            if column and not entry:
                raise ValueError(f"{source}:{line}: empty {column!r} metadata")
            metadata.append(entry)
        rows[identifier] = MetricRow(identifier, value, *metadata)
    if not rows:
        raise ValueError(f"{source}: no eligible rows remain")
    return MetricTable(rows, hashlib.sha256(payload).hexdigest(), str(source.resolve()),
                       filters, tuple(eligibility_exclusions))


def _normalize_filters(filters: dict[str, str] | None) -> dict[str, str]:
    if filters is None:
        return {}
    if not isinstance(filters, dict):
        raise ValueError("filters must map CSV column names to text values")
    result: dict[str, str] = {}
    for column, expected in filters.items():
        if not isinstance(column, str) or not column.strip() or not isinstance(expected, str):
            raise ValueError("filters must map nonempty CSV column names to text values")
        name = column.strip()
        if name in result:
            raise ValueError(f"duplicate eligibility filter column: {name}")
        result[name] = expected.strip()
    return dict(sorted(result.items()))


def pair_tables(left: MetricTable, right: MetricTable) -> PairedData:
    """Use the finite ID intersection; check metadata before filtering metrics."""
    if left.filters != right.filters:
        raise ValueError("inputs must use the same explicit eligibility filters")
    common = sorted(left.rows.keys() & right.rows.keys())
    for identifier in common:
        lhs, rhs = left.rows[identifier], right.rows[identifier]
        if lhs.stratum != rhs.stratum:
            raise ValueError(f"{identifier!r}: inconsistent stratum between inputs")
        if lhs.cluster != rhs.cluster:
            raise ValueError(f"{identifier!r}: inconsistent cluster between inputs")
    # Check every eligible input, including nonfinite/unpaired rows: a cluster
    # cannot move strata. Explicitly ineligible rows are outside this population.
    cluster_strata: dict[str, str | None] = {}
    for table in (left, right):
        for row in table.rows.values():
            if row.cluster is not None:
                if row.cluster in cluster_strata and cluster_strata[row.cluster] != row.stratum:
                    raise ValueError(f"cluster {row.cluster!r} belongs to multiple strata")
                cluster_strata[row.cluster] = row.stratum

    kept: list[str] = []
    exclusions: list[dict[str, Any]] = []
    for identifier in sorted(left.rows.keys() | right.rows.keys()):
        lhs, rhs = left.rows.get(identifier), right.rows.get(identifier)
        if lhs is None:
            reason = "missing_left"
        elif rhs is None:
            reason = "missing_right"
        elif not math.isfinite(lhs.value) and not math.isfinite(rhs.value):
            reason = "non_finite_both"
        elif not math.isfinite(lhs.value):
            reason = "non_finite_left"
        elif not math.isfinite(rhs.value):
            reason = "non_finite_right"
        else:
            kept.append(identifier)
            continue
        exclusions.append(
            {
                "id": identifier,
                "reason": reason,
                "left_value": _audit_value(lhs),
                "right_value": _audit_value(rhs),
                "left_stratum": lhs.stratum if lhs else None,
                "right_stratum": rhs.stratum if rhs else None,
                "left_cluster": lhs.cluster if lhs else None,
                "right_cluster": rhs.cluster if rhs else None,
            }
        )
    if not kept:
        raise ValueError("no finite matched pairs remain")
    left_rows = [left.rows[identifier] for identifier in kept]
    has_strata = left_rows[0].stratum is not None
    has_clusters = left_rows[0].cluster is not None
    return PairedData(
        tuple(kept),
        np.array([row.value for row in left_rows], dtype=np.float64),
        np.array([right.rows[identifier].value for identifier in kept], dtype=np.float64),
        tuple(row.stratum for row in left_rows) if has_strata else None,
        tuple(row.cluster for row in left_rows) if has_clusters else None,
        tuple(exclusions),
        left,
        right,
    )


def _audit_value(row: MetricRow | None) -> str | None:
    if row is None:
        return None
    return format(row.value, ".17g")


def _validate_protocol(data: PairedData, estimand: str, draws: int, seed: int) -> None:
    if estimand not in ESTIMANDS:
        raise ValueError(f"unsupported estimand: {estimand!r}")
    if isinstance(draws, bool) or not isinstance(draws, int) or draws < 2:
        raise ValueError("draws must be an integer of at least 2")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if estimand == "modality-macro" and data.strata is None:
        raise ValueError("modality-macro requires a strata column")
    if estimand == "modality-macro":
        expected = {
            row.stratum for table in (data.left_table, data.right_table)
            for row in table.rows.values()
        }
        missing_strata = expected - set(data.strata)
        if missing_strata:
            names = ", ".join(sorted(missing_strata))
            raise ValueError(f"finite pairing removed all rows in strata: {names}")
    if estimand != "modality-macro" and data.strata is not None:
        raise ValueError("a strata column is supported only for modality-macro")
    if estimand == "cluster-mean" and data.clusters is None:
        raise ValueError("cluster-mean requires a cluster column")


def _group_units(
    left: np.ndarray, right: np.ndarray, clusters: Sequence[str] | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sufficient statistics retain every matched row in each sampled cluster."""
    if clusters is None:
        return left.copy(), right.copy(), np.ones(len(left), dtype=np.int64)
    names = sorted(set(clusters))
    lookup = {name: index for index, name in enumerate(names)}
    indices = np.array([lookup[name] for name in clusters], dtype=np.int64)
    counts = np.bincount(indices, minlength=len(names))
    left_sums = np.bincount(indices, weights=left, minlength=len(names))
    right_sums = np.bincount(indices, weights=right, minlength=len(names))
    return left_sums, right_sums, counts


def _resample_group(
    left: np.ndarray,
    right: np.ndarray,
    clusters: Sequence[str] | None,
    cluster_mean: bool,
    draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, float, float, int]:
    left_sums, right_sums, counts = _group_units(left, right, clusters)
    if cluster_mean:
        left_sums = left_sums / counts
        right_sums = right_sums / counts
        counts = np.ones_like(counts)
    n_units = len(counts)
    left_draws = np.empty(draws, dtype=np.float64)
    right_draws = np.empty(draws, dtype=np.float64)
    # Bound index memory on large cohorts without changing the draw sequence.
    batch_size = max(1, min(512, 1_000_000 // n_units))
    for start in range(0, draws, batch_size):
        stop = min(start + batch_size, draws)
        sampled = rng.integers(0, n_units, size=(stop - start, n_units))
        denominator = counts[sampled].sum(axis=1)
        left_draws[start:stop] = left_sums[sampled].sum(axis=1) / denominator
        right_draws[start:stop] = right_sums[sampled].sum(axis=1) / denominator
    return (
        left_draws,
        right_draws,
        float(left_sums.sum() / counts.sum()),
        float(right_sums.sum() / counts.sum()),
        n_units,
    )


def paired_bootstrap(
    data: PairedData,
    estimand: str = "case-mean",
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Return percentile confidence intervals and a reproducible pairing audit."""
    _validate_protocol(data, estimand, draws, seed)
    rng = np.random.default_rng(seed)
    groups = sorted(set(data.strata)) if data.strata is not None else [None]
    left_draws = np.zeros(draws, dtype=np.float64)
    right_draws = np.zeros(draws, dtype=np.float64)
    left_point = right_point = 0.0
    strata_summary: list[dict[str, Any]] = []
    warnings: list[str] = []
    weight = 1.0 / len(groups)
    for group in groups:
        indices = (
            np.array([i for i, value in enumerate(data.strata) if value == group])
            if group is not None
            else np.arange(len(data.ids))
        )
        clusters = tuple(data.clusters[i] for i in indices) if data.clusters is not None else None
        lhs, rhs, lp, rp, n_units = _resample_group(
            data.left[indices], data.right[indices], clusters,
            estimand == "cluster-mean", draws, rng,
        )
        left_draws += weight * lhs
        right_draws += weight * rhs
        left_point += weight * lp
        right_point += weight * rp
        strata_summary.append(
            {"stratum": group, "rows": len(indices), "resampling_units": n_units, "weight": weight,
             "left_mean": lp, "right_mean": rp, "difference": lp - rp}
        )
        if n_units < 3:
            warnings.append(
                f"{group if group is not None else 'cohort'} has only {n_units} resampling "
                "unit(s); percentile interval precision is limited."
            )
    difference_draws = left_draws - right_draws
    exclusions: dict[str, int] = {}
    for row in data.exclusions:
        exclusions[row["reason"]] = exclusions.get(row["reason"], 0) + 1
    cluster_sizes = []
    incomplete_clusters: list[dict[str, Any]] = []
    if data.clusters is not None:
        cluster_sizes = [data.clusters.count(cluster) for cluster in sorted(set(data.clusters))]
        # Pairing can drop single rows (e.g. one session) from a cluster; report it.
        all_clusters = {
            row.cluster for table in (data.left_table, data.right_table)
            for row in table.rows.values()
        }
        for cluster in sorted(all_clusters):
            left_count = sum(row.cluster == cluster for row in data.left_table.rows.values())
            right_count = sum(row.cluster == cluster for row in data.right_table.rows.values())
            paired_count = data.clusters.count(cluster)
            if paired_count != left_count or paired_count != right_count:
                incomplete_clusters.append(
                    {"cluster": cluster, "left_rows": left_count,
                     "right_rows": right_count, "paired_rows": paired_count}
                )
        if incomplete_clusters:
            warnings.append(
                f"Finite ID pairing excluded rows from {len(incomplete_clusters)} cluster(s); "
                "cluster resampling uses the remaining paired rows only."
            )
    return {
        "schema_version": 1,
        "status": "completed",
        "notice": NOTICE,
        "inputs": {
            "left": _input_summary(data.left_table),
            "right": _input_summary(data.right_table),
        },
        "protocol": {
            "estimand": estimand,
            "pairing": "finite intersection of unique IDs; paired rows resampled together",
            "eligibility_filters": data.left_table.filters,
            "eligibility_policy": "explicit text equality before metric parsing and finite pairing; never inferred from metric values",
            "difference_direction": "left_minus_right",
            "generator": "numpy.random.default_rng",
            "bit_generator": rng.bit_generator.__class__.__name__,
            "numpy_version": np.__version__,
            "seed": seed,
            "draws": draws,
            "interval": "percentile",
            "percentiles": [2.5, 97.5],
            "quantile_method": "linear",
            "resampling_unit": "cluster" if data.clusters is not None else "row",
            "within_stratum_estimator": "equal cluster means" if estimand == "cluster-mean" else "row mean",
            "strata_weighting": "equal fixed weights" if estimand == "modality-macro" else None,
        },
        "pairing": {
            "finite_pairs": len(data.ids),
            "excluded_ids": len(data.exclusions),
            "exclusion_counts": exclusions,
            "clusters": len(set(data.clusters)) if data.clusters is not None else None,
            "cluster_size_min": min(cluster_sizes) if cluster_sizes else None,
            "cluster_size_max": max(cluster_sizes) if cluster_sizes else None,
            "incomplete_clusters": incomplete_clusters,
        },
        "strata": strata_summary,
        "left": _interval_summary(left_point, left_draws),
        "right": _interval_summary(right_point, right_draws),
        "difference": _interval_summary(left_point - right_point, difference_draws),
        "warnings": warnings,
    }


def _interval_summary(point: float, samples: np.ndarray) -> dict[str, Any]:
    low, high = np.percentile(samples, [2.5, 97.5], method="linear")
    return {"estimate": point, "ci95": [float(low), float(high)],
            "bootstrap_standard_error": float(samples.std(ddof=1))}


def _input_summary(table: MetricTable) -> dict[str, Any]:
    return {"path": table.path, "sha256": table.sha256,
            "rows": len(table.rows) + len(table.eligibility_exclusions),
            "eligible_rows": len(table.rows), "filters": table.filters,
            "excluded_by_eligibility": {
                "count": len(table.eligibility_exclusions),
                "ids": [row["id"] for row in table.eligibility_exclusions],
            }}


def analyze_csv(
    left: str | Path,
    right: str | Path,
    metric: str,
    id_column: str = "case_id",
    strata_column: str | None = None,
    cluster_column: str | None = None,
    estimand: str = "case-mean",
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
    filters: dict[str, str] | None = None,
) -> tuple[dict[str, Any], PairedData]:
    """Select eligibility, pair, and bootstrap using explicit column choices."""
    if not metric or not id_column:
        raise ValueError("metric and id_column must be nonempty")
    if metric in {id_column, strata_column, cluster_column}:
        raise ValueError("metric column must differ from identifier and metadata columns")
    lhs = read_metric_csv(left, metric, id_column, strata_column, cluster_column, filters)
    rhs = read_metric_csv(right, metric, id_column, strata_column, cluster_column, filters)
    data = pair_tables(lhs, rhs)
    summary = paired_bootstrap(data, estimand, draws, seed)
    summary["columns"] = {"metric": metric, "id": id_column,
                          "strata": strata_column, "cluster": cluster_column}
    return summary, data


def write_outputs(output_dir: str | Path, summary: dict[str, Any], data: PairedData) -> None:
    """Write a summary, exact paired rows, and excluded-ID audit as plain files."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (destination / "paired.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "left", "right", "difference", "stratum", "cluster"])
        writer.writeheader()
        for i, identifier in enumerate(data.ids):
            writer.writerow(
                {"id": identifier, "left": format(data.left[i], ".17g"),
                 "right": format(data.right[i], ".17g"),
                 "difference": format(data.left[i] - data.right[i], ".17g"),
                 "stratum": data.strata[i] if data.strata is not None else None,
                 "cluster": data.clusters[i] if data.clusters is not None else None}
            )
    fields = ["id", "reason", "left_value", "right_value", "left_stratum", "right_stratum",
              "left_cluster", "right_cluster"]
    with (destination / "exclusions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data.exclusions)
    with (destination / "eligibility_exclusions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["input", "id", "line", "mismatched_filters"])
        writer.writeheader()
        for side, table in (("left", data.left_table), ("right", data.right_table)):
            for row in table.eligibility_exclusions:
                writer.writerow({"input": side, **row,
                                 "mismatched_filters": json.dumps(row["mismatched_filters"], sort_keys=True)})


def _parse_filters(expressions: Sequence[str]) -> dict[str, str]:
    filters: dict[str, str] = {}
    for expression in expressions:
        column, separator, value = expression.partition("=")
        if not separator or not column.strip():
            raise ValueError("--filter requires COLUMN=VALUE")
        name = column.strip()
        if name in filters:
            raise ValueError(f"duplicate eligibility filter column: {name}")
        filters[name] = value.strip()
    return filters


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--left", type=Path, required=True, help="CSV for the first model")
    parser.add_argument("--right", type=Path, required=True, help="CSV for the reference model")
    parser.add_argument("--metric", required=True, help="metric column, in the same units in both CSVs")
    parser.add_argument("--filter", action="append", default=[], metavar="COLUMN=VALUE",
                        help="explicit eligible population; repeat for AND text equality before metric parsing")
    parser.add_argument("--id-column", default="case_id", help="unique matched row ID (default: case_id)")
    parser.add_argument("--strata-column", help="required only for equal modality-macro means")
    parser.add_argument("--cluster-column", help="resample complete subjects/sequences")
    parser.add_argument("--estimand", choices=ESTIMANDS, default="case-mean")
    parser.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        summary, data = analyze_csv(
            args.left, args.right, args.metric, args.id_column, args.strata_column,
            args.cluster_column, args.estimand, args.draws, args.seed,
            filters=_parse_filters(args.filter),
        )
        write_outputs(args.output_dir, summary, data)
    except (OSError, UnicodeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"output_dir": str(args.output_dir.resolve()),
                      "finite_pairs": len(data.ids), "difference": summary["difference"]}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
