#!/usr/bin/env python3
"""Create an explicit-case qualitative report from prepared numeric volumes.

Case IDs are selected by the user; the default slice is the geometric middle of the
chosen axis, independent of annotations, predictions, or performance scores.
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from drsam3.metrics import (load_manifest, load_numeric_volume, physical_protocol,
                            validate_label_volume)


def make_report(manifest, predictions, model, case_ids, output_dir, axis="z", slice_index=None):
    """Render selected case IDs in supplied order and return their report records."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    manifest, predictions, output_dir = Path(manifest), Path(predictions), Path(output_dir)
    if not case_ids or len(case_ids) != len(set(case_ids)):
        raise ValueError("Select at least one distinct case ID explicitly")
    cases = {row["case_id"]: row for row in load_manifest(manifest)}
    missing = set(case_ids) - cases.keys()
    if missing:
        raise ValueError(f"Selected case IDs absent from manifest: {sorted(missing)}")
    axis_index = "zyx".index(axis)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for case_id in case_ids:
        row = cases[case_id]
        record = {"case_id": case_id, "model": model,
                  "reference_kind": row.get("reference_kind", "unspecified"),
                  "axis": axis, "selection": "explicit_case_ids", "status": "ok"}
        figure = None
        try:
            paths = {}
            for name in ("image_path", "label_path"):
                value = row.get(name)
                if not value:
                    raise ValueError(f"Manifest requires {name} for {case_id}")
                path = Path(value)
                paths[name] = path if path.is_absolute() else manifest.parent / path
            image = load_numeric_volume(paths["image_path"], ("imgs", "image"))
            gt = validate_label_volume(load_numeric_volume(paths["label_path"], ("gts", "segs", "masks")),
                                       "ground truth")
            pred = validate_label_volume(load_numeric_volume(predictions / f"{case_id}.npz", ("segs",)),
                                         "prediction")
            if image.ndim != 3 or image.shape != gt.shape or pred.shape != gt.shape:
                raise ValueError("Image, reference, and prediction must share one 3D ZYX shape")
            spacing, _, spacing_unit = physical_protocol(row)
            remaining_axes = [i for i in range(3) if i != axis_index]
            aspect = spacing[remaining_axes[0]] / spacing[remaining_axes[1]]
            record.update(spacing=list(spacing), spacing_unit=spacing_unit)
            index = image.shape[axis_index] // 2 if slice_index is None else slice_index
            if not 0 <= index < image.shape[axis_index]:
                raise ValueError(f"Slice {index} outside axis {axis} of size {image.shape[axis_index]}")
            record.update(slice_index=int(index), slice_selection=(
                "geometric_middle" if slice_index is None else "explicit_index"))
            image_slice = np.take(image, index, axis=axis_index)
            gt_slice = np.take(gt, index, axis=axis_index)
            pred_slice = np.take(pred, index, axis=axis_index)
            low, high = np.percentile(image_slice, (1, 99))
            if low == high:
                high = low + 1
            figure, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
            # Shared categorical colors preserve label identity across GT/pred.
            labels = np.union1d(gt_slice[gt_slice > 0], pred_slice[pred_slice > 0])
            for ax, title, overlay in zip(axes, ("Image", "Reference", model),
                                           (None, gt_slice, pred_slice)):
                ax.imshow(image_slice, cmap="gray", vmin=low, vmax=high, aspect=aspect)
                if overlay is not None and labels.size:
                    colors = np.zeros((*overlay.shape, 4), dtype=float)
                    for label in labels:
                        # Deterministic color assignment, including large IDs.
                        color = plt.get_cmap("hsv")((int(label) * 0.61803398875) % 1)
                        colors[overlay == label] = (*color[:3], 0.5)
                    ax.imshow(colors, aspect=aspect)
                ax.set_title(title)
                ax.axis("off")
            reference = str(record["reference_kind"])
            figure.suptitle(f"{case_id} | {axis.upper()}={index} | reference: {reference}")
            png = f"{case_id}.png"
            figure.savefig(output_dir / png, dpi=160)
            record["image"] = png
        except (OSError, ValueError, TypeError) as error:
            record.update(status="error", error=str(error))
        finally:
            if figure is not None:
                plt.close(figure)
        records.append(record)
    (output_dir / "selected_cases.json").write_text(
        json.dumps({"cases": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    sections = []
    for record in records:
        title = html.escape(record["case_id"])
        ref = html.escape(str(record["reference_kind"]))
        if record["status"] == "ok":
            image_name = html.escape(record["image"], quote=True)
            body = f'<img src="{image_name}" alt="{title} image, reference, and prediction">'
        else:
            body = f'<p class="error">{html.escape(record["error"])}</p>'
        sections.append(f"<section><h2>{title}</h2><p>Reference: {ref}</p>{body}</section>")
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>DrSAM3 qualitative report</title><style>'
        'body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;line-height:1.5}'
        'img{max-width:100%;height:auto}section{border-top:1px solid #ddd;margin-top:28px}'
        '.error{color:#a00}</style><h1>DrSAM3 qualitative report</h1>'
        '<p>Cases were explicitly selected; default slices are geometric midpoints. '
        'Automatic (silver) references are not manual ground truth.</p>'
        + "".join(sections) + "</html>"
    )
    (output_dir / "index.html").write_text(document, encoding="utf-8")
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--case-ids", nargs="+", required=True,
                        help="Explicit case IDs in report order; no automatic score selection")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--axis", choices=tuple("zyx"), default="z")
    parser.add_argument("--slice-index", type=int,
                        help="Optional fixed index; default is the geometric middle slice")
    args = parser.parse_args(argv)
    try:
        records = make_report(args.manifest, args.predictions, args.model, args.case_ids,
                              args.output_dir, args.axis, args.slice_index)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    failed = sum(record["status"] != "ok" for record in records)
    print(json.dumps({"selected_cases": len(records), "errors": failed,
                      "report": str(args.output_dir / "index.html")}))
    return 2 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
