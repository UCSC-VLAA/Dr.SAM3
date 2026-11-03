"""Generic 2D eval for detector checkpoints on COCO-format val data."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval import evaluate
from dataloader import InstanceMultiLabelCVPRDataLoaderForCOCOProcessedData

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--coco_root", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--modality", default=None, help="Single modality to eval; if omitted, eval all")
parser.add_argument("--shard_id", type=int, default=0)
parser.add_argument("--num_shards", type=int, default=1)
parser.add_argument("--use_modality_prefix", action="store_true",
                    help="Prepend the modality tag to every text prompt "
                         "(must match the training-side flag)")
args = parser.parse_args()


class ShardedLoader:
    """Wraps a loader to only expose every num_shards-th item starting at shard_id."""
    def __init__(self, loader, shard_id, num_shards):
        self.loader = loader
        self.indices = list(range(shard_id, len(loader), num_shards))
    def __len__(self):
        return len(self.indices)
    def get_item(self, i, slice_idx=None):
        return self.loader.get_item(self.indices[i], slice_idx=slice_idx)

coco_root = Path(args.coco_root)
val_img = coco_root / "val_images"
val_ann = coco_root / "annotations" / "val.coco.json"
out_root = Path(args.output_dir)
out_root.mkdir(parents=True, exist_ok=True)

if args.modality:
    modalities = [args.modality]
else:
    modalities = sorted([p.name for p in val_img.iterdir() if p.is_dir()])

print(f"Checkpoint: {args.checkpoint}")
print(f"COCO root: {args.coco_root}")
print(f"Modalities: {modalities}")

per_mod = {}
for mod in modalities:
    print(f"\n===== {mod} =====")
    raw_loader = InstanceMultiLabelCVPRDataLoaderForCOCOProcessedData(
        val_path=str(val_img), val_annotation_path=str(val_ann), modality=mod,
        use_modality_prefix=args.use_modality_prefix)
    if args.num_shards > 1:
        loader = ShardedLoader(raw_loader, args.shard_id, args.num_shards)
        print(f"  Shard {args.shard_id}/{args.num_shards}: {len(loader)}/{len(raw_loader)} samples")
    else:
        loader = raw_loader
    exp_dir = out_root / mod if args.num_shards == 1 else out_root / mod / f"shard_{args.shard_id}_of_{args.num_shards}"
    exp_dir.mkdir(parents=True, exist_ok=True)
    evaluate(loader, exp_name=str(exp_dir), model_checkpoint=args.checkpoint,
             visualize_save_dir="vis", rgb_mode="pil", use_bbox_geometric=False)
    csv_path = exp_dir / "text_prompt_dice_scores.csv"
    if csv_path.exists():
        with open(csv_path) as f:
            rows = list(csv.reader(f))
        if len(rows) >= 2 and rows[1] and rows[0]:
            try:
                idx = rows[0].index("all_dice")
                per_mod[mod] = float(rows[1][idx])
            except (ValueError, IndexError):
                per_mod[mod] = None

print("\n\n===== SUMMARY =====")
shard_suffix = f"_shard_{args.shard_id}_of_{args.num_shards}" if args.num_shards > 1 else ""
summary_path = out_root / f"modality_summary{'_' + args.modality if args.modality else ''}{shard_suffix}.csv"
with summary_path.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["modality", "mean_dice"])
    for m in modalities:
        v = per_mod.get(m)
        print(f"  {m}: {v}")
        w.writerow([m, v if v is not None else ""])
print(f"Saved summary to {summary_path}")
