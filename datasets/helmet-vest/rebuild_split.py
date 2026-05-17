import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def display_path(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except Exception:
        return path.as_posix()


def reset_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def base_key(stem: str) -> str:
    return stem.split(".rf.")[0] if ".rf." in stem else stem


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def parse_label_line(parts: List[str], valid_classes: set) -> Tuple[bool, Tuple[int, float, float, float, float], str]:
    """
    Returns:
      (is_valid, (cls, x, y, w, h), reason)
    """
    try:
        cls_id = int(float(parts[0]))
    except Exception:
        return False, (0, 0.0, 0.0, 0.0, 0.0), "bad_class"

    if cls_id not in valid_classes:
        return False, (0, 0.0, 0.0, 0.0, 0.0), "unknown_class"

    # YOLO bbox: cls x y w h
    if len(parts) == 5:
        try:
            x, y, w, h = map(float, parts[1:])
        except Exception:
            return False, (0, 0.0, 0.0, 0.0, 0.0), "bad_bbox_number"
        x, y, w, h = clamp01(x), clamp01(y), clamp01(w), clamp01(h)
        if w <= 0 or h <= 0:
            return False, (0, 0.0, 0.0, 0.0, 0.0), "nonpositive_bbox"
        return True, (cls_id, x, y, w, h), "bbox_ok"

    # Polygon: cls x1 y1 x2 y2 ... xN yN  => convert to bbox
    # valid polygon has odd length >= 7 and (len-1) % 2 == 0
    if len(parts) >= 7 and (len(parts) - 1) % 2 == 0:
        coords = []
        try:
            for i in range(1, len(parts), 2):
                px = float(parts[i])
                py = float(parts[i + 1])
                coords.append((clamp01(px), clamp01(py)))
        except Exception:
            return False, (0, 0.0, 0.0, 0.0, 0.0), "bad_polygon_number"

        xs = [p[0] for p in coords]
        ys = [p[1] for p in coords]
        xmin, xmax = min(xs), max(xs)
        ymin, ymax = min(ys), max(ys)
        w = xmax - xmin
        h = ymax - ymin
        if w <= 0 or h <= 0:
            return False, (0, 0.0, 0.0, 0.0, 0.0), "nonpositive_polygon_bbox"
        x = (xmin + xmax) / 2.0
        y = (ymin + ymax) / 2.0
        return True, (cls_id, x, y, w, h), "polygon_to_bbox"

    return False, (0, 0.0, 0.0, 0.0, 0.0), "unsupported_format"


def read_and_clean_label(label_path: Path, valid_classes: set):
    cleaned = []
    stats = Counter()

    if not label_path.exists():
        stats["missing_label"] += 1
        return cleaned, stats

    raw = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        stats["empty_label"] += 1
        return cleaned, stats

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        ok, parsed, reason = parse_label_line(parts, valid_classes)
        if ok:
            cls_id, x, y, w, h = parsed
            cleaned.append((cls_id, x, y, w, h))
            stats[reason] += 1
        else:
            stats[reason] += 1

    return cleaned, stats


def label_composition(cleaned: List[Tuple[int, float, float, float, float]]) -> str:
    has_helmet = any(cls_id == 0 for cls_id, *_ in cleaned)
    has_vest = any(cls_id == 1 for cls_id, *_ in cleaned)
    if has_helmet and has_vest:
        return "both"
    if has_helmet:
        return "only_helmet"
    if has_vest:
        return "only_vest"
    return "none"


def write_label_file(path: Path, cleaned: List[Tuple[int, float, float, float, float]]) -> None:
    if not cleaned:
        path.write_text("", encoding="utf-8")
        return
    lines = [f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for cls_id, x, y, w, h in cleaned]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def assign_groups_811(groups: Dict[str, List[dict]], seed: int):
    """
    Group-safe split:
    - Same base key always stays in same split.
    - Split by number of samples (not only number of groups), target 8:1:1.
    """
    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)

    total = sum(len(v) for _, v in group_items)
    targets = {
        "train": int(round(total * 0.8)),
        "valid": int(round(total * 0.1)),
        "test": total - int(round(total * 0.8)) - int(round(total * 0.1)),
    }
    counts = {"train": 0, "valid": 0, "test": 0}
    assignment = {}

    for base, items in group_items:
        size = len(items)
        deficits = {s: targets[s] - counts[s] for s in counts}

        positive = [s for s in counts if deficits[s] > 0]
        if positive:
            # choose split with deficit closest to group size
            chosen = min(positive, key=lambda s: abs(deficits[s] - size))
        else:
            # all full-ish: choose least overflow
            chosen = min(counts.keys(), key=lambda s: counts[s] - targets[s])

        assignment[base] = chosen
        counts[chosen] += size

    return assignment, counts, targets


def main():
    parser = argparse.ArgumentParser(description="Merge + clean + re-split helmet-vest dataset into 8:1:1.")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Dataset root containing train/valid/test directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Default: <dataset-root>/rebuild",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible split.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    if not dataset_root.is_absolute():
        dataset_root = (Path.cwd() / dataset_root)
    output_root = Path(args.output_dir) if args.output_dir else (dataset_root / "rebuild")
    if not output_root.is_absolute():
        output_root = (Path.cwd() / output_root)
    valid_classes = {0, 1}

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    # Prepare output folders
    reset_dir(output_root)
    merged_images = output_root / "all" / "images"
    merged_labels = output_root / "all" / "labels"
    ensure_dir(merged_images)
    ensure_dir(merged_labels)
    for s in SPLITS:
        ensure_dir(output_root / s / "images")
        ensure_dir(output_root / s / "labels")

    # Read, clean, merge
    merged_entries = []
    merge_stats = Counter()
    seen_names = set()
    per_split_read = {s: Counter() for s in SPLITS}

    for split in SPLITS:
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            merge_stats["missing_split_dir"] += 1
            continue

        for img_path in img_dir.iterdir():
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            per_split_read[split]["images_scanned"] += 1

            src_label = lbl_dir / f"{img_path.stem}.txt"
            cleaned, label_stats = read_and_clean_label(src_label, valid_classes)
            per_split_read[split].update(label_stats)

            # normalize filename collisions
            out_img_name = img_path.name
            out_lbl_name = f"{img_path.stem}.txt"
            if out_img_name in seen_names:
                out_img_name = f"{split}__{img_path.name}"
                out_lbl_name = f"{split}__{img_path.stem}.txt"
                merge_stats["renamed_on_collision"] += 1
            seen_names.add(out_img_name)

            dst_img = merged_images / out_img_name
            dst_lbl = merged_labels / out_lbl_name

            shutil.copy2(img_path, dst_img)
            write_label_file(dst_lbl, cleaned)

            composition = label_composition(cleaned)
            merged_entries.append(
                {
                    "image_name": out_img_name,
                    "label_name": out_lbl_name,
                    "base_key": base_key(img_path.stem),
                    "composition": composition,
                    "instances": len(cleaned),
                }
            )
            merge_stats["merged_samples"] += 1

    if not merged_entries:
        raise RuntimeError("No samples merged. Please check dataset structure.")

    # Group-safe split by base key
    groups = defaultdict(list)
    for e in merged_entries:
        groups[e["base_key"]].append(e)

    assignment, split_counts, split_targets = assign_groups_811(groups, args.seed)

    # Copy into train/valid/test
    final_split_stats = {s: Counter() for s in SPLITS}
    for base, items in groups.items():
        split = assignment[base]
        for e in items:
            src_img = merged_images / e["image_name"]
            src_lbl = merged_labels / e["label_name"]
            dst_img = output_root / split / "images" / e["image_name"]
            dst_lbl = output_root / split / "labels" / e["label_name"]
            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_lbl, dst_lbl)

            final_split_stats[split]["images"] += 1
            final_split_stats[split]["labels"] += 1
            final_split_stats[split][f"comp_{e['composition']}"] += 1
            final_split_stats[split]["instances"] += e["instances"]

    # Write data.yaml for the new split
    data_yaml = output_root / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                "path: .",
                "train: train/images",
                "val: valid/images",
                "test: test/images",
                "",
                "nc: 2",
                "names:",
                "  0: helmet",
                "  1: vest",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # Summary report
    cwd = Path.cwd()
    summary = {
        "dataset_root": display_path(dataset_root, cwd),
        "output_root": display_path(output_root, cwd),
        "seed": args.seed,
        "merge_stats": dict(merge_stats),
        "per_split_read": {k: dict(v) for k, v in per_split_read.items()},
        "group_count": len(groups),
        "split_targets_by_samples": split_targets,
        "split_counts_by_samples": split_counts,
        "final_split_stats": {k: dict(v) for k, v in final_split_stats.items()},
        "notes": [
            "Non-5-column polygon labels are converted to YOLO bbox.",
            "Unsupported or invalid label lines are skipped.",
            "Same base_key samples are forced into the same split to reduce leakage.",
        ],
    }
    summary_path = output_root / "split_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Rebuild complete.")
    print(f"Output root: {output_root}")
    print(f"Summary: {summary_path}")
    for s in SPLITS:
        d = final_split_stats[s]
        print(
            f"{s}: images={d.get('images', 0)}, instances={d.get('instances', 0)}, "
            f"only_helmet={d.get('comp_only_helmet', 0)}, only_vest={d.get('comp_only_vest', 0)}, "
            f"both={d.get('comp_both', 0)}, none={d.get('comp_none', 0)}"
        )


if __name__ == "__main__":
    main()
