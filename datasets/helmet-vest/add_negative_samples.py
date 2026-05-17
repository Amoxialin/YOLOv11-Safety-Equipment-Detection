import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def display_path(path: Path, base: Path) -> str:
    try:
        return path.relative_to(base).as_posix()
    except Exception:
        return path.as_posix()


def parse_ratios(raw: str):
    vals = [float(x.strip()) for x in raw.split(",")]
    if len(vals) != 3:
        raise ValueError("ratio must have 3 values, e.g. 8,1,1 or 0.8,0.1,0.1")
    s = sum(vals)
    if s <= 0:
        raise ValueError("ratio sum must be > 0")
    return [v / s for v in vals]


def iter_images(source_dirs):
    for src in source_dirs:
        if not src.exists():
            continue
        for p in src.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                yield p


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_existing_hashes(dataset_root: Path):
    hashes = set()
    all_images_dir = dataset_root / "all" / "images"
    if all_images_dir.exists():
        for p in all_images_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                hashes.add(file_sha1(p))
        return hashes

    for split in SPLITS:
        split_dir = dataset_root / split / "images"
        if not split_dir.exists():
            continue
        for p in split_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                hashes.add(file_sha1(p))
    return hashes


def split_counts(total: int, ratio):
    train_n = int(total * ratio[0])
    valid_n = int(total * ratio[1])
    test_n = total - train_n - valid_n
    return {"train": train_n, "valid": valid_n, "test": test_n}


def make_unique_name(target_dir: Path, stem: str, suffix: str, index: int):
    candidate = f"{stem}_{index:06d}{suffix}"
    while (target_dir / candidate).exists():
        index += 1
        candidate = f"{stem}_{index:06d}{suffix}"
    return candidate, index


def main():
    parser = argparse.ArgumentParser(
        description="Inject negative images into YOLO dataset splits and create empty label files."
    )
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="datasets/helmet-vest/rebuild",
        help="Dataset root containing train/valid/test folders.",
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Source folder with negative images (repeat this argument for multiple sources).",
    )
    parser.add_argument(
        "--ratio",
        type=str,
        default="8,1,1",
        help="Split ratio for train,valid,test. Example: 8,1,1",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="Maximum negatives to import. 0 means import all.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prefix",
        type=str,
        default="neg",
        help="Filename prefix for imported negatives.",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    if not dataset_root.is_absolute():
        dataset_root = Path.cwd() / dataset_root
    source_dirs = [Path(s) if Path(s).is_absolute() else Path.cwd() / s for s in args.source]
    ratio = parse_ratios(args.ratio)

    for split in SPLITS:
        ensure_dir(dataset_root / split / "images")
        ensure_dir(dataset_root / split / "labels")
    ensure_dir(dataset_root / "all" / "images")
    ensure_dir(dataset_root / "all" / "labels")
    ensure_dir(dataset_root / "negatives" / "manifests")

    existing_hashes = load_existing_hashes(dataset_root)
    rng = random.Random(args.seed)

    candidates = []
    skipped_duplicate = 0
    source_missing = []
    for src in source_dirs:
        if not src.exists():
            source_missing.append(str(src))
            continue
        for img in iter_images([src]):
            h = file_sha1(img)
            if h in existing_hashes:
                skipped_duplicate += 1
                continue
            candidates.append((img, h))
            existing_hashes.add(h)

    if not candidates:
        print("No new negative images found to import.")
        return

    rng.shuffle(candidates)
    if args.max_images > 0:
        candidates = candidates[: args.max_images]

    target_counts = split_counts(len(candidates), ratio)
    split_plan = (
        ["train"] * target_counts["train"]
        + ["valid"] * target_counts["valid"]
        + ["test"] * target_counts["test"]
    )
    rng.shuffle(split_plan)

    imported = {"train": 0, "valid": 0, "test": 0}
    idx = 0

    for (src_img, _), split in zip(candidates, split_plan):
        split_img_dir = dataset_root / split / "images"
        split_lbl_dir = dataset_root / split / "labels"
        all_img_dir = dataset_root / "all" / "images"
        all_lbl_dir = dataset_root / "all" / "labels"

        out_name, idx = make_unique_name(split_img_dir, args.prefix, src_img.suffix.lower(), idx)
        idx += 1

        dst_split_img = split_img_dir / out_name
        dst_split_lbl = split_lbl_dir / f"{Path(out_name).stem}.txt"
        dst_all_img = all_img_dir / out_name
        dst_all_lbl = all_lbl_dir / f"{Path(out_name).stem}.txt"

        shutil.copy2(src_img, dst_split_img)
        shutil.copy2(src_img, dst_all_img)
        dst_split_lbl.write_text("", encoding="utf-8")
        dst_all_lbl.write_text("", encoding="utf-8")
        imported[split] += 1

    cwd = Path.cwd()
    report = {
        "dataset_root": display_path(dataset_root, cwd),
        "sources": [display_path(p, cwd) for p in source_dirs],
        "source_missing": [display_path(Path(p), cwd) for p in source_missing],
        "ratio": {"train": ratio[0], "valid": ratio[1], "test": ratio[2]},
        "seed": args.seed,
        "max_images": args.max_images,
        "skipped_duplicate": skipped_duplicate,
        "imported_total": sum(imported.values()),
        "imported_by_split": imported,
        "filename_prefix": args.prefix,
    }

    report_path = (
        dataset_root
        / "negatives"
        / "manifests"
        / f"negative_import_report_seed{args.seed}_n{report['imported_total']}.json"
    )
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Negative sample import completed.")
    print(f"Imported total: {report['imported_total']}")
    print(
        f"train={imported['train']}, valid={imported['valid']}, test={imported['test']}, "
        f"skipped_duplicate={skipped_duplicate}"
    )
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
