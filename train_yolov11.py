import multiprocessing
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "helmet-vest" / "rebuild"
DATA_YAML = DATASET_ROOT / "data.yaml"
NEGATIVE_IMPORT_SCRIPT = PROJECT_ROOT / "datasets" / "helmet-vest" / "add_negative_samples.py"
SAVE_MODELS_DIR = PROJECT_ROOT / "runs" / "train"

# 避免 Windows 用户目录权限导致 Ultralytics settings.json 读写失败
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".yolo_cfg"))

from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")
NEGATIVE_PREFIX = "neg_"
AUTO_IMPORT_NEGATIVES = True
NEGATIVE_RATIO_LOW = 0.10
NEGATIVE_RATIO_HIGH = 0.20

NEGATIVE_SOURCE_CANDIDATES = (
    DATASET_ROOT / "negetives" / "inbox" / "images",
    DATASET_ROOT / "negetives" / "hard_mining" / "images",
)


def iter_images(folder: Path) -> Iterable[Path]:
    if not folder.exists():
        return []
    return (
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )


def resolve_negative_sources() -> List[Path]:
    existing: List[Path] = []
    seen = set()
    for src in NEGATIVE_SOURCE_CANDIDATES:
        if not src.exists():
            continue
        if not any(True for _ in iter_images(src)):
            continue
        key = str(src.resolve())
        if key not in seen:
            existing.append(src.resolve())
            seen.add(key)
    return existing


def import_negatives_if_needed(dataset_root: Path, source_dirs: List[Path]) -> None:
    if not source_dirs:
        print("[Negative] 未发现可导入的负样本目录，跳过自动导入。")
        return
    if not NEGATIVE_IMPORT_SCRIPT.exists():
        print(
            f"[Negative] 未找到导入脚本: {NEGATIVE_IMPORT_SCRIPT}，跳过自动导入。"
        )
        return

    cmd = [
        sys.executable,
        str(NEGATIVE_IMPORT_SCRIPT),
        "--dataset-root",
        str(dataset_root),
        "--ratio",
        "8,1,1",
        "--max-images",
        "0",
        "--seed",
        "42",
    ]
    for src in source_dirs:
        cmd.extend(["--source", str(src)])

    print("[Negative] 检测到负样本源目录：")
    for src in source_dirs:
        print(f"  - {src}")
    print("[Negative] 正在执行自动导入（会自动去重并创建空标签）...")
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def count_negatives_in_splits(dataset_root: Path) -> Dict[str, int]:
    stats: Dict[str, int] = {}
    for split in SPLITS:
        img_dir = dataset_root / split / "images"
        if not img_dir.exists():
            stats[split] = 0
            continue
        stats[split] = sum(
            1
            for p in img_dir.glob(f"{NEGATIVE_PREFIX}*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    return stats


def ensure_negative_empty_labels(dataset_root: Path) -> Tuple[int, List[Path]]:
    repaired_missing = 0
    non_empty_labels: List[Path] = []

    for split in SPLITS:
        img_dir = dataset_root / split / "images"
        lbl_dir = dataset_root / split / "labels"
        lbl_dir.mkdir(parents=True, exist_ok=True)
        if not img_dir.exists():
            continue

        for img in img_dir.glob(f"{NEGATIVE_PREFIX}*"):
            if not img.is_file() or img.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = lbl_dir / f"{img.stem}.txt"
            if not label_path.exists():
                label_path.write_text("", encoding="utf-8")
                repaired_missing += 1
            elif label_path.stat().st_size > 0:
                non_empty_labels.append(label_path)

    return repaired_missing, non_empty_labels


def get_train_negative_ratio(dataset_root: Path, train_neg_count: int) -> float:
    train_img_dir = dataset_root / "train" / "images"
    if not train_img_dir.exists():
        return 0.0
    total_train_images = sum(
        1
        for p in train_img_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if total_train_images == 0:
        return 0.0
    return train_neg_count / total_train_images


def main():
    multiprocessing.freeze_support()

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"未找到数据配置文件: {DATA_YAML}")
    SAVE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("正在初始化 YOLOv11 训练引擎...")

    if AUTO_IMPORT_NEGATIVES:
        source_dirs = resolve_negative_sources()
        import_negatives_if_needed(DATASET_ROOT, source_dirs)

    repaired_count, non_empty = ensure_negative_empty_labels(DATASET_ROOT)
    neg_stats = count_negatives_in_splits(DATASET_ROOT)
    train_neg_ratio = get_train_negative_ratio(DATASET_ROOT, neg_stats["train"])

    print(
        "[Negative] 当前负样本统计: "
        f"train={neg_stats['train']}, valid={neg_stats['valid']}, test={neg_stats['test']}"
    )
    if repaired_count > 0:
        print(f"[Negative] 已自动补齐缺失空标签: {repaired_count} 个。")
    if non_empty:
        print(
            "[Negative][Warning] 发现部分 neg_ 标签非空，建议人工复核这些文件："
        )
        for p in non_empty[:20]:
            print(f"  - {p}")
        if len(non_empty) > 20:
            print(f"  ... 其余 {len(non_empty) - 20} 个文件省略")
    print(f"[Negative] 训练集负样本占比: {train_neg_ratio:.2%}")
    if train_neg_ratio < NEGATIVE_RATIO_LOW:
        print(
            f"[Negative][Warning] 占比低于建议范围({NEGATIVE_RATIO_LOW:.0%}~{NEGATIVE_RATIO_HIGH:.0%})，"
            "可能导致误检偏高。"
        )
    elif train_neg_ratio > NEGATIVE_RATIO_HIGH:
        print(
            f"[Negative][Warning] 占比高于建议范围({NEGATIVE_RATIO_LOW:.0%}~{NEGATIVE_RATIO_HIGH:.0%})，"
            "可能影响正样本学习。"
        )

    # 当前默认使用“重新训练”模式：
    # - True: 从官方预训练权重重新训练
    # - False: 从旧 best.pt 继续微调
    retrain_mode = False
    finetune_weights = PROJECT_ROOT / "runs" / "train" / "yolov11_ppe_v1002" / "weights" / "best.pt"
    init_weights = "yolo11n.pt" if retrain_mode else (
        str(finetune_weights) if finetune_weights.exists() else "yolo11n.pt"
    )
    run_name = "yolov11_ppe_rebuild_v100" if retrain_mode else "yolov11_ppe_rebuild_ft"
    # 本课题训练轮数固定为100轮，便于实验复现与论文口径统一
    total_epochs = 100
    base_lr = 0.003 if retrain_mode else 0.0015

    print(f"Using init weights: {init_weights}")
    model = YOLO(init_weights)

    print("开始训练...")
    model.train(
        data=str(DATA_YAML),
        epochs=total_epochs,
        imgsz=640,
        batch=8,
        device=0,
        workers=4,
        project=str(SAVE_MODELS_DIR),
        name=run_name,
        optimizer="AdamW",
        lr0=base_lr,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3.0,
        patience=30,
        close_mosaic=10,
        mosaic=0.30,
        mixup=0.05,
        hsv_h=0.01,
        hsv_s=0.60,
        hsv_v=0.35,
        translate=0.06,
        scale=0.30,
        degrees=5.0,
        fliplr=0.20,
        amp=True,
        save_period=10,
    )

    print(
        f"训练任务完成。请在 {SAVE_MODELS_DIR / run_name / 'weights'} 查看 best.pt。"
    )


if __name__ == "__main__":
    main()
