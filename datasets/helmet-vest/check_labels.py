import argparse
import sys
from pathlib import Path
from typing import List, Set, Tuple


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
DEFAULT_DATASET_ROOT = (SCRIPT_DIR / "rebuild").resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="检查 YOLO 检测数据集的标签完整性与格式合法性。"
    )
    parser.add_argument(
        "--dataset-root",
        default=str(DEFAULT_DATASET_ROOT),
        help="数据集根目录，目录下应包含 train/valid/test。默认使用脚本同级的 rebuild 目录。",
    )
    parser.add_argument(
        "--splits",
        default="train,valid,test",
        help="要检查的数据划分，逗号分隔，默认 train,valid,test。",
    )
    parser.add_argument(
        "--classes",
        default="0,1",
        help="合法类别 ID，逗号分隔，默认 0,1。",
    )
    return parser.parse_args()


def parse_class_ids(raw: str) -> Set[int]:
    items = [x.strip() for x in raw.split(",") if x.strip()]
    if not items:
        raise ValueError("classes 不能为空")
    return {int(x) for x in items}


def resolve_dataset_root(raw: str) -> Path:
    """解析数据集路径，兼容不同启动目录。"""
    input_path = Path(raw).expanduser()
    if input_path.is_absolute():
        return input_path.resolve()

    candidates = [
        (Path.cwd() / input_path).resolve(),
        (SCRIPT_DIR / input_path).resolve(),
        (PROJECT_ROOT / input_path).resolve(),
    ]

    # 去重并返回第一个存在的路径
    seen = set()
    uniq = []
    for c in candidates:
        s = str(c)
        if s not in seen:
            uniq.append(c)
            seen.add(s)
    for c in uniq:
        if c.exists():
            return c
    return uniq[0]


def main() -> int:
    args = parse_args()
    root = resolve_dataset_root(args.dataset_root)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    valid_classes = parse_class_ids(args.classes)

    missing_split_dirs: List[str] = []
    missing_label: List[str] = []
    missing_image: List[str] = []
    format_errors: List[Tuple[str, int, str, str]] = []
    class_id_errors: List[Tuple[str, int, int, str]] = []
    coord_errors: List[Tuple[str, int, str]] = []

    if not root.exists():
        print(f"[FAIL] 数据集根目录不存在: {args.dataset_root}")
        print(f"[HINT] 当前工作目录: {Path.cwd()}")
        print(f"[HINT] 脚本目录: {SCRIPT_DIR}")
        print(f"[HINT] 项目根目录(推断): {PROJECT_ROOT}")
        print(
            "[HINT] 可尝试绝对路径，例如: "
            f"{(PROJECT_ROOT / 'datasets' / 'helmet-vest' / 'rebuild').resolve()}"
        )
        return 1

    print(f"[INFO] dataset_root = {root}")
    print(f"[INFO] splits = {splits}")
    print(f"[INFO] valid_classes = {sorted(valid_classes)}")

    for sp in splits:
        img_dir = root / sp / "images"
        lbl_dir = root / sp / "labels"

        if not img_dir.exists() or not lbl_dir.exists():
            missing_split_dirs.append(
                f"{sp}: images_exists={img_dir.exists()}, labels_exists={lbl_dir.exists()}"
            )
            continue

        # 1) 检查每张图是否有对应标签
        for img in img_dir.iterdir():
            if img.is_file() and img.suffix.lower() in IMG_EXTS:
                txt = lbl_dir / (img.stem + ".txt")
                if not txt.exists():
                    missing_label.append(str(txt))

        # 2) 检查每个标签是否有对应图片 + 标签内容是否合法
        for txt in lbl_dir.glob("*.txt"):
            img_exists = any((img_dir / f"{txt.stem}{ext}").exists() for ext in IMG_EXTS)
            if not img_exists:
                missing_image.append(str(txt))

            try:
                content = txt.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception as exc:
                format_errors.append((str(txt), 0, f"读取失败: {exc}", ""))
                continue

            if content == "":
                # 空标签允许（表示该图无目标）
                continue

            for line_no, line in enumerate(content.splitlines(), 1):
                parts = line.strip().split()
                if len(parts) != 5:
                    format_errors.append((str(txt), line_no, "字段数量不是5", line))
                    continue
                try:
                    c = int(float(parts[0]))
                    x, y, w, h = map(float, parts[1:])
                except Exception:
                    format_errors.append((str(txt), line_no, "存在非数字字段", line))
                    continue

                if c not in valid_classes:
                    class_id_errors.append((str(txt), line_no, c, line))
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    coord_errors.append((str(txt), line_no, line))

    print("\n===== 检查结果 =====")
    print(f"缺失 split 目录数量: {len(missing_split_dirs)}")
    print(f"缺失标签文件数量: {len(missing_label)}")
    print(f"缺失对应图片数量: {len(missing_image)}")
    print(f"标签格式错误数量: {len(format_errors)}")
    print(f"类别 ID 越界数量: {len(class_id_errors)}")
    print(f"坐标越界数量: {len(coord_errors)}")

    if missing_split_dirs:
        print("\n[示例] 缺失 split 目录:")
        for item in missing_split_dirs[:10]:
            print(item)
    if missing_label:
        print("\n[示例] 缺失标签（前10条）:")
        for item in missing_label[:10]:
            print(item)
    if missing_image:
        print("\n[示例] 缺失图片（前10条）:")
        for item in missing_image[:10]:
            print(item)
    if format_errors:
        print("\n[示例] 格式错误（前10条）:")
        for item in format_errors[:10]:
            print(item)
    if class_id_errors:
        print("\n[示例] 类别越界（前10条）:")
        for item in class_id_errors[:10]:
            print(item)
    if coord_errors:
        print("\n[示例] 坐标越界（前10条）:")
        for item in coord_errors[:10]:
            print(item)

    has_error = any(
        [
            missing_split_dirs,
            missing_label,
            missing_image,
            format_errors,
            class_id_errors,
            coord_errors,
        ]
    )
    if has_error:
        print("\n[FAIL] 数据集存在问题，建议先修复再训练。")
        return 1

    print("\n[PASS] 数据集标签与格式检查全部通过！")
    return 0


if __name__ == "__main__":
    sys.exit(main())
