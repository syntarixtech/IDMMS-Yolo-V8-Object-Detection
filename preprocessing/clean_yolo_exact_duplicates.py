#!/usr/bin/env python3
"""
Create a separate leakage-reduced YOLO dataset by grouping exact duplicate
images across train/val/test using SHA-256.

Safety:
- Never modifies the input dataset.
- Keeps one copy of an exact-image group in one split only.
- If duplicate images have different/missing label files, excludes that
  entire duplicate group from the output and records it for manual review.
- Does not detect visually similar / near-duplicate images.
"""

from pathlib import Path
from collections import defaultdict, Counter
import hashlib
import csv
import re
import shutil
import sys

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
SPLIT_PRIORITY = {"train": 0, "val": 1, "test": 2}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def label_signature(label_path):
    if not label_path.exists():
        return None
    # Ignore whitespace and line ordering while comparing annotations.
    lines = []
    for line in label_path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = " ".join(line.split())
        if line:
            lines.append(line)
    return tuple(sorted(lines))


def find_label(image_path):
    return image_path.parent.parent / "labels" / (image_path.stem + ".txt")


def main():
    desktop = Path.home() / "Desktop"
    default_input = desktop / "Augmented Downsampled Dataset 001_Combined_24_Class"

    print("YOLO EXACT-DUPLICATE SPLIT CLEANER")
    print("----------------------------------")
    raw = input(f"Combined dataset folder [{default_input}]: ").strip().strip('"')
    input_root = Path(raw) if raw else default_input
    input_root = input_root.expanduser().resolve()

    if not input_root.is_dir():
        print(f"ERROR: Dataset folder not found: {input_root}")
        sys.exit(1)

    for split in SPLITS:
        if not (input_root / split / "images").is_dir():
            print(f"ERROR: Missing folder: {input_root / split / 'images'}")
            sys.exit(1)
        if not (input_root / split / "labels").is_dir():
            print(f"ERROR: Missing folder: {input_root / split / 'labels'}")
            sys.exit(1)

    output_root = input_root.with_name(input_root.name + "_LeakageReduced")
    if output_root.exists():
        print(f"ERROR: Output already exists: {output_root}")
        print("Rename or move that output folder before running again.")
        sys.exit(1)

    records = []
    groups = defaultdict(list)
    for split in SPLITS:
        image_dir = input_root / split / "images"
        for image_path in sorted(image_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTS:
                digest = sha256_file(image_path)
                label_path = find_label(image_path)
                rec = {
                    "split": split,
                    "image": image_path,
                    "label": label_path,
                    "hash": digest,
                    "label_signature": label_signature(label_path),
                }
                records.append(rec)
                groups[digest].append(rec)

    duplicate_groups = {h: items for h, items in groups.items() if len(items) > 1}
    conflict_groups = {}
    for digest, items in duplicate_groups.items():
        signatures = {item["label_signature"] for item in items}
        if None in signatures or len(signatures) != 1:
            conflict_groups[digest] = items

    print("\nPLAN")
    print(f"Input images found: {len(records)}")
    print(f"Unique exact-image groups: {len(groups)}")
    print(f"Duplicate groups: {len(duplicate_groups)}")
    print(f"Groups with conflicting/missing labels: {len(conflict_groups)}")
    print(f"Output: {output_root}")
    print("\nThe input dataset will not be modified.")
    print("Conflicting duplicate groups will be excluded from the output for manual review.")
    confirm = input('\nType CREATE to build the separate output dataset: ').strip()
    if confirm != "CREATE":
        print("Cancelled. No files were changed.")
        return

    output_root.mkdir(parents=True)
    kept_counts = Counter()
    removed_duplicate_copies = 0
    excluded_conflict_images = 0
    duplicate_report_rows = []

    # Copy unique images and safe duplicate groups. Keep one deterministic
    # copy per hash, preferring train, then val, then test.
    for digest, items in groups.items():
        if digest in conflict_groups:
            excluded_conflict_images += len(items)
            for item in items:
                duplicate_report_rows.append([
                    digest, "EXCLUDED_LABEL_CONFLICT_OR_MISSING",
                    item["split"], str(item["image"]), str(item["label"])
                ])
            continue

        chosen = sorted(
            items,
            key=lambda x: (SPLIT_PRIORITY[x["split"]], str(x["image"]).lower())
        )[0]
        out_img_dir = output_root / chosen["split"] / "images"
        out_lbl_dir = output_root / chosen["split"] / "labels"
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(chosen["image"], out_img_dir / chosen["image"].name)
        if chosen["label"].exists():
            shutil.copy2(chosen["label"], out_lbl_dir / chosen["label"].name)

        kept_counts[chosen["split"]] += 1
        removed_duplicate_copies += len(items) - 1

        for item in items:
            status = "KEPT" if item is chosen else f"DEDUPLICATED_TO_{chosen['split']}"
            duplicate_report_rows.append([
                digest, status, item["split"], str(item["image"]), str(item["label"])
            ])

    # Preserve the dataset YAML while replacing split image paths.
    yaml_in = input_root / "dataset.yaml"
    if not yaml_in.exists():
        yaml_in = input_root / "data.yaml"

    if yaml_in.exists():
        yaml_text = yaml_in.read_text(encoding="utf-8-sig")
        for split in SPLITS:
            yaml_text = re.sub(
                rf"(?m)^(\s*{split}\s*:\s*).*$",
                rf"\g<1>{split}/images",
                yaml_text
            )
        (output_root / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    else:
        print("WARNING: No dataset.yaml or data.yaml found; create dataset.yaml manually.")

    report_path = output_root / "duplicate_review_report.csv"
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["sha256", "decision", "original_split", "image_path", "label_path"])
        writer.writerows(duplicate_report_rows)

    print("\nCREATION COMPLETE")
    print(f"Kept images by split: {dict(kept_counts)}")
    print(f"Duplicate copies removed: {removed_duplicate_copies}")
    print(f"Images excluded due to label conflicts/missing labels: {excluded_conflict_images}")
    print(f"Output dataset: {output_root}")
    print(f"Review report: {report_path}")
    print("\nIMPORTANT:")
    print("- This checks byte-identical images only, not visually similar images.")
    print("- Review duplicate_review_report.csv, especially excluded conflict groups.")
    print("- Run the full dataset audit on this new output before training.")


if __name__ == "__main__":
    main()
